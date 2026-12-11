"""Training entry point for Offline Family-Aware Latent Mode EBM.

Usage:
    python train.py --config configs/train_family_aware.yaml
    python train.py --config configs/train_family_aware.yaml --synthetic
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
import yaml
from tqdm import tqdm
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, WeightedRandomSampler

# Allow running as script from any location
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from family_aware_ebm.data.dataset import (
    unpack_supervised_batch,
    DenseWindowDataset, NormStats, compute_norm_stats, load_norm_stats
)
from family_aware_ebm.data.synthetic import build_synthetic_split
from family_aware_ebm.losses.ranking_losses import FamilyAwareEnergyLoss
from family_aware_ebm.models.ebm import FamilyAwareEBM, GraspOnlyEBM, build_ebm_from_cfg
from family_aware_ebm.utils.checkpoint import load_checkpoint, save_checkpoint
from family_aware_ebm.utils.metrics import compute_all_metrics
from family_aware_ebm.utils.seed import set_seed


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(yaml_path: str) -> dict:
    with open(yaml_path) as f:
        return yaml.safe_load(f)


def get_device(cfg: dict, override: str | None = None) -> torch.device:
    runtime_cfg = cfg.get("runtime", {})
    device_name = override or runtime_cfg.get("device", "cuda")
    require_gpu = bool(runtime_cfg.get("require_gpu", device_name == "cuda"))
    if device_name == "cuda" and not torch.cuda.is_available():
        if require_gpu:
            raise RuntimeError("CUDA is required by config, but torch.cuda.is_available() is False.")
        device_name = "cpu"
    return torch.device(device_name)


def init_wandb(cfg: dict, args: argparse.Namespace):
    wandb_cfg = cfg.get("wandb", {})
    if args.no_wandb or not bool(wandb_cfg.get("enabled", False)):
        return None
    import wandb

    run = wandb.init(
        project=wandb_cfg.get("project", "Drag_EBM"),
        entity=wandb_cfg.get("entity", None),
        name=wandb_cfg.get("name", None),
        tags=wandb_cfg.get("tags", None),
        config=cfg,
    )
    return run


# ---------------------------------------------------------------------------
# Evaluation loop (dense format only)
# ---------------------------------------------------------------------------

from experiment.branch_supervision import grasp_supervision


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: FamilyAwareEnergyLoss,
    device: torch.device,
    topk_list: tuple,
    epoch: int | None = None,
    *,
    grasp_only: bool = False,
) -> dict:
    model.eval()
    all_E, all_L, all_M = [], [], []
    total_loss = 0.0
    n_batches = 0

    desc = "val" if epoch is None else f"val epoch {epoch}"
    for batch in tqdm(loader, desc=desc, leave=True):
        p,grasps,labels,known=unpack_supervised_batch(batch)
        if not (grasp_supervision(labels,known)[1] if grasp_only else known).any():
            continue
        p = p.to(device)
        grasps = grasps.to(device)
        labels = labels.to(device)
        known = known.to(device)

        if grasp_only:
            energies = model.forward_dense(p, grasps)  # (B, K)
            labels_g,known_g = grasp_supervision(labels,known)
            loss = criterion(energies.unsqueeze(-1), labels_g.unsqueeze(-1), known_g.unsqueeze(-1))
            all_E.append(energies.cpu().numpy())
            all_L.append(labels_g.cpu().numpy())
            all_M.append(known_g.cpu().numpy())
        else:
            energies = model.forward_dense(p, grasps)
            loss = criterion(energies, labels, known)
            all_E.append(energies.cpu().numpy())
            all_L.append(labels.cpu().numpy())
            all_M.append(known.cpu().numpy())
        total_loss += float(loss.detach())
        n_batches += 1

    if not all_E:
        raise ValueError('No known supervision in validation data')
    E_arr = np.concatenate(all_E, axis=0)
    L_arr = np.concatenate(all_L, axis=0)

    raw = compute_all_metrics(E_arr, L_arr, topk_list, known=np.concatenate(all_M,axis=0))
    # Prefix all metric keys with "val_" for consistency with monitor config
    metrics = {f"val_{k}": v for k, v in raw.items()}
    metrics["val_loss"] = total_loss / max(n_batches, 1)
    return metrics


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: FamilyAwareEnergyLoss,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    cfg: dict,
    device: torch.device,
    epoch: int | None = None,
    *,
    grasp_only: bool = False,
) -> float:
    model.train()
    total_loss = 0.0
    grad_clip = cfg["optim"].get("grad_clip_norm", 5.0)
    use_amp = cfg["optim"].get("use_amp", False) and device.type == "cuda"

    desc = "train" if epoch is None else f"train epoch {epoch}"
    progress = tqdm(loader, desc=desc, leave=True)
    for batch in progress:
        p,grasps,labels,known=unpack_supervised_batch(batch)
        if not (grasp_supervision(labels,known)[1] if grasp_only else known).any():
            continue
        p = p.to(device)
        grasps = grasps.to(device)
        labels = labels.to(device)
        known = known.to(device)

        optimizer.zero_grad()
        with autocast("cuda", enabled=use_amp):
            if grasp_only:
                energies = model.forward_dense(p, grasps)
                labels_g,known_g = grasp_supervision(labels,known)
                loss = criterion(energies.unsqueeze(-1), labels_g.unsqueeze(-1), known_g.unsqueeze(-1))
            else:
                energies = model.forward_dense(p, grasps)
                loss = criterion(energies, labels, known)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += float(loss.detach())
        progress.set_postfix(loss=f"{total_loss / max(progress.n + 1, 1):.4f}")

    if scheduler is not None:
        scheduler.step()
    return total_loss / max(len(loader), 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic data for smoke testing")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override epochs from config")
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None,
                        help="Override runtime.device from config")
    parser.add_argument("--no_wandb", action="store_true",
                        help="Disable wandb logging for local smoke tests")
    parser.add_argument("--patience", type=int, default=None,
                        help="Stop after this many epochs without improvement")
    parser.add_argument("--resume", default=None,
                        help="Continue from a latest.pt checkpoint")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["optim"]["epochs"] = args.epochs
    set_seed(cfg.get("seed", 42))

    device = get_device(cfg, args.device)
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    wandb_run = init_wandb(cfg, args)

    # ---- Data ----
    data_cfg = cfg["data"]
    fmt = data_cfg.get("format", "dense")
    assert fmt == "dense", "Only dense format is fully supported in training; use eval.py for flat."

    if args.synthetic:
        print("Generating synthetic data...")
        grasp_dim = cfg["model"]["grasp_dim"]
        K = 6
        B = cfg["model"]["num_families"]
        train_path, val_path = build_synthetic_split(
            N_train=1024, N_val=256, K=K, B=B, G=grasp_dim, seed=cfg.get("seed", 42)
        )
    else:
        train_path = data_cfg["train_path"]
        val_path = data_cfg["val_path"]

    norm_stats = load_norm_stats(train_path)
    if norm_stats is None:
        print("Computing normalization stats from training data...")
        norm_stats = compute_norm_stats(train_path, fmt)
    else:
        print("Loaded normalization stats from training data.")

    train_ds = DenseWindowDataset(train_path, norm_stats, return_mask=True)
    val_ds = DenseWindowDataset(val_path, norm_stats, return_mask=True)

    num_workers = data_cfg.get("num_workers", 0)
    repeat = int(data_cfg.get("positive_pose_repeat", 1))
    sampler = None
    shuffle = True
    if repeat > 1:
        has = train_ds.labels.reshape(len(train_ds), -1).any(axis=1)
        weights = np.where(has, float(repeat), 1.0)
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(weights),
            replacement=True,
        )
        shuffle = False
        print(f"positive_pose_repeat={repeat} pose_positive_rate={float(has.mean()):.3f}")
    train_loader = DataLoader(
        train_ds,
        batch_size=data_cfg["batch_size"],
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=data_cfg["batch_size"] * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )

    # ---- Model ----
    model_cfg = dict(cfg["model"])
    grasp_only = str(model_cfg.get("variant", "family_aware")).lower() in (
        "grasp_only", "no_beta", "grasp",
    )
    model = build_ebm_from_cfg(model_cfg).to(device)
    print(f"Model variant: {model_cfg.get('variant', 'family_aware')}")
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")
    if wandb_run is not None and cfg.get("wandb", {}).get("log_model", False):
        import wandb
        wandb.watch(model, log="gradients", log_freq=100)

    # ---- Loss ----
    loss_cfg = cfg["loss"]
    criterion = FamilyAwareEnergyLoss(**loss_cfg)

    # ---- Optimizer ----
    opt_cfg = cfg["optim"]
    optimizer = optim.AdamW(
        model.parameters(),
        lr=opt_cfg["lr"],
        weight_decay=opt_cfg.get("weight_decay", 1e-4),
    )
    scheduler = None
    if opt_cfg.get("use_cosine_scheduler", False):
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=opt_cfg["epochs"]
        )
    scaler = GradScaler("cuda", enabled=opt_cfg.get("use_amp", False) and device.type == "cuda")

    # ---- Checkpoint ----
    ckpt_cfg = cfg["checkpoint"]
    save_dir = Path(ckpt_cfg["save_dir"])
    monitor = ckpt_cfg.get("monitor", "val_top5_positive_rate")
    mode = ckpt_cfg.get("mode", "max")
    best_val = -float("inf") if mode == "max" else float("inf")
    patience = args.patience if args.patience is not None else opt_cfg.get("patience")
    start_epoch = 1
    stall = 0
    if args.resume:
        latest = load_checkpoint(args.resume, device)
        from experiment.ik_branch import require_branch_convention
        require_branch_convention(latest, args.resume)
        model.load_state_dict(latest["model_state_dict"])
        optimizer.load_state_dict(latest["optimizer_state_dict"])
        start_epoch = int(latest["epoch"]) + 1
        best = load_checkpoint(str(save_dir / "best.pt"), device)
        best_val = float(best["metrics"][monitor])
        stall = int(latest["epoch"]) - int(best["epoch"])
        if scheduler is not None:
            for _ in range(start_epoch - 1):
                scheduler.step()
        print(f"Resume from epoch {latest['epoch']}, best {monitor}={best_val:.4f}")

    topk_list = tuple(cfg.get("eval", {}).get("topk", [1, 5, 10, 20]))

    # ---- Training loop ----
    epochs = opt_cfg["epochs"]
    for epoch in range(start_epoch, epochs + 1):
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, cfg, device, epoch,
            grasp_only=grasp_only,
        )
        val_metrics = evaluate(
            model, val_loader, criterion, device, topk_list, epoch,
            grasp_only=grasp_only,
        )

        # Logging
        monitor_val = val_metrics.get(monitor, float("nan"))
        gap = val_metrics.get("val_energy_gap", float("nan"))
        mrr_val = val_metrics.get("val_mrr", float("nan"))
        auroc_val = val_metrics.get("val_auroc", float("nan"))
        auprc_val = val_metrics.get("val_auprc", float("nan"))
        top_vals = " ".join(
            f"Top{k}={val_metrics.get(f'val_top{k}_positive_rate', 0):.3f}"
            for k in topk_list
        )
        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"train_loss={train_loss:.4f} val_loss={val_metrics['val_loss']:.4f} | "
            f"{top_vals} | MRR={mrr_val:.3f} | "
            f"AUROC={auroc_val:.3f} AUPRC={auprc_val:.3f} | "
            f"gap={gap:.3f} | {monitor}={monitor_val:.4f}"
        )
        if wandb_run is not None:
            lr = optimizer.param_groups[0]["lr"]
            log_payload = {
                "epoch": epoch,
                "train_loss": train_loss,
                "lr": lr,
                **criterion.last_terms,
                **val_metrics,
            }
            wandb_run.log(log_payload, step=epoch)

        # Save latest
        save_checkpoint(
            str(save_dir / "latest.pt"),
            model, optimizer, epoch, val_metrics, norm_stats, model_cfg,
            loss_cfg=loss_cfg,
        )

        # Save best
        improved = (monitor_val > best_val) if mode == "max" else (monitor_val < best_val)
        if improved and not (monitor_val != monitor_val):  # not NaN
            best_val = monitor_val
            stall = 0
            save_checkpoint(
                str(save_dir / "best.pt"),
                model, optimizer, epoch, val_metrics, norm_stats, model_cfg,
                loss_cfg=loss_cfg,
            )
            print(f"  -> Best checkpoint saved ({monitor}={best_val:.4f})")
            if wandb_run is not None:
                wandb_run.summary[f"best_{monitor}"] = best_val
                wandb_run.summary["best_epoch"] = epoch
        else:
            stall += 1
            if patience is not None and stall >= int(patience):
                print(f"Early stop at epoch {epoch}: {monitor} unchanged for {stall} epochs")
                break

    print("Training complete.")
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
