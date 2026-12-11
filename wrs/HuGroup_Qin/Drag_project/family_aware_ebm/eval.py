"""Evaluation entry point for Family-Aware EBM.

Usage:
    python eval.py --checkpoint checkpoints/family_aware_ebm/best.pt \
                   --data data/val_family_aware.npz
    python eval.py --checkpoint checkpoints/family_aware_ebm/best.pt \
                   --data data/val_family_aware.npz --topk 1 5 10 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from family_aware_ebm.data.dataset import DenseWindowDataset, unpack_supervised_batch
from family_aware_ebm.utils.checkpoint import build_model_from_checkpoint, load_checkpoint
from family_aware_ebm.utils.metrics import compute_all_metrics


@torch.no_grad()
def run_eval(
    model,
    loader: DataLoader,
    device: torch.device,
    topk_list: tuple,
) -> dict:
    model.eval()
    all_E, all_L, all_M = [], [], []

    for batch in tqdm(loader, desc="eval", leave=True):
        p,grasps,labels,known=unpack_supervised_batch(batch)
        p = p.to(device)
        grasps = grasps.to(device)

        energies = model.forward_dense(p, grasps)
        all_E.append(energies.cpu().numpy())
        if energies.ndim==2:
            from experiment.branch_supervision import grasp_supervision
            labels,known=grasp_supervision(labels,known)
        all_L.append(labels.numpy())
        all_M.append(known.numpy())

    E_arr = np.concatenate(all_E, axis=0)
    L_arr = np.concatenate(all_L, axis=0)

    return compute_all_metrics(E_arr, L_arr, topk_list, known=np.concatenate(all_M,axis=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--topk", nargs="+", type=int, default=[1, 5, 10, 20])
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(args.checkpoint, device)
    model, norm_stats = build_model_from_checkpoint(ckpt, device)

    ds = DenseWindowDataset(args.data, norm_stats, return_mask=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    topk_list = tuple(args.topk)
    print(f"Evaluating {len(ds)} windows on {device}...")
    metrics = run_eval(model, loader, device, topk_list)

    print("\n=== Evaluation Results ===")
    for k in topk_list:
        rate = metrics.get(f"top{k}_positive_rate", float("nan"))
        print(f"  Top-{k:2d} positive rate : {rate:.4f}")
    print(f"  MRR              : {metrics.get('mrr', float('nan')):.4f}")
    print(f"  AUROC            : {metrics.get('auroc', float('nan')):.4f}")
    print(f"  AUPRC            : {metrics.get('auprc', float('nan')):.4f}")
    print(f"  Energy gap       : {metrics.get('energy_gap', float('nan')):.4f}")
    print(f"  E_pos mean       : {metrics.get('E_pos_mean', float('nan')):.4f}")
    print(f"  E_neg mean       : {metrics.get('E_neg_mean', float('nan')):.4f}")

    from datetime import datetime
    epoch = ckpt.get("epoch", "?")
    print(f"\nCheckpoint epoch: {epoch}")
    ckpt_metrics = ckpt.get("metrics", {})
    if ckpt_metrics:
        print("Checkpoint val metrics (at save time):")
        for key, val in ckpt_metrics.items():
            if isinstance(val, float):
                print(f"  {key}: {val:.4f}")


if __name__ == "__main__":
    main()
