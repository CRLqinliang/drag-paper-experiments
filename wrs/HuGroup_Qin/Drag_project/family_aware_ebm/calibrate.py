"""Post-training EBM calibration: select ``h_e`` by validation mode-level F1,
then fit ``t_e > 0`` by validation likelihood (paper/main.tex Appendix "EBM
Training and Calibration"; plan Sec. 2 "EBM 校准契约").

This is intentionally a separate step from training (``train.py``): the
paper trains with an uncalibrated ``pi_phi = sigma(-E_phi)`` (i.e.
implicitly ``h_e=0, t_e=1``) and only calibrates ``h_e``/``t_e`` afterwards,
on a validation set that must itself be pose-region-split from training
(see ``family_aware_ebm/data/split_npz.py``) so nearby poses cannot leak the
calibration threshold.

Usage:
    python calibrate.py --checkpoint checkpoints/family_aware_ebm/latest.pt \\
        --val data/val_family_aware.npz \\
        --split_manifest data/train_family_aware_split_manifest.json \\
        --out_report calibration/report.json \\
        --attach_to_checkpoint
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from family_aware_ebm.data.dataset import DenseWindowDataset, unpack_supervised_batch
from family_aware_ebm.utils.checkpoint import (
    attach_calibration,
    build_model_from_checkpoint,
    load_checkpoint,
)

try:
    from experiment.protocol_v2 import PROTOCOL_VERSION
except ImportError:  # pragma: no cover
    PROTOCOL_VERSION = "j_shgdp_v1"


from experiment.branch_supervision import grasp_supervision


def _collect_energies(model, loader, device, *, grasp_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
    all_e, all_l = [], []
    with torch.no_grad():
        model.eval()
        for batch in loader:
            p,grasps,labels,known=unpack_supervised_batch(batch)
            e = model.forward_dense(p.to(device), grasps.to(device))
            if grasp_only:
                # Grasp-level label: feasible iff any IK family of that grasp is feasible.
                lab,mask = grasp_supervision(labels,known)
                lab,mask=lab.numpy(),mask.numpy()
            else:
                lab,mask = labels.numpy(),known.numpy()
            all_e.append(e.cpu().numpy()[mask])
            all_l.append(lab[mask])
    e = np.concatenate(all_e, axis=0).reshape(-1)
    l = np.concatenate(all_l, axis=0).reshape(-1).astype(int)
    if not len(e):
        raise ValueError("No known supervision in calibration data")
    return e, l


def select_h_e_by_f1(e: np.ndarray, labels: np.ndarray, n_grid: int = 1000) -> tuple[float, float]:
    """Return ``(h_e, best_f1)``: threshold on ``E`` (predict feasible iff
    ``E < h_e``) that maximizes F1 against ``labels``, searched over a grid
    of ``E`` quantiles.
    """
    from sklearn.metrics import f1_score

    thresholds = np.unique(np.quantile(e, np.linspace(0.001, 0.999, n_grid)))
    best_f1, best_thr = -1.0, 0.0
    for thr in thresholds:
        y_pred = (e < thr).astype(int)
        f1 = f1_score(labels, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    return best_thr, best_f1


def fit_t_e_by_likelihood(e: np.ndarray, labels: np.ndarray, h_e: float, n_grid: int = 400) -> float:
    """Return ``t_e > 0`` maximizing validation log-likelihood of
    ``P(feasible) = sigma((h_e - E) / t_e)`` against ``labels``.
    """
    def nll(t_e: float) -> float:
        z = (h_e - e) / t_e
        prob = 1.0 / (1.0 + np.exp(-z))
        prob = np.clip(prob, 1e-7, 1 - 1e-7)
        return float(-np.mean(labels * np.log(prob) + (1 - labels) * np.log(1 - prob)))

    ts = np.geomspace(0.02, 10.0, n_grid)
    nlls = [nll(float(t)) for t in ts]
    return float(ts[int(np.argmin(nlls))])


def calibrate(
    checkpoint_path: str,
    val_npz: str,
    *,
    split_manifest_path: str | None = None,
    batch_size: int = 512,
    device_str: str = "cpu",
) -> dict:
    device = torch.device(device_str)
    ckpt = load_checkpoint(checkpoint_path, device)
    model, norm_stats = build_model_from_checkpoint(ckpt, device)
    variant = str(ckpt.get("model_cfg", {}).get("variant", "family_aware")).lower()
    grasp_only = variant in ("grasp_only", "no_beta", "grasp") or not hasattr(model, "beta_embed")

    ds = DenseWindowDataset(val_npz, norm_stats, return_mask=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    e, labels = _collect_energies(model, loader, device, grasp_only=grasp_only)

    from sklearn.metrics import average_precision_score, roc_auc_score

    h_e, best_f1 = select_h_e_by_f1(e, labels)
    t_e = fit_t_e_by_likelihood(e, labels, h_e)

    scores = -e
    auroc = float(roc_auc_score(labels, scores))
    auprc = float(average_precision_score(labels, scores))

    z = (h_e - e) / t_e
    prob = 1.0 / (1.0 + np.exp(-z))
    prob_c = np.clip(prob, 1e-7, 1 - 1e-7)
    nll = float(-np.mean(labels * np.log(prob_c) + (1 - labels) * np.log(1 - prob_c)))
    # Expected calibration error (10 equal-width probability bins).
    bins = np.linspace(0.0, 1.0, 11)
    bin_idx = np.clip(np.digitize(prob, bins) - 1, 0, 9)
    ece = 0.0
    for b in range(10):
        mask = bin_idx == b
        if not mask.any():
            continue
        conf = float(prob[mask].mean())
        acc = float(labels[mask].mean())
        ece += (mask.sum() / labels.size) * abs(conf - acc)

    y_pred = (e < h_e).astype(int)
    tp = int(np.sum((labels == 1) & (y_pred == 1)))
    fp = int(np.sum((labels == 0) & (y_pred == 1)))
    fn = int(np.sum((labels == 1) & (y_pred == 0)))
    tn = int(np.sum((labels == 0) & (y_pred == 0)))

    split_hash = None
    if split_manifest_path is not None and Path(split_manifest_path).exists():
        split_hash = json.loads(Path(split_manifest_path).read_text()).get("split_assignment_hash")

    calibration = {
        "protocol_version": PROTOCOL_VERSION,
        "checkpoint": str(checkpoint_path),
        "val_npz": str(val_npz),
        "split_hash": split_hash,
        "variant": "grasp_only" if grasp_only else "family_aware",
        "label_level": "grasp" if grasp_only else "grasp_family",
        "method": "h_e: validation F1-max grid search; t_e: validation NLL-min grid search",
        "h_e": float(h_e),
        "t_e": float(t_e),
        "metrics": {
            "n_samples": int(labels.size),
            "n_positive": int(labels.sum()),
            "positive_rate": float(labels.mean()),
            "best_f1": float(best_f1),
            "auroc": auroc,
            "auprc": auprc,
            "nll_at_h_e_t_e": nll,
            "ece_10bin": float(ece),
            "confusion_at_h_e": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "accuracy_at_h_e": float((tp + tn) / labels.size),
            "precision_at_h_e": float(tp / max(tp + fp, 1)),
            "recall_at_h_e": float(tp / max(tp + fn, 1)),
        },
    }
    return calibration


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--split_manifest", default=None)
    parser.add_argument("--out_report", required=True)
    parser.add_argument("--attach_to_checkpoint", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    calibration = calibrate(
        args.checkpoint, args.val,
        split_manifest_path=args.split_manifest, device_str=args.device,
    )
    Path(args.out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_report).write_text(json.dumps(calibration, indent=2))
    print(json.dumps(calibration, indent=2))

    if args.attach_to_checkpoint:
        attach_calibration(args.checkpoint, calibration)
        print(f"Attached calibration metadata to {args.checkpoint}")


if __name__ == "__main__":
    main()
