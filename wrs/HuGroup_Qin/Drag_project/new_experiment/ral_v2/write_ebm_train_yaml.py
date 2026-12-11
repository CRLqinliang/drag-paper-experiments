"""Write family-aware and grasp-only train.yaml into a new EBM root."""
from __future__ import annotations

import argparse
from pathlib import Path

from new_experiment.ral_v2.objects import get_object

TEMPLATE = """seed: {seed}

runtime:
  device: "cuda"
  require_gpu: true

wandb:
  enabled: false
  project: "Drag_EBM"
  name: "{name}"
  entity: null
  tags: ["paired_v1", "{object_id}", "100k"]
  log_model: false

data:
  train_path: "{root}/train.npz"
  val_path: "{root}/val.npz"
  format: "dense"
  batch_size: 1024
  num_workers: 8

model:
  variant: "{variant}"
  pose_dim: 9
  grasp_dim: 10
  num_families: 8
  beta_embed_dim: 8
  hidden_dim: 512
  num_layers: 3
  activation: "selu"
  dropout: 0.2

loss:
  h_E: 0.0
  temperature: 0.5
  margin: 1.0
  lambda_rank: 0.1
  lambda_reg: 1.0e-4
  num_pairs_per_pose: 16

optim:
  lr: 1.0e-3
  weight_decay: 1.0e-4
  epochs: 40
  grad_clip_norm: 5.0
  use_cosine_scheduler: true
  use_amp: true

eval:
  topk: [1, 5, 10, 20]

checkpoint:
  save_dir: "{root}/checkpoints"
  monitor: "val_auprc"
  mode: "max"
"""


def write_yaml(object_id: str, root: Path, name: str, *, grasp_only: bool = False) -> Path:
    spec = get_object(object_id)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "train.yaml"
    path.write_text(TEMPLATE.format(
        seed=spec.seed, name=name, object_id=object_id, root=str(root),
        variant="grasp_only" if grasp_only else "family_aware",
    ))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object-id", required=True)
    ap.add_argument("--ebm-root", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--grasp-only", action="store_true")
    args = ap.parse_args()
    print("wrote", write_yaml(args.object_id, Path(args.ebm_root), args.name, grasp_only=args.grasp_only))


if __name__ == "__main__":
    main()
