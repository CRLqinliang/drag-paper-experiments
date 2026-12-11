"""Isolated paired_flat_v1 campaign paths, prior spec, and done markers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from new_experiment.core.transition_prior import DEFAULT_LAMBDA, prior_spec as _prior_spec
from new_experiment.ral_v2.atomic_io import write_done, write_json_atomic
from new_experiment.ral_v2.grasp_manifest import RAL_V2_ROOT
from new_experiment.ral_v2.hash_utils import file_sha1, stable_hash

CAMPAIGN = "paired_flat_v1"
LEGACY_CAMPAIGN = "paired_v1"
DEFAULT_SUBSET = "G20"
SOFT_OBJECTIVES = (
    "cma_j_pos",
    "cma_j_esdp_without_beta",
    "cma_j_best",
    "cma_j_esdp",
)
# Repair ablation. cma_j_esdp is already complete on the repair split.
REPAIR_ABLATION_OBJECTIVES = (
    "cma_j_pos",
    "cma_j_esdp_without_beta",
    "cma_j_best",
)
MAIN_METHOD = "cma_j_esdp"
HARD_METHOD = "cma_hard"
KINDS = ("refinement", "repair")
NOVA2_OBJECTS = ("bottle", "bunny", "pitcher")


def prior_spec(lam: float = DEFAULT_LAMBDA) -> dict:
    return _prior_spec(float(lam))


def prior_hash(lam: float = DEFAULT_LAMBDA) -> str:
    return stable_hash(prior_spec(lam))


def log_dir(campaign: str = CAMPAIGN) -> Path:
    return RAL_V2_ROOT / "logs" / campaign


def e02_dir(object_id: str, subset: str = DEFAULT_SUBSET, campaign: str = CAMPAIGN) -> Path:
    return RAL_V2_ROOT / object_id / "results" / f"RAL_E02_{campaign}_{subset}"


def e02_paper_dir(object_id: str, subset: str = DEFAULT_SUBSET, campaign: str = CAMPAIGN) -> Path:
    return RAL_V2_ROOT / object_id / "results" / f"RAL_E02_g10gate_s2_{campaign}_{subset}"


def e08_paper_pool(object_id: str, campaign: str = CAMPAIGN) -> Path:
    return RAL_V2_ROOT / object_id / f"e08_g10gate_pool_{campaign}"


def opt_dir(
    object_id: str,
    subset: str,
    kind: str,
    campaign: str = CAMPAIGN,
) -> Path:
    return RAL_V2_ROOT / object_id / "results" / f"RAL_paired_{campaign}_{subset}_{kind}"


def downstream_dir(object_id: str, campaign: str = CAMPAIGN) -> Path:
    return RAL_V2_ROOT / object_id / "results" / f"RAL_E08_{campaign}_G10"


def downstream_policy_dir(object_id: str, campaign: str = CAMPAIGN) -> Path:
    return RAL_V2_ROOT / object_id / "results" / f"RAL_full_plan_policies_{campaign}"


def policy_opt_dir(object_id: str, policy: str, campaign: str = CAMPAIGN) -> Path:
    return RAL_V2_ROOT / object_id / "results" / f"RAL_full_plan_policies_{campaign}_{policy}"


def nova2_dir(campaign: str = CAMPAIGN) -> Path:
    return RAL_V2_ROOT / f"nova2_manual_{campaign}"


def summary_path(name: str, campaign: str = CAMPAIGN) -> Path:
    return RAL_V2_ROOT / f"{name}_{campaign}.json"


def paper_img_dir(campaign: str = CAMPAIGN) -> Path:
    from new_experiment.paths import DRAG_PROJECT_ROOT
    return DRAG_PROJECT_ROOT / "paper" / "imgs" / campaign


def with_prior(payload: dict[str, Any], lam: float = DEFAULT_LAMBDA) -> dict[str, Any]:
    out = dict(payload)
    out["campaign"] = CAMPAIGN
    out["prior_spec"] = prior_spec(lam)
    return out


def annotate_hash(payload: dict[str, Any], *, lam: float = DEFAULT_LAMBDA) -> dict[str, Any]:
    body = with_prior(payload, lam)
    body["run_hash"] = stable_hash(body)
    return body


def read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def jsonl_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def matching_rows(
    path: Path,
    *,
    config_hash: str | None = None,
    campaign: str = CAMPAIGN,
) -> list[dict]:
    spec = prior_spec()
    out = []
    for r in jsonl_rows(path):
        if r.get("campaign") != campaign:
            continue
        if r.get("prior_spec") != spec:
            continue
        if config_hash is not None and r.get("config_hash") != config_hash:
            continue
        out.append(r)
    return out


def assert_jsonl_current(
    path: Path,
    *,
    config_hash: str,
    campaign: str = CAMPAIGN,
) -> None:
    """Refuse to resume a file that mixes another campaign/hash."""
    if not path.is_file():
        return
    spec = prior_spec()
    for i, r in enumerate(jsonl_rows(path)):
        row_hash = r.get("config_hash") or r.get("run_hash")
        if row_hash != config_hash:
            raise RuntimeError(
                f"{path}: resume hash mismatch at line {i}: {row_hash} != {config_hash}"
            )
        if r.get("campaign") != campaign:
            raise RuntimeError(f"{path}: campaign mismatch {r.get('campaign')} != {campaign}")
        if r.get("prior_spec") != spec:
            raise RuntimeError(f"{path}: prior_spec mismatch")


def write_job_done(
    path: Path,
    *,
    job: str,
    artifact: Path,
    n: int,
    extra: dict | None = None,
) -> Path:
    payload = with_prior({
        "job": job,
        "artifact": str(artifact),
        "n": int(n),
        "sha1": file_sha1(artifact) if artifact.is_file() else None,
        **(extra or {}),
    })
    return write_done(path, payload)


def done_ok(
    marker: Path,
    *,
    artifact: Path,
    n_min: int,
    config_hash: str | None = None,
    campaign: str = CAMPAIGN,
) -> bool:
    d = read_json(marker)
    if not d:
        return False
    if d.get("campaign") != campaign:
        return False
    if d.get("prior_spec") != prior_spec():
        return False
    got_hash = d.get("config_hash") or d.get("run_hash")
    if config_hash is not None and got_hash != config_hash:
        return False
    if int(d.get("n") or 0) < int(n_min):
        return False
    return artifact.is_file()


def write_heartbeat(path: Path, payload: dict[str, Any]) -> Path:
    return write_json_atomic(path, with_prior({"ts": payload.get("ts"), **payload}))
