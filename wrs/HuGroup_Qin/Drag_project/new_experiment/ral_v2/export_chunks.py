"""Merge chunked D_path pickles into one file for family_aware_ebm export."""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

from data_collection.d_path_pickle import iter_d_path_records


def _sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def gated_chunks(output_root: Path) -> list[Path]:
    cdir = Path(output_root) / "chunks"
    out = []
    for pkl in sorted(cdir.glob("chunk_*.pkl")):
        if pkl.name.endswith(".tmp"):
            continue
        done = pkl.with_suffix(".done.json")
        if not done.is_file():
            raise FileNotFoundError(done)
        info = json.loads(done.read_text())
        if info.get("sha1") != _sha1(pkl):
            raise ValueError(f"{pkl}: sha1 mismatch")
        out.append(pkl)
    if not out:
        raise FileNotFoundError(cdir)
    return out


def merge_chunks(output_root: Path, out_pkl: Path) -> int:
    chunks = gated_chunks(output_root)
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_pkl.open("wb") as fout:
        batch = []
        for cpath in chunks:
            for rec in iter_d_path_records(str(cpath)):
                batch.append(rec)
                n += 1
                if len(batch) >= 500:
                    pickle.dump(batch, fout)
                    batch = []
        if batch:
            pickle.dump(batch, fout)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--out-pkl", required=True)
    args = ap.parse_args()
    n = merge_chunks(Path(args.output_root), Path(args.out_pkl))
    print(f"merged {n} records -> {args.out_pkl}")


if __name__ == "__main__":
    main()
