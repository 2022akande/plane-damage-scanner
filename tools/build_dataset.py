"""Dataset assembly scaffold (Milestone M2).

Unifies the proxy sources (TDD §2) into one Ultralytics-format dataset under
``data/defects/`` with stratified train/val/test split manifests, applying the
config-driven class map and the rare-class merges (TDD §5.1).

This is a *scaffold*: the download/parse steps are stubbed because the source
datasets are fetched manually (Roboflow/Kaggle auth, licences). Wire each
``_ingest_*`` function to its source, then run:

    python tools/build_dataset.py --out data/defects --val 0.15 --test 0.15

It already enforces the invariant that matters: the produced ``names`` map must
match ``model.classes`` in configs/demo.yaml (same order / same ids).
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root
from scanner.config import AppConfig  # noqa: E402

# Rare classes merged into a surviving class rather than trained on <100 ex.
CLASS_MERGES = {
    "burn_mark": "corrosion",   # "surface discoloration" (TDD §5.1)
}


def load_class_map(config_path: str) -> list[str]:
    cfg = AppConfig.load(config_path)
    return cfg.model.classes


def stratified_split(samples: list[dict], val: float, test: float,
                     seed: int = 0) -> dict[str, list[dict]]:
    """Split keeping per-class proportions roughly constant."""
    by_class: dict[str, list[dict]] = {}
    for s in samples:
        by_class.setdefault(s["class"], []).append(s)
    splits = {"train": [], "val": [], "test": []}
    rng = random.Random(seed)
    for cls_samples in by_class.values():
        rng.shuffle(cls_samples)
        n = len(cls_samples)
        n_test = int(n * test)
        n_val = int(n * val)
        splits["test"].extend(cls_samples[:n_test])
        splits["val"].extend(cls_samples[n_test:n_test + n_val])
        splits["train"].extend(cls_samples[n_test + n_val:])
    return splits


def write_manifests(splits: dict[str, list[dict]], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        manifest = out / f"{name}.txt"
        manifest.write_text(
            "\n".join(i["image"] for i in items), encoding="utf-8")
        print(f"  {name}: {len(items)} samples -> {manifest}")


def write_data_yaml(out: Path, classes: list[str]) -> None:
    data = {
        "path": str(out),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: c for i, c in enumerate(classes)},
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False),
                                   encoding="utf-8")


def _ingest_sources() -> list[dict]:
    """Return a flat list of {image, class, ...} sample records.

    TODO: implement per-source ingestion (Roboflow, Kaggle, NEU-DET, synthetic
    compositing). Returns [] until wired up.
    """
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/defects")
    ap.add_argument("--config", default="configs/demo.yaml")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    classes = load_class_map(args.config)
    print(f"class map ({len(classes)}): {classes}")
    print(f"merges: {CLASS_MERGES}")

    samples = _ingest_sources()
    if not samples:
        print("no sources wired yet — see tools/build_dataset.py:_ingest_sources")
        return 0

    samples = [{**s, "class": CLASS_MERGES.get(s["class"], s["class"])}
               for s in samples]
    splits = stratified_split(samples, args.val, args.test, args.seed)
    out = Path(args.out)
    write_manifests(splits, out)
    write_data_yaml(out, classes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
