"""HaGRIDv2 annotations -> one tidy table of hands (landmarks + label + person).

HaGRIDv2 ships, for every image, the hand boxes, a gesture label per hand, the person's id and
21 MediaPipe landmarks per hand (x, y in [0, 1]). The images themselves (1.5 TB) are not needed:
this project only ever reads landmarks, exactly like the live demo does.

The train / val / test split is HaGRID's own, made by person (``user_id``), so every score in
this project is measured on people the model never saw.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import EXCLUDED, HAGRID_TO_NUMBER, PROCESSED, RAW

SPLITS = ("train", "val", "test")
LM_COLS = [f"{a}{i}" for i in range(21) for a in "xy"]  # x0, y0, x1, y1, ...


def _meta_value(meta: dict | None, key: str, i: int):
    if not meta or key not in meta:
        return None
    v = meta[key]
    if isinstance(v, list):
        return v[i] if i < len(v) else (v[0] if v else None)
    return v


def parse_file(path: Path, split: str) -> pd.DataFrame:
    """One HaGRID per-gesture JSON -> rows of hands with landmarks."""
    data = json.loads(Path(path).read_text())
    rows, lms = [], []
    for image_id, ann in data.items():
        labels = ann.get("labels") or []
        landmarks = ann.get("hand_landmarks") or []
        meta = ann.get("meta")
        for i, label in enumerate(labels):
            if label in EXCLUDED or label not in HAGRID_TO_NUMBER:
                continue
            if i >= len(landmarks) or len(landmarks[i]) != 21:
                continue  # MediaPipe found no hand in that box
            lm = np.asarray(landmarks[i], dtype=np.float32)
            if lm.shape != (21, 2) or not np.isfinite(lm).all():
                continue
            rows.append(
                (split, image_id, i, ann.get("user_id"), label, HAGRID_TO_NUMBER[label],
                 _meta_value(meta, "age", i), _meta_value(meta, "gender", i),
                 _meta_value(meta, "race", i))
            )  # fmt: skip
            lms.append(lm.reshape(-1))
    cols = ["split", "image_id", "hand", "user_id", "gesture", "number", "age", "gender", "race"]
    df = pd.DataFrame(rows, columns=cols)
    df[LM_COLS] = np.asarray(lms, dtype=np.float32).reshape(-1, 42) if lms else np.zeros((0, 42))
    return df


def build(raw: Path = RAW, out: Path = PROCESSED, log=print) -> dict[str, int]:
    """Parse every split once into ``data/processed/hands_<split>.parquet``."""
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in SPLITS:
        parts = []
        for f in sorted((raw / split).glob("*.json")):
            if f.stem in EXCLUDED or f.stem not in HAGRID_TO_NUMBER:
                continue
            df = parse_file(f, split)
            parts.append(df)
            log(f"{split:5s} {f.stem:16s} {len(df):7d} hands")
        df = pd.concat(parts, ignore_index=True)
        df["number"] = df["number"].astype(np.int8)
        df.to_parquet(out / f"hands_{split}.parquet", index=False)
        counts[split] = len(df)
    return counts


def load(split: str, path: Path = PROCESSED) -> pd.DataFrame:
    return pd.read_parquet(path / f"hands_{split}.parquet")


def landmarks(df: pd.DataFrame) -> np.ndarray:
    """(N, 21, 2) float32 landmark array of a hands table."""
    return df[LM_COLS].to_numpy(np.float32).reshape(-1, 21, 2)
