"""Shared helpers for the demo scripts: paths, export for the web demo, figure style."""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
EXPORT = RESULTS / "export"
EXPORT.mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "image.interpolation": "nearest"})


def arr(a, dtype="f4") -> dict:
    """Pack an array as base64 for the browser demo."""
    if torch.is_tensor(a):
        a = a.detach().cpu().numpy()
    a = np.ascontiguousarray(np.asarray(a).astype("<" + dtype))
    return {"shape": list(a.shape), "dtype": dtype, "b64": base64.b64encode(a.tobytes()).decode()}


def save_export(name: str, payload: dict) -> None:
    (EXPORT / f"{name}.json").write_text(json.dumps(payload))


def save_metrics(name: str, metrics: dict) -> None:
    (RESULTS / f"{name}.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"[{name}] " + json.dumps(metrics, ensure_ascii=False))


def savefig(fig, name: str) -> None:
    fig.savefig(RESULTS / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def seed_all(s: int = 0) -> None:
    np.random.seed(s)
    torch.manual_seed(s)
