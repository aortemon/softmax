#!/usr/bin/env python3
"""Генерация эталонных данных softmax (numpy, float32, row-major)."""

import json
from pathlib import Path

import numpy as np

# Кейсы включают "нечётные" размеры для проверки хвостов векторизации.
CASES = [
    (1, 1),
    (2, 3),
    (7, 9),
    (127, 129),
    (129, 127),
    (128, 128),
    (256, 512),
    (512, 256),
    (1000, 1000),
    (1024, 1024),
    (2048, 128),
    (128, 2048),
]

SEED = 12345
DATA_DIR = Path(__file__).resolve().parent.parent / "tests" / "data"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Удаляем старые эталоны, чтобы не осталось устаревших кейсов.
    for old in list(DATA_DIR.glob("X_*.bin")) + list(DATA_DIR.glob("Y_*.bin")):
        old.unlink()

    rng = np.random.default_rng(SEED)
    manifest = []

    for m, n in CASES:
        x = rng.standard_normal((m, n), dtype=np.float32)
        # Большие сдвиги проверяют численную устойчивость (вычитание максимума).
        if m >= 1:
            x[0] += np.float32(1000.0)
        if m >= 2:
            x[1] -= np.float32(500.0)
        x = x.astype(np.float32)

        shifted = x - x.max(axis=1, keepdims=True)
        exp = np.exp(shifted, dtype=np.float32)
        denom = exp.sum(axis=1, keepdims=True, dtype=np.float32)
        y = (exp / denom).astype(np.float32)

        x_name = f"X_{m}_{n}.bin"
        y_name = f"Y_{m}_{n}.bin"
        x.tofile(DATA_DIR / x_name)
        y.tofile(DATA_DIR / y_name)
        manifest.append({"M": m, "N": n, "x": x_name, "y": y_name})
        print(f"{m:5d} x {n:5d}  ->  {x_name}, {y_name}")

    meta = {
        "task": "softmax",
        "axis": 1,
        "dtype": "float32",
        "order": "row-major",
        "seed": SEED,
        "numpy_version": np.__version__,
        "cases": manifest,
    }
    (DATA_DIR / "manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Generated {len(manifest)} cases in {DATA_DIR}")


if __name__ == "__main__":
    main()
