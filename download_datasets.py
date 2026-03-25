#!/usr/bin/env python3
"""
Download and cache all datasets used by the experiment suite.

This script mirrors the dataset sources used in `run_experiments.py`:
- MNIST
- Fashion-MNIST
- EMNIST Letters
- Covertype
- HIGGS
- Adult Income
- Default of Credit Card Clients
- Breast Cancer Wisconsin (local sklearn dataset; no network download)

Examples:
    python download_datasets.py
    python download_datasets.py --data-home ./data/openml_cache
    python download_datasets.py --datasets mnist fashion_mnist higgs
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

import numpy as np
from sklearn.datasets import fetch_openml, load_breast_cancer


DATASET_CHOICES = [
    "mnist",
    "fashion_mnist",
    "emnist_letters",
    "covertype",
    "higgs",
    "adult",
    "credit_default",
    "breast_cancer",
]


def _fetch_openml_with_fallback(
    candidates: Sequence[Dict[str, Any]],
    dataset_label: str,
    *,
    data_home: str | None,
    as_frame: bool,
    parser: str = "auto",
):
    errors: list[str] = []
    for spec in candidates:
        fetch_kwargs = dict(spec)
        fetch_kwargs["data_home"] = data_home
        fetch_kwargs["as_frame"] = as_frame
        fetch_kwargs["parser"] = parser
        try:
            return fetch_openml(**fetch_kwargs)
        except Exception as exc:
            errors.append(f"{spec}: {exc}")
    joined = "; ".join(errors)
    raise RuntimeError(f"Unable to fetch '{dataset_label}'. Tried: {joined}")


def _describe_bunch(name: str, bunch: Any) -> None:
    data = getattr(bunch, "data", None)
    target = getattr(bunch, "target", None)
    n_rows = getattr(data, "shape", [len(data) if data is not None else 0])[0] if data is not None else 0
    n_cols = getattr(data, "shape", [0, 0])[1] if getattr(data, "shape", None) is not None else 0
    target_len = len(target) if target is not None else 0
    print(f"[OK] {name}: rows={n_rows}, cols={n_cols}, targets={target_len}")


def _describe_arrays(name: str, X: np.ndarray, y: np.ndarray) -> None:
    print(f"[OK] {name}: rows={X.shape[0]}, cols={X.shape[1]}, targets={len(y)}")


def _load_emnist_letters_with_fallback(data_home: str | None) -> tuple[np.ndarray, np.ndarray]:
    errors: list[str] = []
    try:
        bunch = fetch_openml(
            "EMNIST_Letters",
            data_home=data_home,
            as_frame=False,
            parser="auto",
        )
        return bunch.data.astype(np.float32) / 255.0, bunch.target.astype(int)
    except Exception as exc:
        errors.append(f"OpenML: {exc}")

    try:
        from torchvision.datasets import EMNIST
    except Exception as exc:
        errors.append(f"torchvision import: {exc}")
        raise RuntimeError("EMNIST Letters could not be downloaded. " + "; ".join(errors))

    try:
        root = Path(data_home).expanduser().resolve() / "torchvision" if data_home else Path.home() / ".cache" / "torchvision"
        splits = [
            EMNIST(root=str(root), split="letters", train=True, download=True),
            EMNIST(root=str(root), split="letters", train=False, download=True),
        ]
        X_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        for split in splits:
            X_parts.append(split.data.numpy().reshape(len(split.data), -1).astype(np.float32) / 255.0)
            y_parts.append(split.targets.numpy().astype(int))
        return np.concatenate(X_parts, axis=0), np.concatenate(y_parts, axis=0)
    except Exception as exc:
        errors.append(f"torchvision EMNIST: {exc}")
        raise RuntimeError("EMNIST Letters could not be downloaded. " + "; ".join(errors))


def download_mnist(data_home: str | None) -> None:
    bunch = fetch_openml(
        "mnist_784",
        version=1,
        data_home=data_home,
        as_frame=False,
        parser="auto",
    )
    _describe_bunch("MNIST", bunch)


def download_fashion_mnist(data_home: str | None) -> None:
    bunch = fetch_openml(
        "Fashion-MNIST",
        version=1,
        data_home=data_home,
        as_frame=False,
        parser="auto",
    )
    _describe_bunch("Fashion-MNIST", bunch)


def download_emnist_letters(data_home: str | None) -> None:
    X, y = _load_emnist_letters_with_fallback(data_home)
    _describe_arrays("EMNIST Letters", X, y)


def download_covertype(data_home: str | None) -> None:
    bunch = fetch_openml(
        "covertype",
        version=3,
        data_home=data_home,
        as_frame=False,
        parser="auto",
    )
    _describe_bunch("Covertype", bunch)


def download_higgs(data_home: str | None) -> None:
    bunch = fetch_openml(
        "HIGGS",
        version=1,
        data_home=data_home,
        as_frame=False,
        parser="auto",
    )
    _describe_bunch("HIGGS", bunch)


def download_adult(data_home: str | None) -> None:
    bunch = _fetch_openml_with_fallback(
        [
            {"data_id": 1590},
            {"name": "adult", "version": 2},
            {"name": "adult", "version": 1},
        ],
        "Adult Income",
        data_home=data_home,
        as_frame=True,
    )
    _describe_bunch("Adult Income", bunch)


def download_credit_default(data_home: str | None) -> None:
    bunch = _fetch_openml_with_fallback(
        [
            {"data_id": 45020},
            {"data_id": 42477},
            {"name": "default-of-credit-card-clients", "version": 1},
        ],
        "Default of Credit Card Clients",
        data_home=data_home,
        as_frame=True,
    )
    _describe_bunch("Default of Credit Card Clients", bunch)


def download_breast_cancer(_: str | None) -> None:
    bunch = load_breast_cancer(as_frame=True)
    _describe_bunch("Breast Cancer Wisconsin", bunch)


DOWNLOADERS = {
    "mnist": download_mnist,
    "fashion_mnist": download_fashion_mnist,
    "emnist_letters": download_emnist_letters,
    "covertype": download_covertype,
    "higgs": download_higgs,
    "adult": download_adult,
    "credit_default": download_credit_default,
    "breast_cancer": download_breast_cancer,
}


def _normalize_requested_datasets(requested: Iterable[str]) -> list[str]:
    selected = list(requested)
    if not selected or "all" in selected:
        return list(DATASET_CHOICES)
    unknown = sorted(set(selected) - set(DATASET_CHOICES))
    if unknown:
        raise ValueError(f"Unknown dataset(s): {', '.join(unknown)}")
    seen = set()
    ordered: list[str] = []
    for name in selected:
        if name not in seen:
            ordered.append(name)
            seen.add(name)
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and cache datasets used by the OOD experiments.")
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=["all"],
        help=f"Datasets to download. Choices: all, {', '.join(DATASET_CHOICES)}",
    )
    parser.add_argument(
        "--data-home",
        type=str,
        default=None,
        help="Optional sklearn/OpenML cache directory. Defaults to sklearn's standard cache.",
    )
    args = parser.parse_args()

    datasets = _normalize_requested_datasets(args.datasets)
    data_home = str(Path(args.data_home).expanduser().resolve()) if args.data_home else None
    if data_home:
        Path(data_home).mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Using data cache: {data_home}")
    else:
        print("[INFO] Using sklearn default data cache.")

    print("[INFO] Downloading datasets used by the experiments...")
    for name in datasets:
        print(f"[INFO] Fetching {name}...")
        DOWNLOADERS[name](data_home)
    print("[DONE] Dataset download pass completed.")


if __name__ == "__main__":
    main()
