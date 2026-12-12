"""CLI training script for the GestureCrush power-up hand sign classifier."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from ..config import DATA_DIR, DEFAULT_MODEL_PATH
from .classifier import PowerUpClassifier
from .dataset import generate_synthetic_dataset, load_custom_csv


def train_and_save(
    output_path: Path = DEFAULT_MODEL_PATH,
    samples_per_class: int = 800,
    custom_csv: Path | None = None,
    seed: int = 42,
) -> float:
    """Train the MLP power-up classifier, print metrics, and persist to disk."""
    X, y = generate_synthetic_dataset(samples_per_class=samples_per_class, seed=seed)

    if custom_csv is not None:
        custom = load_custom_csv(custom_csv)
        if custom is not None:
            X_custom, y_custom = custom
            X = np.vstack([X, X_custom])
            y = np.concatenate([y, y_custom])
            print(f"Merged {len(y_custom)} custom samples from {custom_csv}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    clf = PowerUpClassifier().fit(X_train, y_train)
    y_pred = clf.pipeline.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))

    print(f"Validation Accuracy: {acc * 100:.2f}% ({len(X_test)} test samples)")
    print(classification_report(y_test, y_pred, digits=4))

    saved = clf.save(output_path)
    print(f"Saved trained classifier to {saved}")
    return acc


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GestureCrush power-up gesture classifier")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to save the trained .joblib model",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=800,
        help="Synthetic samples generated per gesture class",
    )
    parser.add_argument(
        "--custom-csv",
        type=Path,
        default=DATA_DIR / "custom_gestures.csv",
        help="Optional CSV of webcam-recorded 21x3 landmarks to merge",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_and_save(
        output_path=args.output,
        samples_per_class=args.samples_per_class,
        custom_csv=args.custom_csv,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
