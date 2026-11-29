"""Train a small, reproducible cataract image baseline from train/{immature,mature}."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "train"
MODEL_DIR = ROOT / "model"
MODEL_PATH = MODEL_DIR / "cataract_baseline.json"
CLASSES = ["immature", "mature"]


def extract_features(image: Image.Image) -> list[float]:
    """Compact handcrafted features; useful baseline, not a clinical grader."""
    image = image.convert("RGB")
    width, height = image.size
    side = int(min(width, height) * 0.72)
    left, top = (width - side) // 2, (height - side) // 2
    crop = image.crop((left, top, left + side, top + side)).resize((64, 64))
    rgb = np.asarray(crop, dtype=np.float32) / 255.0
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2])

    hist, _ = np.histogram(gray, bins=16, range=(0, 1), density=False)
    hist = hist.astype(np.float32) / gray.size
    grid = np.asarray([gray[y:y+16, x:x+16].mean()
                       for y in range(0, 64, 16) for x in range(0, 64, 16)])
    saturation = rgb.max(axis=2) - rgb.min(axis=2)
    stats = np.asarray([gray.mean(), gray.std(), np.median(gray),
                        saturation.mean(), rgb[:, :, 0].mean(),
                        rgb[:, :, 1].mean(), rgb[:, :, 2].mean()], dtype=np.float32)
    return np.concatenate((hist, grid, stats)).astype(float).tolist()


def load_data():
    examples = []
    for label, class_name in enumerate(CLASSES):
        folder = DATA_DIR / class_name
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for path in files:
            try:
                with Image.open(path) as image:
                    examples.append((path.stem.split(".rf.")[0], label, extract_features(image)))
            except Exception as exc:
                print(f"Skipping unreadable image {path.name}: {exc}")
    return examples


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def main():
    examples = load_data()
    if len(examples) < 10:
        raise SystemExit("Expected labeled images in train/immature and train/mature.")

    # Split by original source stem so near-duplicate Roboflow exports stay together.
    by_class = defaultdict(lambda: defaultdict(list))
    for group, label, feature in examples:
        by_class[label][group].append(feature)
    rng = random.Random(42)
    train_rows, test_rows = [], []
    train_group_count = 0
    test_group_count = 0
    for label, groups in by_class.items():
        keys = sorted(groups)
        rng.shuffle(keys)
        n_test = max(1, round(len(keys) * 0.2))
        heldout = set(keys[:n_test])
        test_group_count += len(heldout)
        train_group_count += len(keys) - len(heldout)
        for key, feats in groups.items():
            target = test_rows if key in heldout else train_rows
            target.extend((feat, label) for feat in feats)

    x_train = np.asarray([r[0] for r in train_rows], dtype=np.float64)
    y_train = np.asarray([r[1] for r in train_rows], dtype=np.float64)
    x_test = np.asarray([r[0] for r in test_rows], dtype=np.float64)
    y_test = np.asarray([r[1] for r in test_rows], dtype=np.float64)
    mean, scale = x_train.mean(axis=0), x_train.std(axis=0)
    scale[scale < 1e-6] = 1.0
    x_train = (x_train - mean) / scale
    x_test = (x_test - mean) / scale
    x_train = np.column_stack((np.ones(len(x_train)), x_train))
    x_test = np.column_stack((np.ones(len(x_test)), x_test))

    weights = np.zeros(x_train.shape[1], dtype=np.float64)
    # Full-batch gradient descent for regularized binary logistic regression.
    for step in range(1800):
        probs = sigmoid(x_train @ weights)
        gradient = (x_train.T @ (probs - y_train)) / len(y_train)
        gradient[1:] += 0.002 * weights[1:]
        weights -= 0.08 * gradient

    probabilities = sigmoid(x_test @ weights)
    predictions = (probabilities >= 0.5).astype(int)
    confusion = [[int(((y_test == truth) & (predictions == pred)).sum())
                  for pred in (0, 1)] for truth in (0, 1)]
    accuracy = float((predictions == y_test).mean())
    sensitivity = float(confusion[1][1] / max(1, confusion[1][0] + confusion[1][1]))
    specificity = float(confusion[0][0] / max(1, confusion[0][0] + confusion[0][1]))
    metrics = {
        "accuracy": accuracy, "sensitivity_mature": sensitivity,
        "specificity_immature": specificity,
        "confusion_matrix": confusion,
        "class_order": CLASSES,
        "train_images": len(train_rows), "holdout_images": len(test_rows),
        "source_groups_train": train_group_count,
        "source_groups_holdout": test_group_count,
        "split_note": "80/20 source-stem holdout; near-duplicate exports are grouped by filename stem",
        "warning": "Small, two-label dataset; results are research-only and are not clinical performance estimates.",
    }
    result = {
        "model_type": "regularized_logistic_regression_handcrafted_features",
        "classes": CLASSES,
        "feature_mean": mean.tolist(), "feature_scale": scale.tolist(),
        "weights": weights.tolist(), "metrics": metrics,
    }
    MODEL_DIR.mkdir(exist_ok=True)
    MODEL_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"model": str(MODEL_PATH), "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
