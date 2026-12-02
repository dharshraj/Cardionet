"""
CardioNet - Module 4: Augmented Model Training + Comparative Evaluation
Trains 1D-CNN on augmented data and compares with baseline.
Produces side-by-side metric comparisons and plots.
"""

import os
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras import callbacks, optimizers
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score
)

from config import (
    OUTPUT_DIR, MODEL_DIR, PLOTS_DIR,
    NUM_CLASSES, CLASS_NAMES, CNN_CONFIG
)
from train_baseline import build_1d_cnn, get_class_weights, plot_training_history


# ─────────────────────────────────────────────
# Load augmented data
# ─────────────────────────────────────────────

def load_augmented_data():
    aug_path  = os.path.join(OUTPUT_DIR, 'augmented_train_data.npz')
    test_path = os.path.join(OUTPUT_DIR, 'test_data.npz')
    if not os.path.exists(aug_path):
        raise FileNotFoundError(
            f"Augmented data not found at {aug_path}\n"
            "Run gan_augment.py first."
        )
    aug  = np.load(aug_path)
    test = np.load(test_path)
    X_train = aug['X'][..., np.newaxis]
    y_train = aug['y']
    X_test  = test['X'][..., np.newaxis]
    y_test  = test['y']
    return X_train, y_train, X_test, y_test


# ─────────────────────────────────────────────
# Evaluation helpers
# ─────────────────────────────────────────────

def compute_metrics(model, X_test, y_test) -> dict:
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)

    report = classification_report(
        y_test, y_pred, target_names=CLASS_NAMES,
        zero_division=0, output_dict=True
    )
    return {
        'accuracy':  round(float(accuracy_score(y_test, y_pred)), 4),
        'macro_f1':  round(float(f1_score(y_test, y_pred, average='macro', zero_division=0)), 4),
        'macro_precision': round(float(precision_score(y_test, y_pred, average='macro', zero_division=0)), 4),
        'macro_recall':    round(float(recall_score(y_test, y_pred, average='macro', zero_division=0)), 4),
        'per_class': {
            cls: {
                'precision': round(report[cls]['precision'], 4),
                'recall':    round(report[cls]['recall'],    4),
                'f1-score':  round(report[cls]['f1-score'],  4),
                'support':   int(report[cls]['support'])
            }
            for cls in CLASS_NAMES
        },
        'y_pred': y_pred.tolist()
    }


def plot_confusion_matrix(y_true, y_pred, prefix: str):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(f'CardioNet {prefix} — Confusion Matrix (Normalised)')
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f'{prefix}_confusion_matrix.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────
# Comparative plots
# ─────────────────────────────────────────────

def plot_metric_comparison(baseline_metrics: dict, augmented_metrics: dict):
    """Bar chart comparing baseline vs augmented across all metrics."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Overall metrics — use .get() so missing keys in old baseline JSON are handled
    metric_keys   = ['accuracy', 'macro_f1', 'macro_precision', 'macro_recall']
    metric_labels = ['Accuracy', 'Macro F1', 'Macro Precision', 'Macro Recall']
    # Only include metrics present in both dicts
    pairs = [(l, k) for l, k in zip(metric_labels, metric_keys)
             if baseline_metrics.get(k) is not None and augmented_metrics.get(k) is not None]
    metric_labels = [p[0] for p in pairs]
    metric_keys   = [p[1] for p in pairs]
    baseline_vals  = [baseline_metrics[k] for k in metric_keys]
    augmented_vals = [augmented_metrics[k] for k in metric_keys]

    x = np.arange(len(metric_keys))
    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - 0.2, baseline_vals,  0.35, label='Baseline',  color='steelblue')
    b2 = ax.bar(x + 0.2, augmented_vals, 0.35, label='Augmented', color='darkorange')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel('Score')
    ax.set_ylim(0, 1.1)
    ax.set_title('CardioNet — Baseline vs GAN-Augmented: Overall Metrics')
    ax.legend()
    ax.bar_label(b1, fmt='%.3f', padding=3, fontsize=8)
    ax.bar_label(b2, fmt='%.3f', padding=3, fontsize=8)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, 'comparison_overall.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")

    # Per-class F1 comparison
    base_f1  = [baseline_metrics['per_class'][c]['f1-score']  for c in CLASS_NAMES]
    aug_f1   = [augmented_metrics['per_class'][c]['f1-score'] for c in CLASS_NAMES]
    base_rec = [baseline_metrics['per_class'][c]['recall']    for c in CLASS_NAMES]
    aug_rec  = [augmented_metrics['per_class'][c]['recall']   for c in CLASS_NAMES]

    x = np.arange(NUM_CLASSES)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    b1 = ax1.bar(x - 0.2, base_f1,  0.35, label='Baseline',  color='steelblue')
    b2 = ax1.bar(x + 0.2, aug_f1,   0.35, label='Augmented', color='darkorange')
    ax1.set_xticks(x)
    ax1.set_xticklabels(CLASS_NAMES)
    ax1.set_ylabel('F1-Score')
    ax1.set_ylim(0, 1.1)
    ax1.set_title('Per-Class F1-Score Comparison')
    ax1.legend()
    ax1.bar_label(b1, fmt='%.3f', padding=3, fontsize=8)
    ax1.bar_label(b2, fmt='%.3f', padding=3, fontsize=8)
    ax1.grid(True, alpha=0.3, axis='y')

    b3 = ax2.bar(x - 0.2, base_rec, 0.35, label='Baseline',  color='steelblue')
    b4 = ax2.bar(x + 0.2, aug_rec,  0.35, label='Augmented', color='darkorange')
    ax2.set_xticks(x)
    ax2.set_xticklabels(CLASS_NAMES)
    ax2.set_ylabel('Recall')
    ax2.set_ylim(0, 1.1)
    ax2.set_title('Per-Class Recall Comparison')
    ax2.legend()
    ax2.bar_label(b3, fmt='%.3f', padding=3, fontsize=8)
    ax2.bar_label(b4, fmt='%.3f', padding=3, fontsize=8)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.suptitle('CardioNet — Baseline vs GAN-Augmented: Per-Class Metrics', fontsize=12)
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, 'comparison_per_class.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")


def print_comparison_table(baseline: dict, augmented: dict):
    """Print a clean side-by-side comparison table."""
    print(f"\n{'='*65}")
    print(f"  CardioNet — Baseline vs Augmented Comparison")
    print(f"{'='*65}")
    print(f"  {'Metric':<22} {'Baseline':>12} {'Augmented':>12} {'Delta':>10}")
    print(f"{'─'*65}")

    overall_keys = ['accuracy', 'macro_f1', 'macro_precision', 'macro_recall']
    for k in overall_keys:
        b = baseline.get(k)
        a = augmented.get(k)
        if b is None or a is None:
            continue   # skip keys missing from older saved files
        delta = a - b
        sign = '+' if delta >= 0 else ''
        print(f"  {k.replace('_', ' ').title():<22} {b:>12.4f} {a:>12.4f} {sign+f'{delta:.4f}':>10}")

    print(f"{'─'*65}")
    print(f"  {'Class':<6} {'Metric':<16} {'Baseline':>10} {'Augmented':>10} {'Delta':>10}")
    print(f"{'─'*65}")
    for cls in CLASS_NAMES:
        for metric in ['recall', 'f1-score']:
            b = baseline['per_class'][cls][metric]
            a = augmented['per_class'][cls][metric]
            delta = a - b
            sign = '+' if delta >= 0 else ''
            print(f"  {cls:<6} {metric:<16} {b:>10.4f} {a:>10.4f} {sign+f'{delta:.4f}':>10}")
    print(f"{'='*65}")


# ─────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────

def train_augmented():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 55)
    print("  CardioNet — Module 4: Augmented Model Training")
    print("=" * 55)

    # ── Load augmented training data ─────────────────────────
    print("\nLoading augmented training data...")
    X_train, y_train, X_test, y_test = load_augmented_data()
    print(f"  X_train: {X_train.shape}  y_train: {y_train.shape}")
    print(f"  X_test : {X_test.shape}   y_test : {y_test.shape}")

    # ── Build model ──────────────────────────────────────────
    print("\nBuilding augmented 1D-CNN model...")
    model = build_1d_cnn(CNN_CONFIG['input_shape'], NUM_CLASSES, CNN_CONFIG)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=CNN_CONFIG['learning_rate']),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    class_weights = get_class_weights(y_train)

    # ── Callbacks ────────────────────────────────────────────
    model_path = os.path.join(MODEL_DIR, 'augmented_model.keras')
    cb_list = [
        callbacks.EarlyStopping(
            monitor='val_loss', patience=CNN_CONFIG['patience'],
            restore_best_weights=True, verbose=1
        ),
        callbacks.ModelCheckpoint(
            model_path, monitor='val_accuracy',
            save_best_only=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5,
            min_lr=1e-6, verbose=1
        )
    ]

    # ── Train ────────────────────────────────────────────────
    print(f"\nTraining augmented model for up to {CNN_CONFIG['epochs']} epochs...")
    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=CNN_CONFIG['epochs'],
        batch_size=CNN_CONFIG['batch_size'],
        class_weight=class_weights,
        callbacks=cb_list,
        verbose=1
    )

    plot_training_history(history, 'Augmented')

    # ── Evaluate augmented model ─────────────────────────────
    print("\nEvaluating augmented model...")
    aug_metrics = compute_metrics(model, X_test, y_test)
    plot_confusion_matrix(y_test, aug_metrics.pop('y_pred'), 'Augmented')

    print(f"  Accuracy : {aug_metrics['accuracy']*100:.2f}%")
    print(f"  Macro F1 : {aug_metrics['macro_f1']:.4f}")

    # ── Load baseline metrics for comparison ─────────────────
    baseline_path = os.path.join(OUTPUT_DIR, 'baseline_metrics.json')
    if os.path.exists(baseline_path):
        with open(baseline_path) as f:
            baseline_metrics = json.load(f)
        print_comparison_table(baseline_metrics, aug_metrics)
        plot_metric_comparison(baseline_metrics, aug_metrics)
    else:
        print("\n  [INFO] Baseline metrics not found — skipping comparison.")
        print("  Run train_baseline.py first for comparison plots.")

    # ── Save augmented metrics ────────────────────────────────
    aug_path = os.path.join(OUTPUT_DIR, 'augmented_metrics.json')
    with open(aug_path, 'w') as f:
        json.dump(aug_metrics, f, indent=2)

    print(f"\n  Metrics saved → {aug_path}")
    print(f"  Model  saved  → {model_path}")
    print("\n  Augmented training complete.")

    return model, aug_metrics


if __name__ == '__main__':
    train_augmented()
