"""
CardioNet - Module 2: Baseline 1D-CNN Classifier
Trains on real data only (no augmentation).
Saves model weights, training history, and evaluation metrics.
"""

import os
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score
)
import seaborn as sns

from config import (
    OUTPUT_DIR, MODEL_DIR, PLOTS_DIR,
    SEGMENT_LENGTH, NUM_CLASSES, CLASS_NAMES,
    CNN_CONFIG
)


# ─────────────────────────────────────────────
# Model Definition
# ─────────────────────────────────────────────

def build_1d_cnn(input_shape, num_classes, config):
    """
    Build a 1D-CNN for ECG heartbeat classification.
    Architecture:
        [Conv1D → BN → ReLU → MaxPool] x3
        → Flatten → Dense(128) → Dropout → Softmax
    """
    inp = layers.Input(shape=input_shape, name='ecg_input')
    x = inp

    for i, (f, k) in enumerate(zip(config['filters'], config['kernel_sizes'])):
        x = layers.Conv1D(f, k, padding='same', name=f'conv{i+1}')(x)
        x = layers.BatchNormalization(name=f'bn{i+1}')(x)
        x = layers.Activation('relu', name=f'relu{i+1}')(x)
        x = layers.MaxPooling1D(config['pool_size'], name=f'pool{i+1}')(x)

    x = layers.Flatten(name='flatten')(x)
    x = layers.Dense(config['dense_units'], activation='relu', name='dense1')(x)
    x = layers.Dropout(config['dropout_rate'], name='dropout')(x)
    out = layers.Dense(num_classes, activation='softmax', name='output')(x)

    model = models.Model(inp, out, name='CardioNet_Baseline')
    return model


# ─────────────────────────────────────────────
# Training helpers
# ─────────────────────────────────────────────

def load_data():
    """Load preprocessed train/test arrays."""
    train_path = os.path.join(OUTPUT_DIR, 'train_data.npz')
    test_path  = os.path.join(OUTPUT_DIR, 'test_data.npz')
    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Train data not found at {train_path}\n"
            "Run preprocess.py first."
        )
    train = np.load(train_path)
    test  = np.load(test_path)
    X_train = train['X'][..., np.newaxis]  # (N, 360, 1)
    y_train = train['y']
    X_test  = test['X'][..., np.newaxis]
    y_test  = test['y']
    return X_train, y_train, X_test, y_test


def get_class_weights(y: np.ndarray) -> dict:
    """Compute balanced class weights to handle class imbalance."""
    classes = np.arange(NUM_CLASSES)
    weights = compute_class_weight('balanced', classes=classes, y=y)
    return {i: w for i, w in enumerate(weights)}


def plot_training_history(history, prefix: str):
    """Save loss and accuracy curves."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history['loss'],     label='Train Loss')
    ax1.plot(history.history['val_loss'], label='Val Loss')
    ax1.set_title(f'{prefix} — Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history.history['accuracy'],     label='Train Acc')
    ax2.plot(history.history['val_accuracy'], label='Val Acc')
    ax2.set_title(f'{prefix} — Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, f'{prefix}_training_history.png')
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved training history → {out_path}")


def plot_confusion_matrix(y_true, y_pred, prefix: str):
    """Save a normalised confusion matrix heatmap."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(f'CardioNet {prefix} — Confusion Matrix (Normalised)')
    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, f'{prefix}_confusion_matrix.png')
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved confusion matrix → {out_path}")


def evaluate_model(model, X_test, y_test, prefix: str) -> dict:
    """Compute and print full evaluation metrics."""
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)

    acc      = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    report   = classification_report(
        y_test, y_pred,
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True
    )

    print(f"\n{'='*55}")
    print(f"  {prefix} Evaluation Results")
    print(f"{'='*55}")
    print(f"  Overall Accuracy : {acc*100:.2f}%")
    print(f"  Macro F1-Score   : {macro_f1:.4f}")
    print(f"\n  Per-class report:")
    print(classification_report(y_test, y_pred,
                                 target_names=CLASS_NAMES,
                                 zero_division=0))

    # Confusion matrix plot
    plot_confusion_matrix(y_test, y_pred, prefix)

    metrics = {
        'accuracy':        round(float(acc), 4),
        'macro_f1':        round(float(macro_f1), 4),
        'macro_precision': round(float(precision_score(y_test, y_pred, average='macro', zero_division=0)), 4),
        'macro_recall':    round(float(recall_score(y_test, y_pred,    average='macro', zero_division=0)), 4),
        'per_class': {
            cls: {
                'precision': round(report[cls]['precision'], 4),
                'recall':    round(report[cls]['recall'],    4),
                'f1-score':  round(report[cls]['f1-score'],  4),
                'support':   int(report[cls]['support'])
            }
            for cls in CLASS_NAMES
        }
    }
    return metrics


# ─────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────

def train_baseline():
    """Full baseline training pipeline."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 55)
    print("  CardioNet — Module 2: Baseline 1D-CNN Training")
    print("=" * 55)

    # ── Load data ────────────────────────────────────────────
    print("\nLoading preprocessed data...")
    X_train, y_train, X_test, y_test = load_data()
    print(f"  X_train: {X_train.shape}  y_train: {y_train.shape}")
    print(f"  X_test : {X_test.shape}   y_test : {y_test.shape}")

    # ── Build model ──────────────────────────────────────────
    print("\nBuilding 1D-CNN model...")
    model = build_1d_cnn(CNN_CONFIG['input_shape'], NUM_CLASSES, CNN_CONFIG)
    model.summary()

    # ── Compile ──────────────────────────────────────────────
    model.compile(
        optimizer=optimizers.Adam(learning_rate=CNN_CONFIG['learning_rate']),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # ── Class weights for imbalance ───────────────────────────
    class_weights = get_class_weights(y_train)
    print(f"\n  Class weights: {class_weights}")

    # ── Callbacks ────────────────────────────────────────────
    model_path = os.path.join(MODEL_DIR, 'baseline_model.keras')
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
    print(f"\nTraining for up to {CNN_CONFIG['epochs']} epochs "
          f"(batch={CNN_CONFIG['batch_size']})...")
    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=CNN_CONFIG['epochs'],
        batch_size=CNN_CONFIG['batch_size'],
        class_weight=class_weights,
        callbacks=cb_list,
        verbose=1
    )

    # ── Training curves ──────────────────────────────────────
    plot_training_history(history, 'Baseline')

    # ── Evaluate ─────────────────────────────────────────────
    print("\nEvaluating on test set...")
    metrics = evaluate_model(model, X_test, y_test, 'Baseline')

    # ── Save metrics ─────────────────────────────────────────
    metrics_path = os.path.join(OUTPUT_DIR, 'baseline_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Metrics saved → {metrics_path}")
    print(f"  Model  saved  → {model_path}")
    print("\n  Baseline training complete.")

    return model, metrics


if __name__ == '__main__':
    train_baseline()
