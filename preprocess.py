"""
CardioNet - Module 1: Preprocessing
Loads MIT-BIH records, filters signals, segments beats,
maps to AAMI classes, and saves train/test splits as .npz files.
"""

import os
import numpy as np
import wfdb
from scipy.signal import butter, filtfilt
from collections import Counter
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

from config import (
    DATA_DIR, OUTPUT_DIR, PLOTS_DIR,
    SAMPLING_RATE, WINDOW_SIZE, SEGMENT_LENGTH,
    LOWCUT, HIGHCUT, FILTER_ORDER,
    AAMI_CLASSES, CLASS_NAMES, NUM_CLASSES,
    TRAIN_RECORDS, TEST_RECORDS
)

# ─────────────────────────────────────────────
# Build reverse lookup: symbol → AAMI index
# ─────────────────────────────────────────────
SYMBOL_TO_IDX = {}
for idx, cls in enumerate(CLASS_NAMES):
    for sym in AAMI_CLASSES[cls]:
        SYMBOL_TO_IDX[sym] = idx


def bandpass_filter(signal: np.ndarray, lowcut: float, highcut: float,
                    fs: int, order: int = 2) -> np.ndarray:
    """Apply a Butterworth bandpass filter to remove noise and baseline wander."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal)


def load_record(record_id: str, data_dir: str):
    """
    Load a single MIT-BIH record.
    Returns (signal_lead1, annotations) or (None, None) on failure.
    """
    record_path = os.path.join(data_dir, record_id)
    try:
        record = wfdb.rdrecord(record_path)
        annotation = wfdb.rdann(record_path, 'atr')
        # Use MLII lead (index 0) — standard for MIT-BIH
        signal = record.p_signal[:, 0].astype(np.float32)
        return signal, annotation
    except Exception as e:
        print(f"  [WARN] Could not load record {record_id}: {e}")
        return None, None


def extract_beats(signal: np.ndarray, annotation,
                  window: int = WINDOW_SIZE) -> tuple:
    """
    Segment signal into individual beats centred on each R-peak.
    Returns arrays of segments and their AAMI class indices.
    """
    segments, labels = [], []
    r_peaks = annotation.sample
    symbols = annotation.symbol
    sig_len = len(signal)

    for peak, sym in zip(r_peaks, symbols):
        if sym not in SYMBOL_TO_IDX:
            continue  # skip non-beat annotations
        start = peak - window
        end = peak + window
        if start < 0 or end > sig_len:
            continue  # skip edge beats
        segment = signal[start:end]
        if len(segment) != SEGMENT_LENGTH:
            continue
        segments.append(segment)
        labels.append(SYMBOL_TO_IDX[sym])

    return np.array(segments, dtype=np.float32), np.array(labels, dtype=np.int32)


def normalize_segments(segments: np.ndarray) -> np.ndarray:
    """Z-score normalize each beat segment independently."""
    mean = segments.mean(axis=1, keepdims=True)
    std = segments.std(axis=1, keepdims=True) + 1e-8
    return (segments - mean) / std


def process_record_list(record_ids: list, data_dir: str, split_name: str):
    """Process a list of record IDs and return all segments + labels."""
    all_segments, all_labels = [], []

    print(f"\nProcessing {split_name} records ({len(record_ids)} total)...")
    for rec_id in tqdm(record_ids, desc=split_name):
        signal, annotation = load_record(rec_id, data_dir)
        if signal is None:
            continue
        # Filter signal
        filtered = bandpass_filter(signal, LOWCUT, HIGHCUT, SAMPLING_RATE, FILTER_ORDER)
        # Extract beats
        segs, labels = extract_beats(filtered, annotation)
        if len(segs) == 0:
            continue
        all_segments.append(segs)
        all_labels.append(labels)

    if not all_segments:
        raise RuntimeError(f"No segments extracted for {split_name}!")

    X = np.concatenate(all_segments, axis=0)
    y = np.concatenate(all_labels, axis=0)
    return X, y


def print_class_distribution(y: np.ndarray, split_name: str):
    """Print class distribution table."""
    counts = Counter(y.tolist())
    total = len(y)
    print(f"\n{'─'*45}")
    print(f"  {split_name} class distribution  (total={total:,})")
    print(f"{'─'*45}")
    print(f"  {'Class':<8} {'Symbol':<8} {'Count':>8} {'%':>8}")
    print(f"{'─'*45}")
    for idx, name in enumerate(CLASS_NAMES):
        cnt = counts.get(idx, 0)
        print(f"  {idx:<8} {name:<8} {cnt:>8,} {100*cnt/total:>7.2f}%")
    print(f"{'─'*45}")


def plot_class_distribution(y_train: np.ndarray, y_test: np.ndarray):
    """Save a bar chart of class distributions."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    train_counts = [Counter(y_train.tolist()).get(i, 0) for i in range(NUM_CLASSES)]
    test_counts  = [Counter(y_test.tolist()).get(i, 0)  for i in range(NUM_CLASSES)]

    x = np.arange(NUM_CLASSES)
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width/2, train_counts, width, label='Train', color='steelblue')
    bars2 = ax.bar(x + width/2, test_counts,  width, label='Test',  color='coral')
    ax.set_xlabel('AAMI Heartbeat Class')
    ax.set_ylabel('Number of Beats')
    ax.set_title('CardioNet — Class Distribution (Before Augmentation)')
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.legend()
    ax.bar_label(bars1, fmt='%d', padding=3, fontsize=8)
    ax.bar_label(bars2, fmt='%d', padding=3, fontsize=8)
    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, 'class_distribution.png')
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved class distribution plot → {out_path}")


def plot_sample_beats(X: np.ndarray, y: np.ndarray):
    """Save one sample beat per class."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, NUM_CLASSES, figsize=(18, 3))
    for idx, (ax, name) in enumerate(zip(axes, CLASS_NAMES)):
        mask = np.where(y == idx)[0]
        if len(mask) == 0:
            ax.set_title(f"{name}\n(no samples)")
            continue
        beat = X[mask[0]]
        ax.plot(beat, color='navy', linewidth=0.8)
        ax.set_title(f"Class {name}", fontsize=10)
        ax.set_xlabel('Sample')
        ax.set_ylabel('Amplitude')
        ax.grid(True, alpha=0.3)
    plt.suptitle('CardioNet — Sample Beat per AAMI Class', fontsize=12)
    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, 'sample_beats.png')
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved sample beats plot → {out_path}")


def run_preprocessing():
    """Full preprocessing pipeline — call this to generate data files."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 55)
    print("  CardioNet — Module 1: Preprocessing")
    print("=" * 55)
    print(f"  Dataset directory : {DATA_DIR}")
    print(f"  Segment length    : {SEGMENT_LENGTH} samples")
    print(f"  Sampling rate     : {SAMPLING_RATE} Hz")
    print(f"  Bandpass filter   : {LOWCUT}–{HIGHCUT} Hz")
    print(f"  AAMI classes      : {CLASS_NAMES}")

    # ── Process train / test splits ──────────────────────────
    X_train, y_train = process_record_list(TRAIN_RECORDS, DATA_DIR, 'TRAIN')
    X_test,  y_test  = process_record_list(TEST_RECORDS,  DATA_DIR, 'TEST')

    # ── Normalize ─────────────────────────────────────────────
    print("\nNormalizing segments (z-score per beat)...")
    X_train = normalize_segments(X_train)
    X_test  = normalize_segments(X_test)

    # ── Print distributions ───────────────────────────────────
    print_class_distribution(y_train, 'TRAIN')
    print_class_distribution(y_test,  'TEST')

    # ── Save to disk ──────────────────────────────────────────
    train_path = os.path.join(OUTPUT_DIR, 'train_data.npz')
    test_path  = os.path.join(OUTPUT_DIR, 'test_data.npz')
    np.savez_compressed(train_path, X=X_train, y=y_train)
    np.savez_compressed(test_path,  X=X_test,  y=y_test)
    print(f"\n  Saved → {train_path}  shape: X={X_train.shape}, y={y_train.shape}")
    print(f"  Saved → {test_path}   shape: X={X_test.shape},  y={y_test.shape}")

    # ── Plots ─────────────────────────────────────────────────
    print("\nGenerating diagnostic plots...")
    plot_class_distribution(y_train, y_test)
    plot_sample_beats(X_train, y_train)

    print("\n  Preprocessing complete.")
    return X_train, y_train, X_test, y_test


if __name__ == '__main__':
    run_preprocessing()
