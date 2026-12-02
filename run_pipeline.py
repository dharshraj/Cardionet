"""
CardioNet - Main Pipeline Runner
Run this script to execute all modules end-to-end:
  1. Preprocessing
  2. Baseline 1D-CNN training
  3. CWGAN-GP augmentation
  4. Augmented model training + comparison
  5. Launch web application

Usage:
  python run_pipeline.py                  # Run full pipeline + launch app
  python run_pipeline.py --skip-train     # Skip training, launch app only
  python run_pipeline.py --only-preprocess
  python run_pipeline.py --only-baseline
  python run_pipeline.py --only-gan
  python run_pipeline.py --only-augmented
  python run_pipeline.py --only-app
"""

import argparse
import os
import sys
import time

BANNER = r"""
  ____              _ _       _   _      _
 / ___|__ _ _ __ __| (_) ___ | \ | | ___| |_
| |   / _` | '__/ _` | |/ _ \|  \| |/ _ \ __|
| |__| (_| | | | (_| | | (_) | |\  |  __/ |_
 \____\__,_|_|  \__,_|_|\___/|_| \_|\___|\__|

  ECG Arrhythmia Classification with Generative Augmentation
  CSA4705 Deep Learning — G. Dharshini
"""


def print_step(n: int, title: str):
    print(f"\n{'═'*60}")
    print(f"  STEP {n}: {title}")
    print(f"{'═'*60}")


def run_preprocessing():
    print_step(1, "Preprocessing")
    from preprocess import run_preprocessing
    run_preprocessing()


def run_baseline():
    print_step(2, "Baseline 1D-CNN Training")
    from train_baseline import train_baseline
    train_baseline()


def run_gan():
    print_step(3, "CWGAN-GP Generative Augmentation")
    from gan_augment import run_gan_augmentation
    run_gan_augmentation()


def run_augmented():
    print_step(4, "Augmented Model Training & Evaluation")
    from train_augmented import train_augmented
    train_augmented()


def run_app():
    print_step(5, "Launching Web Application")
    print(f"\n  Open your browser at: http://127.0.0.1:5000")
    print(f"  Press Ctrl+C to stop the server.\n")

    # Auto-open browser after a short delay
    import threading, webbrowser
    def open_browser():
        import time
        time.sleep(2)
        webbrowser.open('http://127.0.0.1:5000')
    threading.Thread(target=open_browser, daemon=True).start()

    from app import app
    from config import FLASK_PORT
    app.run(host='0.0.0.0', port=FLASK_PORT, debug=False)


def check_preprocessed():
    from config import OUTPUT_DIR
    return os.path.exists(os.path.join(OUTPUT_DIR, 'train_data.npz'))


def check_baseline_trained():
    from config import MODEL_DIR
    return os.path.exists(os.path.join(MODEL_DIR, 'baseline_model.keras'))


def check_gan_done():
    from config import OUTPUT_DIR
    return os.path.exists(os.path.join(OUTPUT_DIR, 'augmented_train_data.npz'))


def check_augmented_trained():
    from config import MODEL_DIR
    return os.path.exists(os.path.join(MODEL_DIR, 'augmented_model.keras'))


def main():
    print(BANNER)

    parser = argparse.ArgumentParser(description='CardioNet Pipeline Runner')
    parser.add_argument('--skip-train',         action='store_true',
                        help='Skip all training steps, launch app directly')
    parser.add_argument('--only-preprocess',    action='store_true')
    parser.add_argument('--only-baseline',      action='store_true')
    parser.add_argument('--only-gan',           action='store_true')
    parser.add_argument('--only-augmented',     action='store_true')
    parser.add_argument('--only-app',           action='store_true')
    parser.add_argument('--no-app',             action='store_true',
                        help='Run full pipeline but do not launch web app')
    args = parser.parse_args()

    start_time = time.time()

    # ── Single-step shortcuts ────────────────────────────────
    if args.only_preprocess:
        run_preprocessing(); return
    if args.only_baseline:
        run_baseline(); return
    if args.only_gan:
        run_gan(); return
    if args.only_augmented:
        run_augmented(); return
    if args.only_app:
        run_app(); return

    # ── Skip training — launch app only ─────────────────────
    if args.skip_train:
        print("\n  Skipping training (--skip-train flag set).")
        if not check_baseline_trained():
            print("  [WARN] No trained model found. App will run in demo mode.")
        run_app()
        return

    # ── Full pipeline ────────────────────────────────────────
    print("\n  Running full CardioNet pipeline...")

    # Step 1: Preprocessing
    if not check_preprocessed():
        run_preprocessing()
    else:
        print("\n  [Skip] Preprocessed data already exists.")

    # Step 2: Baseline training
    if not check_baseline_trained():
        run_baseline()
    else:
        print("\n  [Skip] Baseline model already trained.")

    # Step 3: GAN augmentation
    if not check_gan_done():
        run_gan()
    else:
        print("\n  [Skip] Augmented data already exists.")

    # Step 4: Augmented model training
    if not check_augmented_trained():
        run_augmented()
    else:
        print("\n  [Skip] Augmented model already trained.")

    elapsed = time.time() - start_time
    print(f"\n{'═'*60}")
    print(f"  Pipeline complete in {elapsed/60:.1f} minutes.")
    print(f"{'═'*60}")

    # Step 5: Web app
    if not args.no_app:
        run_app()


if __name__ == '__main__':
    main()
