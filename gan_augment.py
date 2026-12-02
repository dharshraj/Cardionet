"""
CardioNet - Module 3: CWGAN-GP Generative Augmentation
Conditional Wasserstein GAN with Gradient Penalty.
Generates synthetic minority-class ECG beats to balance the dataset.
"""

import os
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

from config import (
    OUTPUT_DIR, MODEL_DIR, PLOTS_DIR,
    SEGMENT_LENGTH, NUM_CLASSES, CLASS_NAMES,
    MINORITY_CLASSES, TARGET_SAMPLES_PER_CLASS,
    GAN_CONFIG
)

# ─────────────────────────────────────────────
# Generator
# ─────────────────────────────────────────────

def build_generator(latent_dim: int, num_classes: int, seg_len: int) -> models.Model:
    """
    Conditional generator: noise vector + class label → ECG segment (seg_len, 1).
    Upsampling path: latent → Dense → Reshape(45,128) → x2 → x2 → x2 = 360
    """
    noise_in = layers.Input(shape=(latent_dim,), name='noise')
    label_in = layers.Input(shape=(1,), dtype='int32', name='label')

    # One-hot encode the label and concatenate with noise
    label_onehot = layers.CategoryEncoding(
        num_tokens=num_classes, output_mode='one_hot', name='label_onehot'
    )(label_in)
    label_onehot = layers.Flatten(name='label_flat')(label_onehot)
    x = layers.Concatenate(name='merge')([noise_in, label_onehot])

    # Dense projection → (45, 128)  — 45 * 8 = 360 after 3 upsamples
    x = layers.Dense(45 * 128, use_bias=False, name='project')(x)
    x = layers.BatchNormalization(name='bn_proj')(x)
    x = layers.LeakyReLU(0.2, name='lrelu_proj')(x)
    x = layers.Reshape((45, 128), name='reshape')(x)

    # Upsample 45 → 90
    x = layers.Conv1DTranspose(64, kernel_size=4, strides=2, padding='same',
                                use_bias=False, name='up1')(x)
    x = layers.BatchNormalization(name='bn1')(x)
    x = layers.LeakyReLU(0.2, name='lrelu1')(x)

    # Upsample 90 → 180
    x = layers.Conv1DTranspose(32, kernel_size=4, strides=2, padding='same',
                                use_bias=False, name='up2')(x)
    x = layers.BatchNormalization(name='bn2')(x)
    x = layers.LeakyReLU(0.2, name='lrelu2')(x)

    # Upsample 180 → 360
    x = layers.Conv1DTranspose(16, kernel_size=4, strides=2, padding='same',
                                use_bias=False, name='up3')(x)
    x = layers.BatchNormalization(name='bn3')(x)
    x = layers.LeakyReLU(0.2, name='lrelu3')(x)

    # Output: (360, 1) with tanh
    x = layers.Conv1D(1, kernel_size=7, padding='same',
                      activation='tanh', name='output')(x)

    return models.Model([noise_in, label_in], x, name='Generator')


# ─────────────────────────────────────────────
# Critic (Discriminator for Wasserstein GAN)
# ─────────────────────────────────────────────

def build_critic(seg_len: int, num_classes: int) -> models.Model:
    """
    Conditional critic: ECG segment + class label → real/fake score (no sigmoid).
    """
    signal_in = layers.Input(shape=(seg_len, 1), name='signal')
    label_in  = layers.Input(shape=(1,), dtype='int32', name='label')

    # One-hot encode label, project to (seg_len, 1) and concatenate
    label_onehot = layers.CategoryEncoding(
        num_tokens=num_classes, output_mode='one_hot', name='label_onehot'
    )(label_in)
    label_proj = layers.Dense(seg_len, name='label_proj')(label_onehot)
    label_proj = layers.Reshape((seg_len, 1), name='label_reshape')(label_proj)
    x = layers.Concatenate(axis=-1, name='concat')([signal_in, label_proj])

    x = layers.Conv1D(32,  kernel_size=5, strides=2, padding='same', name='conv1')(x)
    x = layers.LeakyReLU(0.2, name='lrelu1')(x)

    x = layers.Conv1D(64,  kernel_size=5, strides=2, padding='same', name='conv2')(x)
    x = layers.LeakyReLU(0.2, name='lrelu2')(x)

    x = layers.Conv1D(128, kernel_size=5, strides=2, padding='same', name='conv3')(x)
    x = layers.LeakyReLU(0.2, name='lrelu3')(x)

    x = layers.Conv1D(256, kernel_size=3, strides=2, padding='same', name='conv4')(x)
    x = layers.LeakyReLU(0.2, name='lrelu4')(x)

    x = layers.Flatten(name='flatten')(x)
    x = layers.Dense(1, name='score')(x)

    return models.Model([signal_in, label_in], x, name='Critic')


# ─────────────────────────────────────────────
# CWGAN-GP Training Logic
# ─────────────────────────────────────────────

class CWGAN_GP:
    def __init__(self, seg_len, num_classes, config):
        self.seg_len     = seg_len
        self.num_classes = num_classes
        self.latent_dim  = config['latent_dim']
        self.batch_size  = config['batch_size']
        self.gp_weight   = config['gradient_penalty_weight']
        self.n_critic    = config['critic_iterations']

        self.generator = build_generator(self.latent_dim, num_classes, seg_len)
        self.critic    = build_critic(seg_len, num_classes)

        self.g_optimizer = optimizers.Adam(
            learning_rate=config['learning_rate'],
            beta_1=config['beta_1'], beta_2=config['beta_2']
        )
        self.c_optimizer = optimizers.Adam(
            learning_rate=config['learning_rate'],
            beta_1=config['beta_1'], beta_2=config['beta_2']
        )

        self.g_losses = []
        self.c_losses = []

    def gradient_penalty(self, real_beats, fake_beats, labels):
        """Compute WGAN-GP gradient penalty."""
        batch = tf.shape(real_beats)[0]
        alpha = tf.random.uniform([batch, 1, 1], 0.0, 1.0)
        interpolated = real_beats + alpha * (fake_beats - real_beats)
        with tf.GradientTape() as gp_tape:
            gp_tape.watch(interpolated)
            pred = self.critic([interpolated, labels], training=True)
        grads = gp_tape.gradient(pred, interpolated)
        norm  = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1, 2]) + 1e-8)
        return tf.reduce_mean((norm - 1.0) ** 2)

    @tf.function
    def train_critic_step(self, real_beats, labels):
        noise = tf.random.normal([tf.shape(real_beats)[0], self.latent_dim])
        with tf.GradientTape() as tape:
            fake_beats  = self.generator([noise, labels], training=True)
            real_scores = self.critic([real_beats, labels],  training=True)
            fake_scores = self.critic([fake_beats, labels],  training=True)
            gp          = self.gradient_penalty(real_beats, fake_beats, labels)
            c_loss      = tf.reduce_mean(fake_scores) - tf.reduce_mean(real_scores) \
                          + self.gp_weight * gp
        grads = tape.gradient(c_loss, self.critic.trainable_variables)
        self.c_optimizer.apply_gradients(
            zip(grads, self.critic.trainable_variables)
        )
        return c_loss

    @tf.function
    def train_generator_step(self, batch_size, labels):
        noise = tf.random.normal([batch_size, self.latent_dim])
        with tf.GradientTape() as tape:
            fake_beats  = self.generator([noise, labels], training=True)
            fake_scores = self.critic([fake_beats, labels], training=True)
            g_loss      = -tf.reduce_mean(fake_scores)
        grads = tape.gradient(g_loss, self.generator.trainable_variables)
        self.g_optimizer.apply_gradients(
            zip(grads, self.generator.trainable_variables)
        )
        return g_loss

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int, class_idx: int):
        """Train GAN on beats of a single class."""
        mask = (y == class_idx)
        X_cls = X[mask].astype(np.float32)
        if len(X_cls) == 0:
            print(f"  [WARN] No samples for class {CLASS_NAMES[class_idx]}, skipping.")
            return

        print(f"\n  Training GAN for class {CLASS_NAMES[class_idx]} "
              f"({len(X_cls)} real samples, {epochs} epochs)...")

        X_cls = X_cls[..., np.newaxis]  # (N, 360, 1)

        # For very small classes (< batch_size) repeat data to fill a batch
        actual_batch = min(self.batch_size, len(X_cls))
        repeats = max(1, self.batch_size // len(X_cls) + 1)
        if len(X_cls) < self.batch_size:
            X_cls = np.tile(X_cls, (repeats, 1, 1))[:self.batch_size * 2]

        dataset = tf.data.Dataset.from_tensor_slices(X_cls)\
                    .shuffle(len(X_cls), reshuffle_each_iteration=True)\
                    .batch(actual_batch, drop_remainder=False)\
                    .prefetch(tf.data.AUTOTUNE)

        for epoch in range(epochs):
            c_loss_epoch, g_loss_epoch, steps = 0.0, 0.0, 0

            for real_batch in dataset:
                n      = tf.shape(real_batch)[0]
                labels = tf.fill([n, 1], class_idx)

                for _ in range(self.n_critic):
                    c_loss = self.train_critic_step(real_batch, labels)
                c_loss_epoch += float(c_loss)

                g_loss = self.train_generator_step(n, labels)
                g_loss_epoch += float(g_loss)
                steps += 1

            if steps > 0:
                self.c_losses.append(c_loss_epoch / steps)
                self.g_losses.append(g_loss_epoch / steps)

            if (epoch + 1) % 25 == 0 and self.c_losses:
                print(f"    Epoch {epoch+1:>4}/{epochs} | "
                      f"C-loss: {self.c_losses[-1]:.4f} | "
                      f"G-loss: {self.g_losses[-1]:.4f}")

    def generate(self, num_samples: int, class_idx: int) -> np.ndarray:
        """Generate synthetic ECG beats for a given class."""
        noise  = np.random.randn(num_samples, self.latent_dim).astype(np.float32)
        labels = np.full((num_samples, 1), class_idx, dtype=np.int32)
        generated = self.generator.predict(
            [noise, labels], batch_size=256, verbose=0
        )
        return generated.squeeze(-1)  # (num_samples, seg_len)

    def save(self, class_name: str):
        """Save generator weights."""
        os.makedirs(MODEL_DIR, exist_ok=True)
        path = os.path.join(MODEL_DIR, f'generator_{class_name}.keras')
        self.generator.save(path)
        print(f"  Generator saved → {path}")

    def plot_losses(self, class_name: str):
        """Plot GAN training loss curves."""
        os.makedirs(PLOTS_DIR, exist_ok=True)
        plt.figure(figsize=(8, 4))
        plt.plot(self.c_losses, label='Critic Loss')
        plt.plot(self.g_losses, label='Generator Loss')
        plt.title(f'GAN Training Loss — Class {class_name}')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        path = os.path.join(PLOTS_DIR, f'gan_loss_{class_name}.png')
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  GAN loss plot saved → {path}")


# ─────────────────────────────────────────────
# Augmented dataset builder
# ─────────────────────────────────────────────

def plot_synthetic_beats(X_real, X_fake, class_name: str):
    """Plot real vs synthetic beat samples side by side."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    n = min(5, len(X_real), len(X_fake))
    fig, axes = plt.subplots(2, n, figsize=(3*n, 5))
    for i in range(n):
        axes[0, i].plot(X_real[i], color='navy', linewidth=0.8)
        axes[0, i].set_title(f'Real {class_name}', fontsize=9)
        axes[0, i].axis('off')
        axes[1, i].plot(X_fake[i], color='crimson', linewidth=0.8)
        axes[1, i].set_title(f'Synthetic {class_name}', fontsize=9)
        axes[1, i].axis('off')
    plt.suptitle(f'Real vs Synthetic — Class {class_name}')
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f'real_vs_synthetic_{class_name}.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Real vs synthetic plot → {path}")


def signal_augment(X_cls: np.ndarray, needed: int) -> np.ndarray:
    """
    Fast CPU augmentation via signal-level transforms.
    Used for classes with enough real samples (>= 1000) where
    GAN training would take too long.
    Applies: Gaussian noise, amplitude scaling, and baseline shift.
    """
    rng = np.random.default_rng(42)
    out = []
    n = len(X_cls)
    for i in range(needed):
        base = X_cls[i % n].copy()
        # Random Gaussian noise
        noise_level = rng.uniform(0.01, 0.05)
        base += rng.normal(0, noise_level, size=base.shape).astype(np.float32)
        # Random amplitude scale
        scale = rng.uniform(0.85, 1.15)
        base *= scale
        # Random baseline shift
        shift = rng.uniform(-0.1, 0.1)
        base += shift
        out.append(base)
    return np.array(out, dtype=np.float32)


def run_gan_augmentation():
    """
    Full augmentation pipeline.
    Strategy:
      - Classes with < 1000 real samples  → CWGAN-GP  (deep generative)
      - Classes with >= 1000 real samples → signal augmentation (fast, CPU-friendly)
      - Already-trained generators are reloaded (resume support)
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 55)
    print("  CardioNet — Module 3: Augmentation")
    print("=" * 55)

    train_path = os.path.join(OUTPUT_DIR, 'train_data.npz')
    if not os.path.exists(train_path):
        raise FileNotFoundError("Run preprocess.py first.")

    data    = np.load(train_path)
    X_train = data['X']
    y_train = data['y']
    print(f"  Loaded training data: {X_train.shape}")

    from collections import Counter
    counts = Counter(y_train.tolist())
    print(f"  Class counts before augmentation: {counts}")

    # Threshold: use GAN only when real samples < GAN_THRESHOLD
    GAN_THRESHOLD = 1000

    X_aug_list = [X_train]
    y_aug_list = [y_train]
    gan_summary = {}

    for class_idx, class_name in enumerate(CLASS_NAMES):
        if class_name not in MINORITY_CLASSES:
            print(f"\n  Skipping class {class_name} (majority class)")
            continue

        current_count = counts.get(class_idx, 0)
        needed = TARGET_SAMPLES_PER_CLASS - current_count
        if needed <= 0:
            print(f"\n  Class {class_name}: {current_count} samples — already sufficient, skipping.")
            continue

        real_cls = X_train[y_train == class_idx]

        # ── Decide strategy ───────────────────────────────────
        gen_path = os.path.join(MODEL_DIR, f'generator_{class_name}.keras')

        if os.path.exists(gen_path):
            # Resume: generator already trained, just generate
            print(f"\n  Class {class_name}: loading saved generator → generating {needed} samples...")
            import tensorflow as tf
            gen_model = tf.keras.models.load_model(gen_path)
            noise  = np.random.randn(needed, GAN_CONFIG['latent_dim']).astype(np.float32)
            labels = np.full((needed, 1), class_idx, dtype=np.int32)
            synthetic = gen_model.predict([noise, labels], batch_size=256, verbose=0)
            synthetic = synthetic.squeeze(-1)
            method = 'GAN (resumed)'

        elif current_count < GAN_THRESHOLD:
            # Too few samples for fast augmentation → train GAN
            # But if extremely few (< 20), just use signal augmentation
            if current_count < 20:
                print(f"\n  Class {class_name}: only {current_count} samples — using signal augmentation (too few for GAN)...")
                synthetic = signal_augment(real_cls, needed)
                plot_synthetic_beats(real_cls, synthetic, class_name)
                method = 'Signal augmentation (tiny class)'
            else:
                print(f"\n  Class {class_name}: {current_count} samples < {GAN_THRESHOLD} threshold → CWGAN-GP training...")
                epochs = min(GAN_CONFIG['epochs'], max(50, current_count // 5))
                gan = CWGAN_GP(SEGMENT_LENGTH, NUM_CLASSES, GAN_CONFIG)
                gan.train(X_train, y_train, epochs, class_idx)
                synthetic = gan.generate(needed, class_idx)
                plot_synthetic_beats(real_cls, synthetic, class_name)
                gan.plot_losses(class_name)
                gan.save(class_name)
                method = 'CWGAN-GP'

        else:
            # Enough real samples → fast signal augmentation
            print(f"\n  Class {class_name}: {current_count} samples >= {GAN_THRESHOLD} → signal augmentation (fast)...")
            synthetic = signal_augment(real_cls, needed)
            plot_synthetic_beats(real_cls, synthetic, class_name)
            method = 'Signal augmentation'

        print(f"  Generated {len(synthetic)} synthetic beats via {method}.")

        X_aug_list.append(synthetic)
        y_aug_list.append(np.full(needed, class_idx, dtype=np.int32))

        gan_summary[class_name] = {
            'method':         method,
            'original_count': int(current_count),
            'generated':      int(needed),
            'total':          int(current_count + needed)
        }

    # ── Combine and shuffle ───────────────────────────────────
    X_augmented = np.concatenate(X_aug_list, axis=0)
    y_augmented = np.concatenate(y_aug_list, axis=0)

    shuffle_idx = np.random.permutation(len(X_augmented))
    X_augmented = X_augmented[shuffle_idx]
    y_augmented = y_augmented[shuffle_idx]

    # ── Save ──────────────────────────────────────────────────
    aug_path = os.path.join(OUTPUT_DIR, 'augmented_train_data.npz')
    np.savez_compressed(aug_path, X=X_augmented, y=y_augmented)

    summary_path = os.path.join(OUTPUT_DIR, 'gan_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(gan_summary, f, indent=2)

    final_counts = Counter(y_augmented.tolist())
    print(f"\n  Class counts after augmentation:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"    {name}: {final_counts.get(i, 0):,}")

    print(f"\n  Augmented dataset saved → {aug_path}")
    print(f"  GAN summary saved      → {summary_path}")
    print("\n  Augmentation complete.")

    return X_augmented, y_augmented


if __name__ == '__main__':
    run_gan_augmentation()
