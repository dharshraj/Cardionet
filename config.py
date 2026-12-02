"""
CardioNet Configuration
Central configuration file for all modules
"""

import os

# Suppress TensorFlow verbose startup logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# ========================
# PATH CONFIGURATION
# ========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '..', 'mit-bih-arrhythmia-database-1.0.0')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
PLOTS_DIR = os.path.join(OUTPUT_DIR, 'plots')
REPORTS_DIR = os.path.join(OUTPUT_DIR, 'reports')
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')

# ========================
# ECG PREPROCESSING
# ========================
SAMPLING_RATE = 360  # Hz (MIT-BIH standard)
WINDOW_SIZE = 180  # samples before and after R-peak
SEGMENT_LENGTH = WINDOW_SIZE * 2  # 360 samples total

# Bandpass filter parameters
LOWCUT = 0.5  # Hz
HIGHCUT = 40.0  # Hz
FILTER_ORDER = 2

# ========================
# AAMI HEARTBEAT CLASSES
# ========================
# Mapping from MIT-BIH annotation symbols to AAMI classes
AAMI_CLASSES = {
    'N': ['N', 'L', 'R', 'e', 'j'],  # Normal
    'S': ['A', 'a', 'J', 'S'],       # Supraventricular ectopic beat
    'V': ['V', 'E'],                 # Ventricular ectopic beat
    'F': ['F'],                       # Fusion beat
    'Q': ['/', 'f', 'Q']             # Unknown/Paced beat
}

CLASS_NAMES = ['N', 'S', 'V', 'F', 'Q']
NUM_CLASSES = len(CLASS_NAMES)

# ========================
# DATASET SPLIT
# ========================
# Patient-independent split
TRAIN_RECORDS = [
    '101', '106', '108', '109', '112', '114', '115', '116', '118', '119',
    '122', '124', '201', '203', '205', '207', '208', '209', '215', '220', '223'
]

TEST_RECORDS = [
    '100', '103', '105', '111', '113', '117', '121', '123', '200', '202',
    '210', '212', '213', '214', '219', '221', '222', '228', '231', '232',
    '233', '234'
]

# ========================
# BASELINE 1D-CNN MODEL
# ========================
CNN_CONFIG = {
    'input_shape': (SEGMENT_LENGTH, 1),
    'filters': [32, 64, 128],
    'kernel_sizes': [5, 5, 3],
    'pool_size': 2,
    'dense_units': 128,
    'dropout_rate': 0.5,
    'learning_rate': 0.001,
    'batch_size': 128,
    'epochs': 50,
    'patience': 10  # Early stopping
}

# ========================
# CWGAN-GP CONFIGURATION
# ========================
GAN_CONFIG = {
    'latent_dim': 100,
    'batch_size': 128,       # Larger batch = fewer steps per epoch = faster
    'epochs': 100,           # 100 is enough for ECG waveform quality on CPU
    'critic_iterations': 3,  # Reduced from 5 → 3x speedup
    'gradient_penalty_weight': 10.0,
    'learning_rate': 0.0002,
    'beta_1': 0.5,
    'beta_2': 0.9
}

# Minority classes to augment
MINORITY_CLASSES = ['S', 'V', 'F', 'Q']

# Target samples per class after augmentation
# Reduced to avoid generating too many samples (quality > quantity)
TARGET_SAMPLES_PER_CLASS = 5000

# ========================
# EVALUATION METRICS
# ========================
METRICS = ['accuracy', 'precision', 'recall', 'f1', 'macro_f1']

# ========================
# WEB APPLICATION
# ========================
UPLOAD_ALLOWED_EXTENSIONS = {'dat', 'hea', 'atr'}
MAX_UPLOAD_SIZE = 16 * 1024 * 1024  # 16 MB
FLASK_PORT = 5000
FLASK_DEBUG = False
