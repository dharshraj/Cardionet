# CardioNet: ECG Arrhythmia Classification Using Deep Learning and GAN Augmentation

**Capstone Project | CSA4705 - Deep Learning**  
**SIMATS Engineering, Saveetha Institute of Medical and Technical Sciences, Chennai**

**Author:** G. Dharshini (192324053)  
**Guide:** Dr. Malathi K  
**Program:** B.Tech Artificial Intelligence and Data Science  

---

## Overview

CardioNet is an end-to-end deep learning system for automated ECG arrhythmia classification. It addresses the severe class imbalance in clinical ECG datasets using **Conditional Wasserstein GAN with Gradient Penalty (CWGAN-GP)** to generate synthetic minority-class beats, then trains a **1D Convolutional Neural Network (1D-CNN)** for five-class AAMI heartbeat classification.

The system is deployed as a **Flask web application** that accepts MIT-BIH ECG record uploads and returns beat-by-beat classification results with an auto-generated PDF clinical report.

---

## Results

| Model | Accuracy | Macro F1 | Macro Precision | Macro Recall |
|---|---|---|---|---|
| Baseline (original data) | 79.92% | 0.356 | 0.355 | 0.373 |
| **Augmented (CWGAN-GP)** | **90.71%** | **0.387** | **0.390** | **0.386** |

### Per-Class Performance (Augmented Model)

| Class | Description | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|---|
| N | Normal | 0.9504 | 0.9550 | 0.9527 | 44,235 |
| S | Supraventricular ectopic | 0.1107 | 0.0882 | 0.0982 | 1,837 |
| V | Ventricular ectopic | 0.8461 | 0.8193 | 0.8324 | 3,220 |
| F | Fusion beat | 0.0425 | 0.0696 | 0.0527 | 388 |
| Q | Unknown/Paced | 0.0000 | 0.0000 | 0.0000 | 7 |

---

## Project Structure

```
CardioNet/
├── app.py                  # Flask web application
├── config.py               # Central configuration (paths, hyperparameters)
├── preprocess.py           # Module 1: ECG signal preprocessing & beat extraction
├── gan_augment.py          # Module 3: CWGAN-GP generative augmentation
├── train_baseline.py       # Module 2: Baseline 1D-CNN training
├── train_augmented.py      # Module 4: Augmented model training & comparison
├── run_pipeline.py         # Run full pipeline end-to-end
├── requirements.txt        # Python dependencies
├── static/
│   ├── css/style.css       # Web app stylesheet
│   └── js/app.js           # Web app JavaScript
├── templates/
│   └── index.html          # Web app frontend
├── outputs/
│   ├── baseline_metrics.json
│   ├── augmented_metrics.json
│   ├── gan_summary.json
│   └── plots/              # Training history, confusion matrices, comparisons
└── models/                 # Trained model files (not tracked by git)
```

---

## Dataset

**MIT-BIH Arrhythmia Database** ([PhysioNet](https://physionet.org/content/mitdb/1.0.0/))

- 48 two-lead ECG recordings at 360 Hz
- Patient-independent split: 21 train records / 22 test records
- Beat segmentation: 360-sample windows centred on R-peaks
- Bandpass filter: 0.5–40 Hz (Butterworth, order 2)
- Z-score normalisation per beat

**AAMI Classes:**

| Class | Description | MIT-BIH Symbols |
|---|---|---|
| N | Normal beat | N, L, R, e, j |
| S | Supraventricular ectopic | A, a, J, S |
| V | Ventricular ectopic | V, E |
| F | Fusion beat | F |
| Q | Unknown/Paced | /, f, Q |

---

## Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/dharshraj/Cardionet.git
cd Cardionet
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the MIT-BIH dataset
Download from [PhysioNet](https://physionet.org/content/mitdb/1.0.0/) and place all record files in:
```
../mit-bih-arrhythmia-database-1.0.0/
```
(one level above the CardioNet folder)

---

## Running the Pipeline

### Full pipeline (all modules in sequence)
```bash
python run_pipeline.py
```

### Or run each module individually:

```bash
# Step 1: Preprocess ECG signals and extract beats
python preprocess.py

# Step 2: Train baseline 1D-CNN (original imbalanced data)
python train_baseline.py

# Step 3: Run CWGAN-GP augmentation
python gan_augment.py

# Step 4: Train augmented 1D-CNN and compare with baseline
python train_augmented.py

# Step 5: Launch web application
python app.py
```

Then open your browser at `http://127.0.0.1:5000`

---

## Web Application

Upload three MIT-BIH ECG record files (`.dat`, `.hea`, `.atr`) through the web interface. The system will:

1. Preprocess and filter the ECG signal
2. Segment individual beats
3. Classify each beat into one of five AAMI classes
4. Display an annotated ECG plot and beat distribution chart
5. List all abnormal beats with timestamps and confidence scores
6. Generate a downloadable PDF clinical report

> **Note:** This system is a research/decision-support tool only. All findings must be reviewed by a qualified cardiologist before clinical action.

---

## Architecture

### 1D-CNN Classifier
```
Input (360, 1)
  → Conv1D(32, k=5) + BatchNorm + ReLU + MaxPool(2)
  → Conv1D(64, k=5) + BatchNorm + ReLU + MaxPool(2)
  → Conv1D(128, k=3) + BatchNorm + ReLU + MaxPool(2)
  → Flatten
  → Dense(128, ReLU) + Dropout(0.5)
  → Dense(5, Softmax)  → AAMI class
```

### CWGAN-GP Generator
```
Noise(100) + ClassLabel(one-hot)
  → Dense(45×128) + BatchNorm + LeakyReLU
  → Conv1DTranspose(64, s=2): 45→90
  → Conv1DTranspose(32, s=2): 90→180
  → Conv1DTranspose(16, s=2): 180→360
  → Conv1D(1, tanh) → Synthetic ECG (360, 1)
```

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.10 | Programming language |
| TensorFlow 2.15 | 1D-CNN and CWGAN-GP training |
| wfdb 4.1.2 | MIT-BIH ECG record loading |
| SciPy | Butterworth bandpass filter |
| Scikit-learn | Classification metrics |
| Matplotlib / Seaborn | Plots and confusion matrices |
| Flask 3.0 | Web application framework |
| fpdf2 | PDF report generation |

---

## License

This project is developed for academic purposes as part of the B.Tech Capstone Project at SIMATS Engineering, Chennai.

---

## Acknowledgements

- MIT-BIH Arrhythmia Database — PhysioNet / Physiobank
- Gulrajani et al. (2017) — Improved Training of Wasserstein GANs
- Kiranyaz et al. (2021) — 1D-CNN for ECG Classification
