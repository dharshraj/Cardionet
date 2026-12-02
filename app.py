"""
CardioNet - Module 5: Flask Web Application
Provides endpoints for ECG upload, beat classification,
visualisation and PDF report generation.
"""

import os
import json
import tempfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import base64
from io import BytesIO
from datetime import datetime

from flask import (
    Flask, request, jsonify, render_template,
    send_file, abort
)
import wfdb
from scipy.signal import butter, filtfilt
import tensorflow as tf
from fpdf import FPDF

from config import (
    MODEL_DIR, UPLOAD_DIR, PLOTS_DIR,
    SAMPLING_RATE, WINDOW_SIZE, SEGMENT_LENGTH,
    LOWCUT, HIGHCUT, FILTER_ORDER,
    AAMI_CLASSES, CLASS_NAMES, NUM_CLASSES,
    FLASK_PORT, FLASK_DEBUG, MAX_UPLOAD_SIZE
)

# ─────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_SIZE

os.makedirs(UPLOAD_DIR, exist_ok=True)

# Build reverse symbol lookup
SYMBOL_TO_IDX = {}
for idx, cls in enumerate(CLASS_NAMES):
    for sym in AAMI_CLASSES[cls]:
        SYMBOL_TO_IDX[sym] = idx

# Class descriptions for the report
CLASS_DESCRIPTIONS = {
    'N': 'Normal beat - regular sinus rhythm',
    'S': 'Supraventricular ectopic beat - originating above the ventricles',
    'V': 'Ventricular ectopic beat - originating in the ventricles',
    'F': 'Fusion beat - combination of normal and ventricular beat',
    'Q': 'Unknown/Paced beat'
}

CLASS_COLORS = {
    'N': '#2196F3',  # blue
    'S': '#FF9800',  # orange
    'V': '#F44336',  # red
    'F': '#9C27B0',  # purple
    'Q': '#795548'   # brown
}

ABNORMAL_CLASSES = {'S', 'V', 'F', 'Q'}

# ─────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────

_model = None

def get_model():
    """Lazy-load the best available trained model."""
    global _model
    if _model is not None:
        return _model

    # Prefer augmented model, fall back to baseline
    for name in ['augmented_model.keras', 'baseline_model.keras']:
        path = os.path.join(MODEL_DIR, name)
        if os.path.exists(path):
            print(f"[CardioNet] Loading model: {path}")
            _model = tf.keras.models.load_model(path)
            return _model

    return None  # Models not trained yet - demo mode


# ─────────────────────────────────────────────
# Signal processing helpers
# ─────────────────────────────────────────────

def bandpass_filter(signal, lowcut=LOWCUT, highcut=HIGHCUT,
                    fs=SAMPLING_RATE, order=FILTER_ORDER):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
    return filtfilt(b, a, signal)


def normalize_segment(seg):
    mean = seg.mean()
    std  = seg.std() + 1e-8
    return (seg - mean) / std


def segment_beats(signal, annotation):
    """Extract beat segments and labels from a record."""
    segments, labels, positions = [], [], []
    for peak, sym in zip(annotation.sample, annotation.symbol):
        if sym not in SYMBOL_TO_IDX:
            continue
        start = peak - WINDOW_SIZE
        end   = peak + WINDOW_SIZE
        if start < 0 or end > len(signal):
            continue
        seg = signal[start:end]
        if len(seg) != SEGMENT_LENGTH:
            continue
        segments.append(normalize_segment(seg))
        labels.append(SYMBOL_TO_IDX[sym])
        positions.append(int(peak))
    return np.array(segments, dtype=np.float32), np.array(labels), positions


def classify_beats(segments, model):
    """Run inference and return predicted class indices and probabilities."""
    if model is None or len(segments) == 0:
        return np.zeros(len(segments), dtype=int), np.zeros((len(segments), NUM_CLASSES))
    X = segments[..., np.newaxis]
    proba = model.predict(X, batch_size=256, verbose=0)
    preds = np.argmax(proba, axis=1)
    return preds, proba


# ─────────────────────────────────────────────
# ECG plot helpers
# ─────────────────────────────────────────────

def plot_ecg_with_labels(signal, positions, preds, record_name='ECG') -> str:
    """
    Plot full ECG signal with beat markers coloured by class.
    Returns base64-encoded PNG string.
    """
    # Show first 10 seconds
    display_len = min(len(signal), SAMPLING_RATE * 10)
    t = np.arange(display_len) / SAMPLING_RATE

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(t, signal[:display_len], color='#333333', linewidth=0.6, zorder=1)

    # Plot beat markers
    for pos, pred in zip(positions, preds):
        if pos >= display_len:
            continue
        cls  = CLASS_NAMES[pred]
        col  = CLASS_COLORS[cls]
        t_pos = pos / SAMPLING_RATE
        ax.axvline(t_pos, color=col, alpha=0.5, linewidth=1.0, zorder=2)
        ax.annotate(cls, xy=(t_pos, signal[pos]),
                    fontsize=6, color=col, ha='center',
                    xytext=(t_pos, signal[pos] + 0.3),
                    arrowprops=dict(arrowstyle='-', color=col, lw=0.5))

    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Amplitude (mV)')
    ax.set_title(f'CardioNet - Beat Classification: {record_name} (first 10 s)')
    ax.grid(True, alpha=0.2)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=CLASS_COLORS[c], label=f'{c}: {CLASS_DESCRIPTIONS[c].split("-")[0].strip()}')
        for c in CLASS_NAMES
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=7)
    plt.tight_layout()

    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=130)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


def plot_beat_distribution(preds) -> str:
    """Pie chart of predicted beat distribution. Returns base64 PNG."""
    from collections import Counter
    counts = Counter([CLASS_NAMES[p] for p in preds])

    fig, ax = plt.subplots(figsize=(5, 5))
    sizes  = [counts.get(c, 0) for c in CLASS_NAMES]
    colors = [CLASS_COLORS[c] for c in CLASS_NAMES]
    labels = [f"{c}\n({counts.get(c, 0)})" for c in CLASS_NAMES]
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors,
        autopct='%1.1f%%', startangle=140,
        wedgeprops={'edgecolor': 'white', 'linewidth': 1.5}
    )
    ax.set_title('Beat Type Distribution')
    plt.tight_layout()

    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=130)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


# ─────────────────────────────────────────────
# PDF Report
# ─────────────────────────────────────────────

class CardioNetReport(FPDF):
    def header(self):
        self.set_font('Helvetica', 'B', 14)
        self.set_text_color(30, 100, 180)
        self.cell(0, 10, 'CardioNet - ECG Arrhythmia Analysis Report', align='C', new_x='LMARGIN', new_y='NEXT')
        self.ln(2)
        self.set_draw_color(30, 100, 180)
        self.set_line_width(0.5)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10,
                  f'CardioNet | Page {self.page_no()} | Generated {datetime.now().strftime("%Y-%m-%d %H:%M")}',
                  align='C')


def generate_pdf_report(record_name, preds, proba, positions, ecg_img_b64) -> str:
    """Generate a PDF summary report and return its file path."""
    from collections import Counter
    counts   = Counter([CLASS_NAMES[int(p)] for p in preds])
    total    = len(preds)
    abnormal = sum(counts.get(c, 0) for c in ABNORMAL_CLASSES)
    abn_pct  = 100.0 * abnormal / total if total > 0 else 0

    pdf = CardioNetReport()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # ── Record info ──────────────────────────────────────────
    pdf.set_font('Helvetica', 'B', 11)
    pdf.set_text_color(50, 50, 50)
    pdf.cell(0, 8, 'Record Information', new_x='LMARGIN', new_y='NEXT')
    pdf.set_font('Helvetica', '', 10)
    for line in [
        f'Record Name   : {record_name}',
        f'Analysis Date : {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
        f'Model         : CardioNet 1D-CNN (AAMI 5-class)',
        f'Total Beats   : {total}',
    ]:
        pdf.cell(0, 6, line, new_x='LMARGIN', new_y='NEXT')
    pdf.ln(4)

    # ── Summary ──────────────────────────────────────────────
    pdf.set_font('Helvetica', 'B', 11)
    pdf.cell(0, 8, 'Summary', new_x='LMARGIN', new_y='NEXT')
    pdf.set_font('Helvetica', '', 10)
    pdf.cell(0, 6, f'Normal beats   : {counts.get("N", 0)} ({100*counts.get("N",0)/max(total,1):.1f}%)',
             new_x='LMARGIN', new_y='NEXT')
    pdf.cell(0, 6, f'Abnormal beats : {abnormal} ({abn_pct:.1f}%)',
             new_x='LMARGIN', new_y='NEXT')
    pdf.ln(4)

    # ── Class breakdown table ────────────────────────────────
    pdf.set_font('Helvetica', 'B', 11)
    pdf.cell(0, 8, 'Beat Classification Breakdown', new_x='LMARGIN', new_y='NEXT')
    pdf.set_fill_color(240, 245, 255)

    headers = ['Class', 'Description', 'Count', '%']
    widths  = [20, 110, 25, 25]

    pdf.set_font('Helvetica', 'B', 9)
    for h, w in zip(headers, widths):
        pdf.cell(w, 7, h, border=1, fill=True)
    pdf.ln()

    pdf.set_font('Helvetica', '', 9)
    for cls in CLASS_NAMES:
        cnt = counts.get(cls, 0)
        pct = 100.0 * cnt / max(total, 1)
        row = [cls, CLASS_DESCRIPTIONS[cls], str(cnt), f'{pct:.1f}%']
        for val, w in zip(row, widths):
            pdf.cell(w, 6, val, border=1)
        pdf.ln()

    # ── ECG image ────────────────────────────────────────────
    if ecg_img_b64:
        pdf.ln(5)
        pdf.set_font('Helvetica', 'B', 11)
        pdf.cell(0, 8, 'ECG Signal with Beat Labels (First 10 s)',
                 new_x='LMARGIN', new_y='NEXT')
        img_data = base64.b64decode(ecg_img_b64)
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            tmp.write(img_data)
            tmp_path = tmp.name
        try:
            pdf.image(tmp_path, x=10, w=190)
        finally:
            os.unlink(tmp_path)

    # ── Abnormal beats table ──────────────────────────────────
    abnormal_list = [
        (positions[i], round(positions[i] / SAMPLING_RATE, 3),
         CLASS_NAMES[int(preds[i])],
         round(float(proba[i][int(preds[i])]) * 100, 1))
        for i in range(len(preds))
        if CLASS_NAMES[int(preds[i])] in ABNORMAL_CLASSES
    ]
    if abnormal_list:
        pdf.ln(4)
        pdf.set_font('Helvetica', 'B', 11)
        pdf.cell(0, 8, f'Abnormal Beat Details (first 50 of {len(abnormal_list)})',
                 new_x='LMARGIN', new_y='NEXT')
        col_w = [30, 35, 30, 40]
        pdf.set_font('Helvetica', 'B', 8)
        pdf.set_fill_color(240, 245, 255)
        for h, w in zip(['Time (s)', 'Sample', 'Class', 'Confidence'], col_w):
            pdf.cell(w, 6, h, border=1, fill=True)
        pdf.ln()
        pdf.set_font('Helvetica', '', 8)
        for pos, t, cls, conf in abnormal_list[:50]:
            for val, w in zip([f'{t:.3f}', str(pos), cls, f'{conf:.1f}%'], col_w):
                pdf.cell(w, 5, val, border=1)
            pdf.ln()

    # ── Clinical note ────────────────────────────────────────
    pdf.ln(5)
    pdf.set_font('Helvetica', 'B', 11)
    pdf.set_text_color(50, 50, 50)
    pdf.cell(0, 8, 'Clinical Note', new_x='LMARGIN', new_y='NEXT')
    pdf.set_font('Helvetica', 'I', 9)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(0, 5,
        'This report is generated by an automated deep learning system for research '
        'purposes only. It is NOT a substitute for clinical diagnosis. All findings '
        'must be reviewed and confirmed by a qualified cardiologist.'
    )

    # ── Save ─────────────────────────────────────────────────
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    timestamp   = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_path = os.path.join(UPLOAD_DIR, f'report_{record_name}_{timestamp}.pdf')
    pdf.output(report_path)
    return report_path


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/status')
def status():
    model = get_model()
    baseline_exists  = os.path.exists(os.path.join(MODEL_DIR, 'baseline_model.keras'))
    augmented_exists = os.path.exists(os.path.join(MODEL_DIR, 'augmented_model.keras'))

    baseline_metrics  = None
    augmented_metrics = None
    from config import OUTPUT_DIR
    bm_path = os.path.join(OUTPUT_DIR, 'baseline_metrics.json')
    am_path = os.path.join(OUTPUT_DIR, 'augmented_metrics.json')
    if os.path.exists(bm_path):
        with open(bm_path) as f:
            baseline_metrics = json.load(f)
    if os.path.exists(am_path):
        with open(am_path) as f:
            augmented_metrics = json.load(f)

    return jsonify({
        'model_loaded':       model is not None,
        'baseline_trained':   baseline_exists,
        'augmented_trained':  augmented_exists,
        'active_model':       'augmented' if augmented_exists else ('baseline' if baseline_exists else 'none'),
        'baseline_metrics':   baseline_metrics,
        'augmented_metrics':  augmented_metrics,
        'class_names':        CLASS_NAMES
    })


@app.route('/api/analyze', methods=['POST'])
def analyze():
    """
    Accepts uploaded .dat + .hea + .atr files.
    Returns beat predictions, ECG plot, and distribution chart.
    Always returns JSON - never an HTML error page.
    """
    try:
        if 'dat_file' not in request.files:
            return jsonify({'error': 'No .dat file uploaded. Please select the .dat file.'}), 400

        dat_file = request.files['dat_file']
        hea_file = request.files.get('hea_file')
        atr_file = request.files.get('atr_file')

        if not dat_file or dat_file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400

        record_name = dat_file.filename.replace('.dat', '').replace('.DAT', '')

        # ── Save uploaded files to a temp directory ──────────
        tmpdir = tempfile.mkdtemp()
        try:
            dat_path = os.path.join(tmpdir, record_name + '.dat')
            dat_file.save(dat_path)

            if hea_file and hea_file.filename:
                hea_file.save(os.path.join(tmpdir, record_name + '.hea'))
            else:
                return jsonify({'error': 'Missing .hea file. Please upload all three files: .dat, .hea, .atr'}), 400

            if atr_file and atr_file.filename:
                atr_file.save(os.path.join(tmpdir, record_name + '.atr'))
            else:
                return jsonify({'error': 'Missing .atr file. Please upload all three files: .dat, .hea, .atr'}), 400

            # ── Load record ───────────────────────────────────
            rec_path = os.path.join(tmpdir, record_name)
            try:
                record     = wfdb.rdrecord(rec_path)
                annotation = wfdb.rdann(rec_path, 'atr')
            except Exception as e:
                return jsonify({'error': f'Could not read ECG record: {str(e)}'}), 400

            # ── Process signal ────────────────────────────────
            signal          = record.p_signal[:, 0].astype(np.float32)
            signal_filtered = bandpass_filter(signal)
            segments, _, positions = segment_beats(signal_filtered, annotation)

            if len(segments) == 0:
                return jsonify({'error': 'No valid beat segments found in this record.'}), 400

            # ── Classify ──────────────────────────────────────
            model        = get_model()
            preds, proba = classify_beats(segments, model)

            # ── Build result ──────────────────────────────────
            from collections import Counter
            counts   = Counter([CLASS_NAMES[int(p)] for p in preds])
            total    = len(preds)

            abnormal_beats = [
                {
                    'position':   positions[i],
                    'time_s':     round(positions[i] / SAMPLING_RATE, 3),
                    'class':      CLASS_NAMES[int(preds[i])],
                    'confidence': round(float(proba[i][int(preds[i])]) * 100, 1)
                }
                for i in range(len(preds))
                if CLASS_NAMES[int(preds[i])] in ABNORMAL_CLASSES
            ]

            ecg_img  = plot_ecg_with_labels(signal_filtered, positions, preds, record_name)
            dist_img = plot_beat_distribution(preds)

            result = {
                'record_name':    record_name,
                'total_beats':    total,
                'beat_counts':    {c: int(counts.get(c, 0)) for c in CLASS_NAMES},
                'abnormal_beats': abnormal_beats[:100],
                'abnormal_count': len(abnormal_beats),
                'ecg_plot':       ecg_img,
                'dist_plot':      dist_img,
                'predictions':    [int(p) for p in preds],
                'positions':      positions,
                'probabilities':  [[round(float(x), 4) for x in row] for row in proba[:100]]
            }

            # ── PDF report ────────────────────────────────────
            try:
                pdf_path = generate_pdf_report(
                    record_name, preds, proba, positions, ecg_img
                )
                result['report_filename'] = os.path.basename(pdf_path)
            except Exception as pdf_err:
                # PDF failure should not block the main result
                result['report_filename'] = None
                result['pdf_warning'] = str(pdf_err)

            return jsonify(result)

        finally:
            # Clean up temp files
            import shutil
            try:
                shutil.rmtree(tmpdir, ignore_errors=True)
            except Exception:
                pass

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Server error: {str(e)}'}), 500


@app.route('/api/report/<filename>')
def download_report(filename):
    """Download a generated PDF report."""
    path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(path):
        abort(404)
    return send_file(path, as_attachment=True, download_name=filename)


@app.route('/api/metrics')
def get_metrics():
    """Return saved model evaluation metrics."""
    from config import OUTPUT_DIR
    result = {}
    for name in ['baseline_metrics', 'augmented_metrics']:
        path = os.path.join(OUTPUT_DIR, f'{name}.json')
        if os.path.exists(path):
            with open(path) as f:
                result[name] = json.load(f)
    return jsonify(result)


@app.route('/api/plots')
def list_plots():
    """Return list of available output plots."""
    if not os.path.exists(PLOTS_DIR):
        return jsonify({'plots': []})
    plots = [f for f in os.listdir(PLOTS_DIR) if f.endswith('.png')]
    return jsonify({'plots': plots})


@app.route('/api/plots/<filename>')
def serve_plot(filename):
    path = os.path.join(PLOTS_DIR, filename)
    if not os.path.exists(path):
        abort(404)
    return send_file(path, mimetype='image/png')


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 50)
    print("  CardioNet Web Application")
    print(f"  Running at http://127.0.0.1:{FLASK_PORT}")
    print("=" * 50)
    app.run(host='0.0.0.0', port=FLASK_PORT, debug=FLASK_DEBUG)
