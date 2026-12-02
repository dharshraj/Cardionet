/**
 * CardioNet — Frontend JavaScript
 * Handles file upload, API calls, result rendering, and metrics display.
 */

// ─────────────────────────────────────────────
// Toast notifications
// ─────────────────────────────────────────────

function showToast(msg, type = 'info', duration = 4000) {
  let container = document.querySelector('.toast-container');
  if (!container) {
    container = document.createElement('div');
    container.className = 'toast-container';
    document.body.appendChild(container);
  }
  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  toast.textContent = msg;
  container.appendChild(toast);
  setTimeout(() => toast.remove(), duration);
}

// ─────────────────────────────────────────────
// App state
// ─────────────────────────────────────────────

const state = {
  files: {},       // { dat, hea, atr }
  result: null,
  reportFilename: null
};

const CLASS_COLORS = {
  N: '#2196F3', S: '#FF9800', V: '#F44336', F: '#9C27B0', Q: '#795548'
};

// ─────────────────────────────────────────────
// Status badge
// ─────────────────────────────────────────────

async function loadStatus() {
  try {
    const res  = await fetch('/api/status');
    const data = await res.json();
    const badge = document.getElementById('modelBadge');
    if (data.active_model === 'augmented') {
      badge.textContent = '✓ Augmented Model Active';
      badge.style.background = 'rgba(46,125,50,.8)';
    } else if (data.active_model === 'baseline') {
      badge.textContent = '✓ Baseline Model Active';
      badge.style.background = 'rgba(21,101,192,.8)';
    } else {
      badge.textContent = '⚠ No Model Trained';
      badge.style.background = 'rgba(198,40,40,.7)';
    }
  } catch {
    document.getElementById('modelBadge').textContent = 'Status Unknown';
  }
}

// ─────────────────────────────────────────────
// File drag & drop / input
// ─────────────────────────────────────────────

function initUpload() {
  const dropZone  = document.getElementById('dropZone');
  const fileInput = document.getElementById('fileInput');
  const analyzeBtn = document.getElementById('analyzeBtn');

  dropZone.addEventListener('click', () => fileInput.click());

  dropZone.addEventListener('dragover', e => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
  });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
  dropZone.addEventListener('drop', e => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    handleFiles([...e.dataTransfer.files]);
  });

  fileInput.addEventListener('change', () => handleFiles([...fileInput.files]));

  analyzeBtn.addEventListener('click', runAnalysis);
}

function handleFiles(files) {
  files.forEach(file => {
    const ext = file.name.split('.').pop().toLowerCase();
    if (['dat', 'hea', 'atr'].includes(ext)) {
      state.files[ext] = file;
    }
  });
  renderFileList();
  checkReady();
}

function renderFileList() {
  const container = document.getElementById('fileList');
  const exts = Object.keys(state.files);
  if (exts.length === 0) {
    container.classList.add('hidden');
    return;
  }
  container.classList.remove('hidden');
  container.innerHTML = exts.map(ext => {
    const f = state.files[ext];
    return `<div class="file-chip">
      <span class="ext">${ext}</span>
      ${f.name} (${(f.size / 1024).toFixed(1)} KB)
    </div>`;
  }).join('');
}

function checkReady() {
  const btn = document.getElementById('analyzeBtn');
  btn.disabled = !state.files.dat;
}

// ─────────────────────────────────────────────
// Analysis
// ─────────────────────────────────────────────

async function runAnalysis() {
  const btn     = document.getElementById('analyzeBtn');
  const btnText = document.getElementById('analyzeBtnText');
  const spinner = document.getElementById('analyzeSpinner');

  btn.disabled = true;
  btnText.textContent = 'Analyzing…';
  spinner.classList.remove('hidden');

  const form = new FormData();
  form.append('dat_file', state.files.dat);
  if (state.files.hea) form.append('hea_file', state.files.hea);
  if (state.files.atr) form.append('atr_file', state.files.atr);

  try {
    const res = await fetch('/api/analyze', { method: 'POST', body: form });
    const contentType = res.headers.get('content-type') || '';
    if (!contentType.includes('application/json')) {
      // Server returned HTML (unexpected crash) — show raw status
      const text = await res.text();
      console.error('Non-JSON response:', text);
      throw new Error(`Server returned HTTP ${res.status}. Check the terminal running app.py for the full error.`);
    }
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || `Server error (${res.status})`);
    }
    state.result = data;
    state.reportFilename = data.report_filename;
    renderResults(data);
    showToast('Analysis complete!', 'success');
  } catch (err) {
    showToast(`Error: ${err.message}`, 'error', 8000);
  } finally {
    btn.disabled = false;
    btnText.textContent = 'Analyze ECG';
    spinner.classList.add('hidden');
  }
}

// ─────────────────────────────────────────────
// Result rendering
// ─────────────────────────────────────────────

function renderResults(data) {
  const resultsSection = document.getElementById('results');
  resultsSection.classList.remove('hidden');

  // ── Summary cards ────────────────────────────
  const total    = data.total_beats;
  const abnormal = data.abnormal_count;
  const normal   = data.beat_counts['N'] || 0;
  const abn_pct  = total > 0 ? ((abnormal / total) * 100).toFixed(1) : '0.0';

  document.getElementById('summaryCards').innerHTML = `
    <div class="summary-card">
      <div class="value">${total.toLocaleString()}</div>
      <div class="label">Total Beats</div>
    </div>
    <div class="summary-card success">
      <div class="value">${normal.toLocaleString()}</div>
      <div class="label">Normal (N)</div>
    </div>
    <div class="summary-card ${abnormal > 0 ? 'danger' : 'success'}">
      <div class="value">${abnormal.toLocaleString()}</div>
      <div class="label">Abnormal Beats</div>
    </div>
    <div class="summary-card ${parseFloat(abn_pct) > 5 ? 'warning' : 'success'}">
      <div class="value">${abn_pct}%</div>
      <div class="label">Abnormal %</div>
    </div>
    ${Object.entries(data.beat_counts).filter(([c]) => c !== 'N').map(([cls, cnt]) =>
      `<div class="summary-card">
         <div class="value" style="color:${CLASS_COLORS[cls]}">${cnt.toLocaleString()}</div>
         <div class="label">Class ${cls}</div>
       </div>`
    ).join('')}
  `;

  // ── ECG plot ─────────────────────────────────
  document.getElementById('ecgPlot').src = `data:image/png;base64,${data.ecg_plot}`;

  // ── Distribution chart ────────────────────────
  document.getElementById('distPlot').src = `data:image/png;base64,${data.dist_plot}`;

  // ── Abnormal beats table ──────────────────────
  const tableWrap = document.getElementById('abnormalTable');
  if (data.abnormal_beats.length === 0) {
    tableWrap.innerHTML = '<p style="color:#2E7D32;padding:16px;">No abnormal beats detected.</p>';
  } else {
    const rows = data.abnormal_beats.slice(0, 50).map(b =>
      `<tr>
        <td>${b.time_s.toFixed(3)} s</td>
        <td>${b.position}</td>
        <td><span class="badge badge-${b.class}">${b.class}</span></td>
        <td>${b.confidence}%</td>
       </tr>`
    ).join('');
    tableWrap.innerHTML = `
      <table>
        <thead>
          <tr><th>Time (s)</th><th>Sample</th><th>Class</th><th>Confidence</th></tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
      ${data.abnormal_beats.length > 50
        ? `<p style="font-size:.8rem;color:#757575;padding:8px;">
             Showing 50 of ${data.abnormal_beats.length} abnormal beats.
           </p>` : ''}
    `;
  }

  // ── Report download button ────────────────────
  document.getElementById('downloadBtn').onclick = () => {
    if (state.reportFilename) {
      window.location.href = `/api/report/${state.reportFilename}`;
    }
  };

  // Scroll to results
  resultsSection.scrollIntoView({ behavior: 'smooth' });
}

// ─────────────────────────────────────────────
// Metrics section
// ─────────────────────────────────────────────

async function loadMetrics() {
  const wrap = document.getElementById('metricsContent');
  try {
    const res  = await fetch('/api/metrics');
    const data = await res.json();

    const baseline  = data.baseline_metrics;
    const augmented = data.augmented_metrics;

    if (!baseline && !augmented) {
      wrap.innerHTML = `
        <p class="loading-text">
          Models have not been trained yet. Run <code>python run_pipeline.py</code>
          to train the models first.
        </p>`;
      return;
    }

    let html = '';

    // ── Overall metric cards ──────────────────────
    if (baseline || augmented) {
      html += '<div class="metrics-grid">';
      if (baseline) html += buildMetricCard('Baseline 1D-CNN', baseline);
      if (augmented) html += buildMetricCard('GAN-Augmented 1D-CNN', augmented);
      html += '</div>';
    }

    // ── Comparison table ──────────────────────────
    if (baseline && augmented) {
      html += buildComparisonTable(baseline, augmented);
    }

    wrap.innerHTML = html;
  } catch (e) {
    wrap.innerHTML = '<p class="loading-text">Could not load metrics.</p>';
  }
}

function buildMetricCard(title, m) {
  const overall = [
    ['Accuracy',       (m.accuracy * 100).toFixed(2) + '%'],
    ['Macro F1-Score', m.macro_f1.toFixed(4)],
    ['Macro Precision',m.macro_precision ? m.macro_precision.toFixed(4) : '—'],
    ['Macro Recall',   m.macro_recall    ? m.macro_recall.toFixed(4)    : '—']
  ];
  const perClass = m.per_class || {};

  return `
    <div class="metric-card">
      <h3>${title}</h3>
      ${overall.map(([l, v]) => `
        <div class="metric-row">
          <span class="label">${l}</span>
          <span class="val">${v}</span>
        </div>`).join('')}
      <br/>
      <table style="width:100%;font-size:.8rem;border-collapse:collapse">
        <tr style="background:#EFF3FA">
          <th style="padding:6px;text-align:left">Class</th>
          <th style="padding:6px">Precision</th>
          <th style="padding:6px">Recall</th>
          <th style="padding:6px">F1</th>
          <th style="padding:6px">Support</th>
        </tr>
        ${Object.entries(perClass).map(([cls, vals]) => `
          <tr>
            <td style="padding:6px"><span class="badge badge-${cls}">${cls}</span></td>
            <td style="padding:6px;text-align:center">${vals.precision.toFixed(3)}</td>
            <td style="padding:6px;text-align:center">${vals.recall.toFixed(3)}</td>
            <td style="padding:6px;text-align:center">${vals['f1-score'].toFixed(3)}</td>
            <td style="padding:6px;text-align:center">${vals.support.toLocaleString()}</td>
          </tr>`).join('')}
      </table>
    </div>`;
}

function buildComparisonTable(baseline, augmented) {
  const classes = Object.keys(baseline.per_class || {});

  const overallRows = [
    ['Accuracy',        baseline.accuracy,        augmented.accuracy],
    ['Macro F1-Score',  baseline.macro_f1,         augmented.macro_f1],
    ['Macro Precision', baseline.macro_precision,  augmented.macro_precision],
    ['Macro Recall',    baseline.macro_recall,     augmented.macro_recall]
  ].filter(([, b, a]) => b !== undefined && a !== undefined);

  const classRows = classes.flatMap(cls => [
    [`${cls} — Recall`,   baseline.per_class[cls].recall,     augmented.per_class[cls].recall],
    [`${cls} — F1-Score`, baseline.per_class[cls]['f1-score'], augmented.per_class[cls]['f1-score']]
  ]);

  function deltaClass(b, a) {
    const d = a - b;
    if (Math.abs(d) < 0.0001) return 'delta-neu';
    return d > 0 ? 'delta-pos' : 'delta-neg';
  }
  function fmtDelta(b, a) {
    const d = a - b;
    return (d >= 0 ? '+' : '') + d.toFixed(4);
  }

  const rows = [...overallRows, ...classRows].map(([label, b, a]) => `
    <tr>
      <td>${label}</td>
      <td>${(b * (label.includes('%') ? 100 : 100)).toFixed ? (parseFloat(b) * 100 > 1 ? b.toFixed(4) : b.toFixed(4)) : b}</td>
      <td>${parseFloat(a).toFixed(4)}</td>
      <td class="${deltaClass(b, a)}">${fmtDelta(b, a)}</td>
    </tr>`).join('');

  return `
    <div class="result-card" style="margin-top:24px">
      <h3 class="card-title">Baseline vs Augmented — Full Comparison</h3>
      <div class="table-wrap">
        <table class="comparison-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th>Baseline</th>
              <th>Augmented</th>
              <th>Δ Change</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    </div>`;
}

// ─────────────────────────────────────────────
// Init
// ─────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
  initUpload();
  loadStatus();
  loadMetrics();
});
