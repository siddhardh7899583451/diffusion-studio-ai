/**
 * Diffusion Studio AI — main application controller
 */
import { DDPMScheduler } from './scheduler.js';
import { ForwardDiffusionLab } from './forward-diffusion.js';
import { ReverseDiffusionStudio } from './reverse-diffusion.js';
import { INDUSTRY_CASES } from './industry-cases.js';
import { drawTensor, clearCanvas, drawChart } from './canvas-renderer.js';
import { runSchedulerChecks, summarizeResults } from './validation.js';
import { SeededRNG } from './noise.js';

const state = {
  scheduler: new DDPMScheduler(50, 'linear'),
  forward: null,
  reverse: null,
  digits: null,
  theme: 'dark',
  anim: { running: false, frame: 0, id: null },
  modelStatus: 'loading',
};

async function loadDigits() {
  const res = await fetch('assets/presets/digits.json');
  state.digits = await res.json();
}

function $(sel) {
  return document.querySelector(sel);
}
function $$(sel) {
  return [...document.querySelectorAll(sel)];
}

function navigate(sectionId) {
  $$('.nav-link').forEach((a) => a.classList.toggle('active', a.dataset.section === sectionId));
  $$('.section').forEach((s) => s.classList.toggle('active', s.id === sectionId));
  history.replaceState(null, '', `#${sectionId}`);
}

function setTheme(theme) {
  state.theme = theme;
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('ds-theme', theme);
}

/* ---------- Overview ---------- */
function initOverview() {
  const badge = $('#model-badge');
  if (state.modelStatus === 'onnx') {
    badge.textContent = 'Trained U-Net (ONNX) active';
    badge.className = 'badge badge-success';
  } else if (state.modelStatus === 'simulation') {
    badge.textContent = 'Educational simulation mode';
    badge.className = 'badge badge-warn';
  } else {
    badge.textContent = 'Loading model…';
    badge.className = 'badge';
  }
}

/* ---------- Forward Lab ---------- */
function initForward() {
  state.forward = new ForwardDiffusionLab(state.scheduler);
  const digitSel = $('#fwd-digit');
  const tSlider = $('#fwd-t');
  const schedSel = $('#fwd-schedule');
  const tLabel = $('#fwd-t-label');

  const refresh = () => {
    const d = digitSel.value;
    state.forward.setSchedule(schedSel.value);
    state.forward.setImage(state.digits[d], 42);
    const t = +tSlider.value;
    tLabel.textContent = t;
    const { xt, noise, x0, metrics } = state.forward.atTimestep(t);
    drawTensor($('#fwd-clean'), x0, 16, 16, { min: -1, max: 1 });
    drawTensor($('#fwd-noise'), noise, 16, 16);
    drawTensor($('#fwd-noisy'), xt, 16, 16);
    $('#fwd-beta').textContent = metrics.beta.toFixed(6);
    $('#fwd-alpha').textContent = metrics.alpha.toFixed(6);
    $('#fwd-alphabar').textContent = metrics.alphaBar.toFixed(6);
    $('#fwd-signal').textContent = (metrics.signalRetention * 100).toFixed(2) + '%';
    $('#fwd-noise-pct').textContent = (metrics.noiseContribution * 100).toFixed(2) + '%';
    $('#fwd-snr').textContent = metrics.snrDb.toFixed(2) + ' dB';
  };

  digitSel.addEventListener('change', refresh);
  tSlider.addEventListener('input', refresh);
  schedSel.addEventListener('change', () => {
    state.scheduler.setSchedule(schedSel.value);
    refresh();
    updateSchedulerCharts();
  });

  $('#fwd-play').addEventListener('click', () => {
    if (state.anim.running) return;
    state.anim.running = true;
    state.anim.frame = 0;
    const tick = () => {
      if (!state.anim.running) return;
      tSlider.value = state.anim.frame;
      refresh();
      state.anim.frame++;
      if (state.anim.frame >= 50) {
        state.anim.running = false;
        return;
      }
      state.anim.id = setTimeout(tick, 80);
    };
    tick();
  });
  $('#fwd-pause').addEventListener('click', () => {
    state.anim.running = false;
    if (state.anim.id) clearTimeout(state.anim.id);
  });
  $('#fwd-reset').addEventListener('click', () => {
    state.anim.running = false;
    tSlider.value = 0;
    refresh();
  });

  refresh();
}

/* ---------- Reverse Studio ---------- */
function initReverse() {
  // Reuse state.reverse created in boot() so ONNX session is preserved
  if (!state.reverse) {
    state.reverse = new ReverseDiffusionStudio(state.scheduler);
  }
  const status = $('#rev-status');
  status.textContent =
    state.modelStatus === 'onnx'
      ? 'Using verified ONNX Time-Conditioned U-Net (browser inference).'
      : 'Educational reverse-process simulation (trained weights unavailable in this session).';

  $('#rev-generate').addEventListener('click', async () => {
    const btn = $('#rev-generate');
    btn.disabled = true;
    btn.textContent = 'Generating…';
    const classLabel = +$('#rev-digit').value;
    const guidance = +$('#rev-guidance').value;
    const mode = $('#rev-mode').value;
    const det = $('#rev-det').checked;
    const seed = +$('#rev-seed').value || 42;

    if (state.digits[classLabel]) {
      state.reverse.setTemplate(state.digits[classLabel]);
    }

    const progress = $('#rev-progress');
    state.reverse.onProgress = (i, n, x) => {
      progress.style.width = `${(100 * i) / n}%`;
      if (i % 5 === 0 || i === n) {
        drawTensor($('#rev-current'), x, 16, 16);
      }
    };

    try {
      const res = await state.reverse.sample({
        classLabel,
        guidanceScale: guidance,
        deterministic: det,
        mode,
        seed,
        captureEvery: 5,
      });
      drawTensor($('#rev-final'), res.finalImage, 16, 16);
      const traj = $('#rev-trajectory');
      traj.innerHTML = '';
      res.trajectory.forEach((frame) => {
        const c = document.createElement('canvas');
        c.width = 64;
        c.height = 64;
        c.title = `t=${frame.timestep}`;
        drawTensor(c, frame.image, 16, 16);
        const wrap = document.createElement('div');
        wrap.className = 'traj-item';
        wrap.innerHTML = `<span>t=${frame.timestep}</span>`;
        wrap.prepend(c);
        traj.appendChild(wrap);
      });
      $('#rev-mode-label').textContent =
        res.mode === 'onnx' ? 'Neural network (ONNX)' : 'Educational simulation';
    } catch (e) {
      console.error(e);
      alert('Generation failed: ' + e.message);
    } finally {
      btn.disabled = false;
      btn.textContent = 'Generate';
      progress.style.width = '0%';
    }
  });
}

/* ---------- Scheduler Explorer ---------- */
function updateSchedulerCharts() {
  const linear = new DDPMScheduler(50, 'linear').series();
  const cosine = new DDPMScheduler(50, 'cosine').series();
  drawChart($('#chart-beta'), [
    { data: linear.betas, color: '#10b981', label: 'Linear β' },
    { data: cosine.betas, color: '#8b5cf6', label: 'Cosine β' },
  ], { xLabel: 'timestep' });
  drawChart($('#chart-alphabar'), [
    { data: linear.alphasCumprod, color: '#10b981', label: 'Linear ᾱ' },
    { data: cosine.alphasCumprod, color: '#8b5cf6', label: 'Cosine ᾱ' },
  ], { xLabel: 'timestep' });
  drawChart($('#chart-snr'), [
    { data: linear.snrDb, color: '#10b981', label: 'Linear SNR dB' },
    { data: cosine.snrDb, color: '#8b5cf6', label: 'Cosine SNR dB' },
  ], { xLabel: 'timestep' });
  drawChart($('#chart-signal'), [
    { data: linear.signal, color: '#10b981', label: 'Linear signal' },
    { data: linear.noise, color: '#f59e0b', label: 'Linear noise' },
  ], { xLabel: 'timestep' });
}

function initScheduler() {
  updateSchedulerCharts();
  $('#sched-rebuild').addEventListener('click', updateSchedulerCharts);
}

/* ---------- Image Variation ---------- */
function initVariation() {
  $('#var-run').addEventListener('click', async () => {
    const digit = +$('#var-digit').value;
    const step = +$('#var-step').value;
    const seed = +$('#var-seed').value || 7;
    $('#var-run').disabled = true;
    try {
      if (!state.reverse) state.reverse = new ReverseDiffusionStudio(state.scheduler);
      if (state.digits[digit]) state.reverse.setTemplate(state.digits[digit]);
      const res = await state.reverse.variation(state.digits[digit], step, digit, seed);
      drawTensor($('#var-orig'), res.original, 16, 16, { min: -1, max: 1 });
      drawTensor($('#var-noisy'), res.noisy, 16, 16);
      drawTensor($('#var-result'), res.result, 16, 16);
      $('#var-meta').textContent = `noise step=${step} · mode=${res.mode}`;
    } catch (e) {
      alert(e.message);
    } finally {
      $('#var-run').disabled = false;
    }
  });
}

/* ---------- Industry ---------- */
function showIndustry(id) {
  const noise = +$('#ind-noise').value;
  const fn = INDUSTRY_CASES[id];
  if (!fn) return;
  const res = fn(noise);
  $('#ind-title').textContent = res.title;
  $('#ind-disclaimer').textContent = res.disclaimer;
  const canvases = [
    ['#ind-clean', res.clean],
    ['#ind-noisy', res.noisy],
    ['#ind-result', res.result],
  ];
  for (const [sel, data] of canvases) {
    const c = $(sel);
    c.width = 192;
    c.height = Math.round(192 * (res.H / res.W));
    drawTensor(c, data, res.H, res.W, { min: 0, max: 1, scale: Math.floor(192 / res.W) });
  }
}

function initIndustry() {
  $$('[data-case]').forEach((btn) => {
    btn.addEventListener('click', () => {
      $$('[data-case]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      showIndustry(btn.dataset.case);
    });
  });
  $('#ind-noise').addEventListener('input', () => {
    const active = document.querySelector('[data-case].active');
    if (active) showIndustry(active.dataset.case);
  });
  showIndustry('healthcare');
  document.querySelector('[data-case="healthcare"]')?.classList.add('active');
}

/* ---------- Tests ---------- */
function initTests() {
  $('#run-tests').addEventListener('click', () => {
    const results = runSchedulerChecks();
    const summary = summarizeResults(results);
    const el = $('#test-results');
    el.innerHTML = `<p><strong>${summary.passed}/${summary.total} passed</strong></p>` +
      results
        .map(
          (r) =>
            `<div class="test-row ${r.pass ? 'pass' : 'fail'}">${r.pass ? '✓' : '✗'} ${r.name}${
              r.error ? ' — ' + r.error : ''
            }</div>`
        )
        .join('');
  });
}

/* ---------- Boot ---------- */
async function boot() {
  // Help ONNX Runtime Web locate WASM binaries from the CDN
  if (typeof ort !== 'undefined') {
    ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
    ort.env.wasm.numThreads = 1;
  }

  const saved = localStorage.getItem('ds-theme');
  if (saved) setTheme(saved);

  $('#theme-toggle')?.addEventListener('click', () => {
    setTheme(state.theme === 'dark' ? 'light' : 'dark');
  });

  $$('.nav-link').forEach((a) => {
    a.addEventListener('click', (e) => {
      e.preventDefault();
      navigate(a.dataset.section);
    });
  });

  await loadDigits();

  // Try ONNX
  state.reverse = new ReverseDiffusionStudio(state.scheduler);
  const ok = await state.reverse.initONNX('models/diffusion_unet.onnx');
  state.modelStatus = ok ? 'onnx' : 'simulation';

  initOverview();
  initForward();
  initReverse();
  initScheduler();
  initVariation();
  initIndustry();
  initTests();

  const hash = location.hash.replace('#', '') || 'overview';
  navigate(hash);

  $('#year').textContent = new Date().getFullYear();
}

boot().catch(console.error);
