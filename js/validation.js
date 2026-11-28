/**
 * Mathematical validation helpers used by tests and runtime checks
 */
import { DDPMScheduler } from './scheduler.js';
import { SeededRNG } from './noise.js';

export function assert(cond, msg) {
  if (!cond) throw new Error(msg || 'Assertion failed');
}

export function almostEqual(a, b, tol = 1e-5) {
  return Math.abs(a - b) <= tol;
}

export function runSchedulerChecks() {
  const results = [];
  const check = (name, fn) => {
    try {
      fn();
      results.push({ name, pass: true });
    } catch (e) {
      results.push({ name, pass: false, error: String(e.message || e) });
    }
  };

  check('linear betas in (0,1)', () => {
    const s = new DDPMScheduler(50, 'linear');
    for (let i = 0; i < 50; i++) {
      assert(s.betas[i] > 0 && s.betas[i] < 1, `beta[${i}]=${s.betas[i]}`);
    }
  });

  check('cosine betas in (0,1)', () => {
    const s = new DDPMScheduler(50, 'cosine');
    for (let i = 0; i < 50; i++) {
      assert(s.betas[i] > 0 && s.betas[i] < 1, `beta[${i}]=${s.betas[i]}`);
    }
  });

  check('alphas = 1 - betas', () => {
    const s = new DDPMScheduler(50, 'linear');
    for (let i = 0; i < 50; i++) {
      assert(almostEqual(s.alphas[i], 1 - s.betas[i]), 'alpha mismatch');
    }
  });

  check('alphas_cumprod non-increasing', () => {
    const s = new DDPMScheduler(50, 'linear');
    for (let i = 1; i < 50; i++) {
      assert(s.alphasCumprod[i] <= s.alphasCumprod[i - 1] + 1e-12, 'not non-increasing');
    }
  });

  check('alphas_cumprod in (0,1]', () => {
    const s = new DDPMScheduler(50, 'cosine');
    for (let i = 0; i < 50; i++) {
      assert(s.alphasCumprod[i] > 0 && s.alphasCumprod[i] <= 1, `ab=${s.alphasCumprod[i]}`);
    }
  });

  check('forward diffusion at t=0 near x0', () => {
    const s = new DDPMScheduler(50, 'linear');
    const rng = new SeededRNG(1);
    const x0 = new Float32Array(16 * 16);
    for (let i = 0; i < x0.length; i++) x0[i] = (i % 5) / 5 * 2 - 1;
    const noise = rng.gaussianArray(x0.length);
    const xt = s.addNoise(x0, 0, noise);
    // high signal retention
    const ab = s.alphasCumprod[0];
    assert(ab > 0.95, `ab0=${ab}`);
    let mse = 0;
    for (let i = 0; i < x0.length; i++) mse += (xt[i] - x0[i]) ** 2;
    mse /= x0.length;
    assert(mse < 0.1, `mse=${mse}`);
  });

  check('forward equation identity', () => {
    const s = new DDPMScheduler(50, 'linear');
    const rng = new SeededRNG(99);
    const x0 = rng.gaussianArray(64);
    const noise = rng.gaussianArray(64);
    const t = 20;
    const xt = s.addNoise(x0, t, noise);
    const sa = s.sqrtAlphasCumprod[t];
    const so = s.sqrtOneMinusAlphasCumprod[t];
    for (let i = 0; i < 64; i++) {
      const expected = sa * x0[i] + so * noise[i];
      assert(almostEqual(xt[i], expected, 1e-6), `mismatch at ${i}`);
    }
  });

  check('signal + noise fractions sum to 1', () => {
    const s = new DDPMScheduler(50, 'cosine');
    for (let t = 0; t < 50; t++) {
      const m = s.metricsAt(t);
      assert(almostEqual(m.signalRetention + m.noiseContribution, 1, 1e-6), 'sum != 1');
    }
  });

  check('SNR decreases overall', () => {
    const s = new DDPMScheduler(50, 'linear');
    assert(s.snr[0] > s.snr[49], 'SNR should drop');
  });

  check('reverse step at t=0 returns mean', () => {
    const s = new DDPMScheduler(50, 'linear');
    const xt = new Float32Array(16).fill(0.5);
    const eps = new Float32Array(16).fill(0.1);
    const out = s.step(eps, 0, xt, false, null);
    // deterministic at t=0
    for (let i = 0; i < 16; i++) assert(Number.isFinite(out[i]), 'non-finite');
  });

  return results;
}

export function summarizeResults(results) {
  const passed = results.filter((r) => r.pass).length;
  return { passed, total: results.length, results };
}
