/**
 * Reverse Diffusion Studio — DDPM / DDIM sampling with optional ONNX U-Net
 * Falls back to educational simulation if model is unavailable.
 */
import { DDPMScheduler } from './scheduler.js';
import { SeededRNG, gaussianNoise } from './noise.js';

export class ReverseDiffusionStudio {
  constructor(scheduler = null) {
    this.scheduler = scheduler || new DDPMScheduler(50, 'linear');
    this.session = null;
    this.modelReady = false;
    this.modelMode = 'simulation'; // 'onnx' | 'simulation'
    this.H = 16;
    this.W = 16;
    this.onProgress = null;
  }

  async initONNX(modelUrl = 'models/diffusion_unet.onnx') {
    try {
      if (typeof ort === 'undefined') {
        console.warn('ONNX Runtime not loaded');
        this.modelMode = 'simulation';
        return false;
      }
      // Prefer single-thread WASM for broad browser compatibility
      ort.env.wasm.numThreads = 1;
      if (!ort.env.wasm.wasmPaths) {
        ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
      }
      // Load as ArrayBuffer — more reliable than URL path in some hosts
      const resp = await fetch(modelUrl);
      if (!resp.ok) throw new Error('Model fetch failed: HTTP ' + resp.status);
      const buf = await resp.arrayBuffer();
      this.session = await ort.InferenceSession.create(buf, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      this.modelReady = true;
      this.modelMode = 'onnx';
      console.log('ONNX U-Net loaded', this.session.inputNames, this.session.outputNames);
      return true;
    } catch (e) {
      console.warn('ONNX load failed, using educational simulation:', e && (e.message || e));
      this.modelMode = 'simulation';
      this.modelReady = false;
      return false;
    }
  }

  /**
   * Predict noise ε_θ(x_t, t, y) via ONNX or simulation
   */
  async predictNoise(xt, t, classLabel, guidanceScale = 1.0) {
    if (this.modelMode === 'onnx' && this.session) {
      return this._onnxPredict(xt, t, classLabel, guidanceScale);
    }
    return this._simPredict(xt, t, classLabel, guidanceScale);
  }

  async _onnxPredict(xt, t, classLabel, guidanceScale) {
    const N = xt.length;
    const xTensor = new ort.Tensor('float32', xt, [1, 1, this.H, this.W]);
    const tTensor = new ort.Tensor('int64', BigInt64Array.from([BigInt(t)]), [1]);
    const outName = this.session.outputNames[0];

    if (classLabel != null && guidanceScale > 1.0) {
      const yCond = new ort.Tensor('int64', BigInt64Array.from([BigInt(classLabel)]), [1]);
      const yUncond = new ort.Tensor('int64', BigInt64Array.from([BigInt(10)]), [1]);
      const resCond = await this.session.run({ x: xTensor, t: tTensor, y: yCond });
      const resUncond = await this.session.run({ x: xTensor, t: tTensor, y: yUncond });
      const c = resCond[outName].data;
      const u = resUncond[outName].data;
      const out = new Float32Array(N);
      for (let i = 0; i < N; i++) {
        out[i] = u[i] + guidanceScale * (c[i] - u[i]);
      }
      return out;
    }

    const y = classLabel != null ? classLabel : 10;
    const yTensor = new ort.Tensor('int64', BigInt64Array.from([BigInt(y)]), [1]);
    const res = await this.session.run({ x: xTensor, t: tTensor, y: yTensor });
    return new Float32Array(res[outName].data);
  }

  /**
   * Educational simulation: bias noise prediction toward a soft digit template.
   * Clearly NOT a trained network — used only when ONNX is unavailable.
   */
  _simPredict(xt, t, classLabel, guidanceScale) {
    const N = xt.length;
    const out = new Float32Array(N);
    // Approximate: residual toward zero (pure denoising) with mild class bias
    const strength = (t + 1) / this.scheduler.numTimesteps;
    for (let i = 0; i < N; i++) {
      // Predict noise ≈ current residual (identity-ish), scaled
      out[i] = xt[i] * 0.85 * strength;
    }
    if (classLabel != null && this._template) {
      const tpl = this._template;
      const g = Math.max(0, guidanceScale - 1) * 0.15;
      for (let i = 0; i < N; i++) {
        // Mild pull toward template structure in noise space
        out[i] -= g * tpl[i] * (1 - strength);
      }
    }
    return out;
  }

  setTemplate(img01) {
    // Store as [-1,1] for simulation guidance
    const flat = img01 instanceof Float32Array ? img01 : Float32Array.from(img01.flat ? img01.flat() : img01);
    this._template = new Float32Array(flat.length);
    for (let i = 0; i < flat.length; i++) this._template[i] = flat[i] * 2 - 1;
  }

  /**
   * Full reverse sampling trajectory
   */
  async sample({
    classLabel = 3,
    guidanceScale = 3.0,
    deterministic = false,
    mode = 'ddpm', // 'ddpm' | 'ddim'
    seed = 42,
    captureEvery = 5,
  } = {}) {
    const T = this.scheduler.numTimesteps;
    const N = this.H * this.W;
    const rng = new SeededRNG(seed);
    let x = rng.gaussianArray(N);
    const trajectory = [];

    const push = (step, img) => {
      trajectory.push({
        step,
        timestep: step,
        image: Float32Array.from(img),
        snrDb: step < T ? this.scheduler.metricsAt(Math.min(step, T - 1)).snrDb : -20,
      });
    };

    push(T, x);

    if (mode === 'ddim') {
      // Subsample timesteps for DDIM
      const steps = [];
      const nSteps = Math.min(T, 25);
      for (let i = 0; i < nSteps; i++) {
        steps.push(Math.floor((T - 1) * (1 - i / (nSteps - 1))));
      }
      for (let i = 0; i < steps.length; i++) {
        const t = steps[i];
        const tPrev = i + 1 < steps.length ? steps[i + 1] : -1;
        const eps = await this.predictNoise(x, t, classLabel, guidanceScale);
        x = this.scheduler.ddimStep(eps, t, tPrev, x, deterministic ? 0 : 0.0);
        if (i % Math.max(1, Math.floor(captureEvery / 2)) === 0 || tPrev < 0) push(Math.max(tPrev, 0), x);
        if (this.onProgress) this.onProgress(i + 1, steps.length, x);
      }
    } else {
      for (let t = T - 1; t >= 0; t--) {
        const eps = await this.predictNoise(x, t, classLabel, guidanceScale);
        const noise = deterministic || t === 0 ? null : rng.gaussianArray(N);
        x = this.scheduler.step(eps, t, x, deterministic, noise);
        if (t % captureEvery === 0 || t === 0) push(t, x);
        if (this.onProgress) this.onProgress(T - t, T, x);
      }
    }

    return {
      finalImage: x,
      trajectory,
      totalSteps: T,
      classLabel,
      guidanceScale,
      mode: this.modelMode,
      samplingMode: mode,
    };
  }

  /**
   * Image variation: noise to t=noiseStep then denoise
   */
  async variation(x0_01, noiseStep = 15, classLabel = 3, seed = 42) {
    const N = this.H * this.W;
    const flat = x0_01 instanceof Float32Array ? x0_01 : Float32Array.from(
      Array.isArray(x0_01[0]) ? x0_01.flat() : x0_01
    );
    const x0 = new Float32Array(N);
    for (let i = 0; i < N; i++) x0[i] = flat[i] * 2 - 1;

    const rng = new SeededRNG(seed);
    const noise = rng.gaussianArray(N);
    let x = this.scheduler.addNoise(x0, noiseStep, noise);

    for (let t = noiseStep; t >= 0; t--) {
      const eps = await this.predictNoise(x, t, classLabel, 2.0);
      const n = t === 0 ? null : rng.gaussianArray(N);
      x = this.scheduler.step(eps, t, x, false, n);
    }
    return {
      original: x0,
      noisy: this.scheduler.addNoise(x0, noiseStep, noise),
      result: x,
      noiseStep,
      mode: this.modelMode,
    };
  }
}
