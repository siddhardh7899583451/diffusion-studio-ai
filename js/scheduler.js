/**
 * DDPM Noise Scheduler — linear & cosine schedules
 * Implements β, α, ᾱ, SNR exactly as in Ho et al. (2020) / Nichol & Dhariwal (2021)
 */
export class DDPMScheduler {
  /**
   * @param {number} numTimesteps
   * @param {'linear'|'cosine'} scheduleType
   * @param {number} betaStart
   * @param {number} betaEnd
   */
  constructor(numTimesteps = 50, scheduleType = 'linear', betaStart = 0.0001, betaEnd = 0.02) {
    this.numTimesteps = numTimesteps;
    this.scheduleType = scheduleType;
    this.betaStart = betaStart;
    this.betaEnd = betaEnd;
    this._build();
  }

  _build() {
    const T = this.numTimesteps;
    if (this.scheduleType === 'linear') {
      this.betas = new Float32Array(T);
      for (let i = 0; i < T; i++) {
        this.betas[i] = this.betaStart + (this.betaEnd - this.betaStart) * (i / (T - 1));
      }
    } else if (this.scheduleType === 'cosine') {
      const s = 0.008;
      const f = new Float32Array(T + 1);
      for (let i = 0; i <= T; i++) {
        const t = i / T;
        f[i] = Math.cos(((t + s) / (1 + s)) * (Math.PI / 2)) ** 2;
      }
      this.betas = new Float32Array(T);
      for (let i = 0; i < T; i++) {
        let b = 1 - f[i + 1] / f[i];
        b = Math.max(1e-5, Math.min(0.999, b));
        this.betas[i] = b;
      }
    } else {
      throw new Error(`Unknown schedule: ${this.scheduleType}`);
    }

    this.alphas = new Float32Array(T);
    this.alphasCumprod = new Float32Array(T);
    this.alphasCumprodPrev = new Float32Array(T);
    this.sqrtAlphasCumprod = new Float32Array(T);
    this.sqrtOneMinusAlphasCumprod = new Float32Array(T);
    this.posteriorVariance = new Float32Array(T);
    this.snr = new Float32Array(T);

    let cum = 1;
    for (let i = 0; i < T; i++) {
      this.alphas[i] = 1 - this.betas[i];
      cum *= this.alphas[i];
      this.alphasCumprod[i] = cum;
      this.alphasCumprodPrev[i] = i === 0 ? 1 : this.alphasCumprod[i - 1];
      this.sqrtAlphasCumprod[i] = Math.sqrt(cum);
      this.sqrtOneMinusAlphasCumprod[i] = Math.sqrt(1 - cum);
      this.posteriorVariance[i] =
        (this.betas[i] * (1 - this.alphasCumprodPrev[i])) / (1 - this.alphasCumprod[i]);
      this.snr[i] = cum / (1 - cum + 1e-12);
    }
  }

  setSchedule(type) {
    this.scheduleType = type;
    this._build();
  }

  /**
   * Forward diffusion: x_t = √ᾱ_t x_0 + √(1-ᾱ_t) ε
   * @param {Float32Array} x0 flat [H*W] or [C*H*W]
   * @param {number} t timestep index
   * @param {Float32Array} noise same shape (reused for consistent trajectories)
   * @returns {Float32Array}
   */
  addNoise(x0, t, noise) {
    const sa = this.sqrtAlphasCumprod[t];
    const so = this.sqrtOneMinusAlphasCumprod[t];
    const out = new Float32Array(x0.length);
    for (let i = 0; i < x0.length; i++) {
      out[i] = sa * x0[i] + so * noise[i];
    }
    return out;
  }

  /**
   * Single reverse step given predicted noise ε_θ
   * μ = (1/√α_t)(x_t - (β_t/√(1-ᾱ_t)) ε)
   */
  step(modelOutput, t, xt, deterministic = false, randn = null) {
    const alphaT = this.alphas[t];
    const alphaBarT = this.alphasCumprod[t];
    const betaT = this.betas[t];
    const coeff1 = 1 / Math.sqrt(alphaT);
    const coeff2 = betaT / Math.sqrt(1 - alphaBarT);
    const out = new Float32Array(xt.length);
    for (let i = 0; i < xt.length; i++) {
      const predMean = coeff1 * (xt[i] - coeff2 * modelOutput[i]);
      if (t === 0 || deterministic) {
        out[i] = predMean;
      } else {
        const std = Math.sqrt(this.posteriorVariance[t]);
        const n = randn ? randn[i] : 0;
        out[i] = predMean + std * n;
      }
    }
    return out;
  }

  /** DDIM step (η=0 deterministic by default) */
  ddimStep(modelOutput, t, tPrev, xt, eta = 0) {
    const alphaBarT = this.alphasCumprod[t];
    const alphaBarPrev = tPrev >= 0 ? this.alphasCumprod[tPrev] : 1;
    const sqrtOneMinus = Math.sqrt(1 - alphaBarT);
    const predX0 = new Float32Array(xt.length);
    const dir = new Float32Array(xt.length);
    const out = new Float32Array(xt.length);
    const sigma =
      eta *
      Math.sqrt((1 - alphaBarPrev) / (1 - alphaBarT + 1e-12)) *
      Math.sqrt(1 - alphaBarT / (alphaBarPrev + 1e-12));

    for (let i = 0; i < xt.length; i++) {
      predX0[i] = (xt[i] - sqrtOneMinus * modelOutput[i]) / Math.sqrt(alphaBarT);
      dir[i] = Math.sqrt(Math.max(0, 1 - alphaBarPrev - sigma * sigma)) * modelOutput[i];
      out[i] = Math.sqrt(alphaBarPrev) * predX0[i] + dir[i];
    }
    return out;
  }

  metricsAt(t) {
    const ab = this.alphasCumprod[t];
    return {
      beta: this.betas[t],
      alpha: this.alphas[t],
      alphaBar: ab,
      signalRetention: ab,
      noiseContribution: 1 - ab,
      snr: this.snr[t],
      snrDb: 10 * Math.log10(Math.max(this.snr[t], 1e-12)),
    };
  }

  series() {
    const T = this.numTimesteps;
    const timesteps = [];
    const betas = [];
    const alphas = [];
    const alphasCumprod = [];
    const signal = [];
    const noise = [];
    const snrDb = [];
    for (let i = 0; i < T; i++) {
      timesteps.push(i);
      betas.push(this.betas[i]);
      alphas.push(this.alphas[i]);
      alphasCumprod.push(this.alphasCumprod[i]);
      signal.push(this.alphasCumprod[i]);
      noise.push(1 - this.alphasCumprod[i]);
      snrDb.push(10 * Math.log10(Math.max(this.snr[i], 1e-12)));
    }
    return { timesteps, betas, alphas, alphasCumprod, signal, noise, snrDb, scheduleType: this.scheduleType, totalTimesteps: T };
  }
}
