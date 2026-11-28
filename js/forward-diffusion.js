/**
 * Forward Diffusion Lab — interactive q(x_t | x_0)
 */
import { DDPMScheduler } from './scheduler.js';
import { SeededRNG, gaussianNoise, cloneNoise } from './noise.js';

export class ForwardDiffusionLab {
  constructor(scheduler = null) {
    this.scheduler = scheduler || new DDPMScheduler(50, 'linear');
    this.x0 = null; // Float32Array normalized [-1,1]
    this.noise = null;
    this.H = 16;
    this.W = 16;
    this.seed = 42;
  }

  /**
   * Set clean image from 0-1 grid (16x16 nested arrays or flat)
   */
  setImage(img01, seed = 42) {
    this.seed = seed;
    const flat = flatten01(img01);
    this.H = Math.sqrt(flat.length) | 0;
    this.W = this.H;
    // Normalize to [-1, 1] as in training
    this.x0 = new Float32Array(flat.length);
    for (let i = 0; i < flat.length; i++) {
      this.x0[i] = flat[i] * 2 - 1;
    }
    const rng = new SeededRNG(seed);
    this.noise = rng.gaussianArray(flat.length);
  }

  setSchedule(type) {
    this.scheduler.setSchedule(type);
  }

  /**
   * Compute x_t for given timestep, reusing stored noise.
   */
  atTimestep(t) {
    if (!this.x0 || !this.noise) throw new Error('No image set');
    t = Math.max(0, Math.min(this.scheduler.numTimesteps - 1, t | 0));
    const xt = this.scheduler.addNoise(this.x0, t, this.noise);
    const m = this.scheduler.metricsAt(t);
    return {
      xt,
      noise: this.noise,
      x0: this.x0,
      metrics: m,
      t,
    };
  }

  /** Full trajectory of flat images (for animation) */
  trajectory() {
    const frames = [];
    for (let t = 0; t < this.scheduler.numTimesteps; t++) {
      frames.push(this.atTimestep(t));
    }
    return frames;
  }
}

function flatten01(img) {
  if (img instanceof Float32Array) return img;
  if (Array.isArray(img[0])) {
    const out = new Float32Array(img.length * img[0].length);
    let k = 0;
    for (let i = 0; i < img.length; i++) {
      for (let j = 0; j < img[i].length; j++) out[k++] = img[i][j];
    }
    return out;
  }
  return Float32Array.from(img);
}

export { flatten01 };
