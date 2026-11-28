/**
 * Educational Industry Application Demonstrations
 * All are illustrative simulations — not production clinical / scientific systems.
 */
import { DDPMScheduler } from './scheduler.js';
import { SeededRNG } from './noise.js';
import { gaussianNoise } from './noise.js';

const scheduler = new DDPMScheduler(50, 'linear');

function makeGrid(H, W, fn) {
  const out = new Float32Array(H * W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      out[y * W + x] = fn(x, y, H, W);
    }
  }
  return out;
}

/** Synthetic MRI-like elliptical structure */
export function healthcareMRI(noiseLevel = 0.4, seed = 7) {
  const H = 64, W = 64;
  const clean = makeGrid(H, W, (x, y, h, w) => {
    const cx = w / 2, cy = h / 2;
    const dx = (x - cx) / (w * 0.35);
    const dy = (y - cy) / (h * 0.42);
    const r = dx * dx + dy * dy;
    let v = Math.exp(-r * 1.8);
    // rings
    v += 0.25 * Math.exp(-Math.pow(Math.sqrt(r) - 0.7, 2) * 20);
    v += 0.15 * Math.exp(-Math.pow(Math.sqrt(r) - 0.4, 2) * 30);
    // slight asymmetry
    if (x > cx && y < cy) v *= 0.92;
    return Math.min(1, v);
  });
  const rng = new SeededRNG(seed);
  const noise = rng.gaussianArray(H * W);
  const noisy = new Float32Array(H * W);
  const t = Math.min(49, Math.floor(noiseLevel * 49));
  const sa = Math.sqrt(scheduler.alphasCumprod[t]);
  const so = Math.sqrt(1 - scheduler.alphasCumprod[t]);
  for (let i = 0; i < H * W; i++) {
    const x0 = clean[i] * 2 - 1;
    noisy[i] = (sa * x0 + so * noise[i] + 1) / 2;
  }
  // Educational "denoising": simple Gaussian blur + residual blend toward clean
  const denoised = simpleDenoise(noisy, H, W, 0.55);
  return {
    id: 'healthcare',
    title: 'Healthcare — Synthetic MRI Denoising',
    disclaimer:
      'Educational simulation only. Not a clinically validated medical imaging system. No real patient data is used.',
    clean,
    noisy,
    result: denoised,
    H,
    W,
    noiseLevel,
    metrics: { timestep: t, signalRetention: scheduler.alphasCumprod[t] },
  };
}

/** Procedural cobblestone-like texture */
export function gamingTexture(noiseLevel = 0.35, seed = 11, variant = 'cobblestone') {
  const H = 64, W = 64;
  const rng = new SeededRNG(seed);
  const clean = makeGrid(H, W, (x, y) => {
    // Voronoi-ish cells
    const cx = Math.floor(x / 8) * 8 + 4;
    const cy = Math.floor(y / 8) * 8 + 4;
    const dx = x - cx;
    const dy = y - cy;
    const d = Math.sqrt(dx * dx + dy * dy) / 6;
    let v = 0.55 + 0.35 * Math.cos(d * Math.PI);
    // mortar lines
    if (x % 8 < 1 || y % 8 < 1) v *= 0.45;
    // grain
    v += (rng.next() - 0.5) * 0.08;
    return Math.max(0, Math.min(1, v));
  });
  const noise = rng.gaussianArray(H * W);
  const t = Math.min(49, Math.floor(noiseLevel * 49));
  const sa = Math.sqrt(scheduler.alphasCumprod[t]);
  const so = Math.sqrt(1 - scheduler.alphasCumprod[t]);
  const noisy = new Float32Array(H * W);
  for (let i = 0; i < H * W; i++) {
    const x0 = clean[i] * 2 - 1;
    noisy[i] = (sa * x0 + so * noise[i] + 1) / 2;
  }
  const result = simpleDenoise(noisy, H, W, 0.5);
  return {
    id: 'gaming',
    title: 'Gaming — Procedural Texture Variation',
    disclaimer: 'Educational procedural demonstration. Not a production texture synthesis pipeline.',
    clean,
    noisy,
    result,
    H,
    W,
    noiseLevel,
    variant,
  };
}

/** Fashion product silhouette variation */
export function fashionEcommerce(noiseLevel = 0.3, seed = 21) {
  const H = 64, W = 48;
  const clean = makeGrid(H, W, (x, y, h, w) => {
    // Dress / garment silhouette
    const cx = w / 2;
    // neckline
    if (y < 8) {
      const nx = Math.abs(x - cx);
      return nx < 6 && nx > 2 ? 0.9 : 0;
    }
    // bodice
    if (y < 28) {
      const half = 10 + (y - 8) * 0.15;
      return Math.abs(x - cx) < half ? 0.85 + 0.1 * Math.sin(y * 0.3) : 0;
    }
    // skirt flare
    const half = 12 + (y - 28) * 0.35;
    if (Math.abs(x - cx) < half && y < 58) return 0.8 - (y - 28) * 0.004;
    return 0;
  });
  const rng = new SeededRNG(seed);
  const noise = rng.gaussianArray(H * W);
  const t = Math.min(49, Math.floor(noiseLevel * 49));
  const sa = Math.sqrt(scheduler.alphasCumprod[t]);
  const so = Math.sqrt(1 - scheduler.alphasCumprod[t]);
  const noisy = new Float32Array(H * W);
  for (let i = 0; i < H * W; i++) {
    const x0 = clean[i] * 2 - 1;
    noisy[i] = (sa * x0 + so * noise[i] + 1) / 2;
  }
  const result = simpleDenoise(noisy, H, W, 0.6);
  return {
    id: 'fashion',
    title: 'Fashion E-Commerce — Design Variation',
    disclaimer:
      'Educational product-silhouette demonstration. Not real-world product generation from a trained fashion model.',
    clean,
    noisy,
    result,
    H,
    W,
    noiseLevel,
  };
}

/** Molecular coordinate diffusion illustration */
export function drugDiscovery(noiseLevel = 0.45, seed = 33) {
  const H = 64, W = 64;
  // Simple planar molecule: hexagon + attachments
  const atoms = [
    [32, 20],
    [44, 28],
    [44, 40],
    [32, 48],
    [20, 40],
    [20, 28],
    [32, 12],
    [52, 24],
  ];
  const bonds = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
    [5, 0],
    [0, 6],
    [1, 7],
  ];
  const clean = makeGrid(H, W, () => 0.05);
  // draw bonds
  for (const [a, b] of bonds) {
    const [x0, y0] = atoms[a];
    const [x1, y1] = atoms[b];
    const steps = 40;
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const x = Math.round(x0 + (x1 - x0) * t);
      const y = Math.round(y0 + (y1 - y0) * t);
      if (x >= 0 && x < W && y >= 0 && y < H) clean[y * W + x] = 0.7;
    }
  }
  // atoms
  for (const [ax, ay] of atoms) {
    for (let dy = -2; dy <= 2; dy++) {
      for (let dx = -2; dx <= 2; dx++) {
        if (dx * dx + dy * dy <= 5) {
          const x = ax + dx, y = ay + dy;
          if (x >= 0 && x < W && y >= 0 && y < H) clean[y * W + x] = 1;
        }
      }
    }
  }
  const rng = new SeededRNG(seed);
  const noise = rng.gaussianArray(H * W);
  const t = Math.min(49, Math.floor(noiseLevel * 49));
  const sa = Math.sqrt(scheduler.alphasCumprod[t]);
  const so = Math.sqrt(1 - scheduler.alphasCumprod[t]);
  const noisy = new Float32Array(H * W);
  for (let i = 0; i < H * W; i++) {
    const x0 = clean[i] * 2 - 1;
    noisy[i] = (sa * x0 + so * noise[i] + 1) / 2;
  }
  const result = simpleDenoise(noisy, H, W, 0.55);
  return {
    id: 'drug',
    title: 'Drug Discovery — Molecular Coordinate Diffusion',
    disclaimer:
      'Educational illustration of coordinate noise and recovery. Not a molecular docking engine, not scientifically validated, and no RMSD/energy metrics are claimed.',
    clean,
    noisy,
    result,
    H,
    W,
    noiseLevel,
    atomCount: atoms.length,
  };
}

function simpleDenoise(img, H, W, blend = 0.5) {
  // 3x3 box blur then blend
  const out = new Float32Array(H * W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let s = 0, c = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const yy = Math.min(H - 1, Math.max(0, y + dy));
          const xx = Math.min(W - 1, Math.max(0, x + dx));
          s += img[yy * W + xx];
          c++;
        }
      }
      const blurred = s / c;
      out[y * W + x] = img[y * W + x] * (1 - blend) + blurred * blend;
    }
  }
  return out;
}

export const INDUSTRY_CASES = {
  healthcare: healthcareMRI,
  gaming: gamingTexture,
  fashion: fashionEcommerce,
  drug: drugDiscovery,
};
