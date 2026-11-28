# Architecture — Diffusion Studio AI

## Deployment model

- Pure static site: `index.html` at repository root.
- No Python, Node, or server runtime at serve time.
- Assets use relative paths only.
- Target hosts: GitHub Pages, Hugging Face Static Spaces, local `file://` or any static file server.

## Modules

| File | Role |
|------|------|
| `js/scheduler.js` | Linear / cosine β schedules, ᾱ, SNR, forward `addNoise`, DDPM & DDIM steps |
| `js/noise.js` | Seeded Mulberry32 RNG + Box–Muller Gaussian noise |
| `js/forward-diffusion.js` | Forward lab state (fixed noise trajectory) |
| `js/reverse-diffusion.js` | ONNX U-Net sampling + educational fallback |
| `js/canvas-renderer.js` | Tensor → canvas, charts |
| `js/industry-cases.js` | Four educational domain demos |
| `js/validation.js` | Property-based math checks |
| `js/app.js` | UI controller |
| `models/diffusion_unet.onnx` | Exported Time-Conditioned U-Net |

## Model

- Input: `[B,1,16,16]` noisy image, timestep `t`, class `y` (0–9 or 10 = null).
- Output: predicted noise ε̂.
- Verified vs PyTorch: max abs error ≈ 2×10⁻⁶ on sample inputs.
- Browser runtime: ONNX Runtime Web (WASM). Falls back to labeled simulation if load fails.

## Security

- No `eval`, no remote model training, no user-data upload, no API keys.
