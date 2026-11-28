# Verification Report — Diffusion Studio AI (Audit Pass)

Date: 2026-11-28

## PASS 1 — Application structure

| Requirement | Status | Evidence |
|-------------|--------|----------|
| Static architecture | PASS | HTML/CSS/JS only; no Python/Node server entry |
| `index.html` at root | PASS | Present at package root |
| Relative asset paths | PASS | `css/`, `js/`, `models/`, `assets/` relative only |
| Forward diffusion UI | PASS | Playwright: metrics, slider, schedule, animate/pause/reset |
| Reverse generation UI | PASS | Playwright: ONNX path, trajectory 11 frames |
| Scheduler explorer | PASS | Playwright: charts visible, rebuild works |
| Image variation | PASS | Playwright: `mode=onnx` |
| Healthcare demo | PASS | Playwright: title + educational disclaimer |
| Gaming demo | PASS | Playwright: tab switch |
| Fashion demo | PASS | Playwright: tab switch |
| Drug discovery demo | PASS | Playwright: tab switch |
| Theme toggle | PASS | Playwright: dark/light |
| In-app math tests | PASS | Playwright: **10/10 passed** |
| No page errors (happy path) | PASS | Playwright console filter |

## PASS 2 — Mathematics

| Check | Status | Evidence |
|-------|--------|----------|
| Linear β ∈ (0,1) | PASS | Node `validation.js` + independent Python |
| Cosine β ∈ (0,1) | PASS | Same |
| α = 1 − β | PASS | Same |
| ᾱ non-increasing | PASS | Same |
| ᾱ ∈ (0,1] | PASS | Same |
| Forward identity equation | PASS | max float error ≈ 1e-7 (JS) |
| Signal + noise = 1 | PASS | Same |
| SNR decreases | PASS | Same |
| DDPM step t=0 finite | PASS | Same |
| DDIM step finite | PASS | Independent Python + Node |
| CFG formula | PASS | Independent Python |

Cross-check (linear, T=50): ᾱ₀ ≈ 0.9999, ᾱ₄₉ ≈ 0.60295 (JS Float32 matches Python reference within 1e-7).

## PASS 3 — Model

| Check | Status | Evidence |
|-------|--------|----------|
| Checkpoint loads in PyTorch | PASS | Original `diffusion_weights.pth` |
| Architecture match | PASS | TimeConditionedUNet 1×16×16, base 32, time 64, classes 10+1 |
| ONNX export | PASS | `models/diffusion_unet.onnx` ~4.4 MB single file |
| PyTorch vs ONNX numerical | PASS | 5 random trials, overall max abs **1.91e-6** |
| Browser ORT load | PASS | ort 1.20.1, ArrayBuffer, `numThreads=1` |
| Browser inference | PASS | Playwright: badge “Trained U-Net (ONNX) active”, reverse mode “Neural network (ONNX)” |

## Issues found and corrected during audit

1. **CRITICAL:** `initReverse()` recreated `ReverseDiffusionStudio`, discarding the ONNX session loaded in `boot()`. **Fixed:** reuse existing instance.
2. **CRITICAL:** ONNX Runtime Web **1.17.1** failed session create in headless Chromium (opaque numeric throw). **Fixed:** upgrade to **1.20.1**, load model via `fetch` → `ArrayBuffer`, set `ort.env.wasm.numThreads = 1`.
3. Error logging improved to surface `e.message` when present.

## Known limitations

- Requires a static HTTP server (or GitHub Pages / HF Space). Opening as raw `file://` may block ES modules and model fetch.
- ONNX WASM inference is slower on low-end devices (~tens of seconds for 50 steps).
- Digit presets are synthetic 16×16 silhouettes (not sklearn MNIST digits).
- Industry modules remain **educational procedural simulations**, never claimed as domain-trained models.
- Empty `workers/` directory reserved for future off-main-thread inference; current inference runs on the main async path with UI progress updates.

## Static deployment

| Target | Status |
|--------|--------|
| Hugging Face Static Space | PASS | README YAML `sdk: static`; root `index.html` |
| GitHub Pages | PASS | Relative paths; no server routes |

## Summary counts

- Structure / UI browser checks: **14/14** (modules) + **5/5** (ONNX reverse/variation)
- Math property tests: **10/10** in-app; independent Python suite PASS
- Model numerical: **PASS** (≤ 2e-6)
