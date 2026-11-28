---
title: Diffusion Studio AI
emoji: 🌀
colorFrom: green
colorTo: purple
sdk: static
pinned: false
license: mit
---

# Diffusion Studio AI

**Interactive Diffusion Models & Generative AI Industry Applications**

A 100% browser-based educational platform that demonstrates how diffusion models progressively transform random noise into structured images through forward diffusion, reverse denoising, noise scheduling, and conditional generation.

## Features

- **Forward Diffusion Lab** — digit presets, linear/cosine schedules, timestep scrubbing, animation, live β/α/ᾱ/SNR metrics
- **Reverse Generation Studio** — DDPM & DDIM, classifier-free guidance, seed control, trajectory view
- **Scheduler Explorer** — interactive charts for β, ᾱ, SNR, signal vs noise
- **Image Variation Studio** — noise-to-timestep then denoise
- **Industry Applications** — healthcare MRI-style denoising, gaming textures, fashion silhouettes, molecular coordinates (all labeled educational simulations)
- **Learning Center** — concise DDPM / U-Net / CFG notes
- **In-browser mathematical tests**

## Technology

- HTML5, CSS3, Vanilla JS (ES modules)
- Canvas API visualizations
- Optional **ONNX Runtime Web** for the original Time-Conditioned U-Net (16×16, 50 steps, class-conditional)
- No backend, no API keys, no tracking

## Model status

The repository includes `models/diffusion_unet.onnx`, exported from the reference PyTorch checkpoint and numerically verified (max abs error ≈ 2×10⁻⁶). When the browser loads the session successfully, reverse sampling is true neural inference. Otherwise the UI switches to an **educational simulation** and labels outputs clearly.

## Local use

Open `index.html` via any static server (or GitHub Pages / HF Space). For modules and ONNX, a local static server is recommended:

```bash
# Python
python -m http.server 8080

# Node
npx serve .
```

Then visit `http://localhost:8080`.

## Tests

Open `tests/index.html` or use the **Testing & About** section in the app.

## Documentation

- [Architecture](docs/architecture.md)
- [Mathematical foundations](docs/mathematical-foundations.md)
- [Model conversion](docs/model-conversion.md)
- [Verification report](docs/verification-report.md)

## Deploy — Hugging Face Static Space

1. Create a new Space → **Static**
2. Upload this repository contents (ensure `index.html` is at the Space root)
3. README YAML front matter above is already valid for HF

## Deploy — GitHub Pages

1. Push this folder as a repository (or `/docs` / branch)
2. Settings → Pages → Deploy from branch → root
3. Site is ready at `https://<user>.github.io/<repo>/`

## License

MIT — see [LICENSE](LICENSE).

## Honesty

Industry panels and any simulation-mode reverse samples are **not** claimed to be outputs of a domain-trained production model. Medical, fashion, and chemistry demos are teaching illustrations only.
