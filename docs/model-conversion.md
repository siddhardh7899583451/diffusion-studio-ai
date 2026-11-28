# Model Conversion Report

## Source

- Checkpoint: original `data/diffusion_weights.pth`
- Architecture: `TimeConditionedUNet` (in=1, out=1, base=32, time_emb=64, classes=10+1)
- Parameters: 1,136,545

## Export

- Tooling: PyTorch ONNX exporter, packed as a single file (no external data)
- Artifact: `models/diffusion_unet.onnx` (~4.4 MB)

## Numerical verification (CPU ONNX Runtime vs PyTorch)

| Metric | Value |
|--------|-------|
| Trials | 5 random (x, t, y) |
| Overall max abs error | ≈ 1.91×10⁻⁶ |
| Output shape | [1,1,16,16] |

## Browser runtime

- ONNX Runtime Web **1.20.1** (CDN)
- Model loaded via `fetch` → `ArrayBuffer` (more reliable than URL create)
- `ort.env.wasm.numThreads = 1` for compatibility
- WASM execution provider

## Honesty policy

Outputs are labeled **Neural network (ONNX)** only when the session is active. Otherwise **Educational simulation**.
