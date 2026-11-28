/**
 * Canvas helpers for rendering 16×16 diffusion tensors
 */
export function tensorToImageData(flat, H, W, { min = null, max = null, colormap = 'gray' } = {}) {
  // Assume flat is in roughly [-1,1] or [0,1]
  let lo = min, hi = max;
  if (lo == null || hi == null) {
    lo = Infinity; hi = -Infinity;
    for (let i = 0; i < flat.length; i++) {
      if (flat[i] < lo) lo = flat[i];
      if (flat[i] > hi) hi = flat[i];
    }
    if (hi - lo < 1e-8) { lo = -1; hi = 1; }
  }
  const img = new ImageData(W, H);
  for (let i = 0; i < H * W; i++) {
    let v = (flat[i] - lo) / (hi - lo);
    v = Math.max(0, Math.min(1, v));
    let r, g, b;
    if (colormap === 'viridis') {
      // Approximate viridis
      r = Math.floor(255 * Math.min(1, Math.max(0, 0.28 + 0.9 * v - 0.5 * (v - 0.5) ** 2)));
      g = Math.floor(255 * Math.min(1, 0.1 + 1.2 * v - 0.6 * v * v));
      b = Math.floor(255 * Math.min(1, 0.4 + 0.3 * Math.sin(v * Math.PI)));
    } else {
      const c = Math.floor(v * 255);
      r = g = b = c;
    }
    const p = i * 4;
    img.data[p] = r;
    img.data[p + 1] = g;
    img.data[p + 2] = b;
    img.data[p + 3] = 255;
  }
  return img;
}

export function drawTensor(canvas, flat, H = 16, W = 16, opts = {}) {
  const ctx = canvas.getContext('2d');
  const scale = opts.scale || Math.floor(Math.min(canvas.width, canvas.height) / Math.max(H, W));
  const off = document.createElement('canvas');
  off.width = W;
  off.height = H;
  const octx = off.getContext('2d');
  octx.putImageData(tensorToImageData(flat, H, W, opts), 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const dw = W * scale;
  const dh = H * scale;
  const ox = (canvas.width - dw) / 2;
  const oy = (canvas.height - dh) / 2;
  ctx.drawImage(off, ox, oy, dw, dh);
  return { scale, ox, oy };
}

export function clearCanvas(canvas, color = '#0f1419') {
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}

/** Simple line chart on canvas */
export function drawChart(canvas, seriesList, opts = {}) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;
  const pad = opts.pad || { t: 24, r: 16, b: 36, l: 48 };
  ctx.fillStyle = opts.bg || '#0f1419';
  ctx.fillRect(0, 0, W, H);

  let yMin = Infinity, yMax = -Infinity;
  for (const s of seriesList) {
    for (const v of s.data) {
      if (v < yMin) yMin = v;
      if (v > yMax) yMax = v;
    }
  }
  if (!isFinite(yMin)) { yMin = 0; yMax = 1; }
  if (yMax - yMin < 1e-9) { yMin -= 0.1; yMax += 0.1; }
  // pad range
  const yr = yMax - yMin;
  yMin -= yr * 0.05;
  yMax += yr * 0.05;

  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  const n = seriesList[0]?.data.length || 1;

  // grid
  ctx.strokeStyle = 'rgba(148,163,184,0.15)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + (ph * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(W - pad.r, y);
    ctx.stroke();
    const val = yMax - ((yMax - yMin) * i) / 4;
    ctx.fillStyle = '#94a3b8';
    ctx.font = '11px system-ui';
    ctx.textAlign = 'right';
    ctx.fillText(val.toFixed(3), pad.l - 6, y + 3);
  }

  // series
  for (const s of seriesList) {
    ctx.strokeStyle = s.color || '#10b981';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < s.data.length; i++) {
      const x = pad.l + (pw * i) / Math.max(1, n - 1);
      const y = pad.t + ph * (1 - (s.data[i] - yMin) / (yMax - yMin));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  // legend
  let lx = pad.l;
  ctx.font = '12px system-ui';
  for (const s of seriesList) {
    ctx.fillStyle = s.color || '#10b981';
    ctx.fillRect(lx, 6, 12, 12);
    ctx.fillStyle = '#e2e8f0';
    ctx.textAlign = 'left';
    ctx.fillText(s.label || '', lx + 16, 16);
    lx += ctx.measureText(s.label || '').width + 36;
  }

  // x label
  ctx.fillStyle = '#94a3b8';
  ctx.textAlign = 'center';
  ctx.fillText(opts.xLabel || 'timestep', W / 2, H - 8);
}
