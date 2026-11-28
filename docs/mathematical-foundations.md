# Mathematical Foundations

## Forward process

Given clean data \(x_0\) and noise \(\varepsilon \sim \mathcal{N}(0,I)\):

\[
x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon
\]

where \(\alpha_t = 1-\beta_t\) and \(\bar\alpha_t = \prod_{s=1}^{t}\alpha_s\).

## Linear schedule

\(\beta_t\) linearly interpolates from \(\beta_1\) (default \(10^{-4}\)) to \(\beta_T\) (default \(0.02\)).

## Cosine schedule (Nichol & Dhariwal)

\[
f(t) = \cos^2\left(\frac{t/T + s}{1+s}\cdot\frac{\pi}{2}\right),\quad
\bar\alpha_t = \frac{f(t)}{f(0)},\quad
\beta_t = 1 - \frac{\bar\alpha_t}{\bar\alpha_{t-1}}
\]

with \(s=0.008\), clipped to \((10^{-5}, 0.999)\).

## Reverse DDPM step

With predicted noise \(\varepsilon_\theta\):

\[
\mu_\theta = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\varepsilon_\theta\right)
\]

\[
x_{t-1} = \mu_\theta + \sigma_t z,\quad z\sim\mathcal{N}(0,I)
\]

(at \(t=0\) or deterministic mode, \(z=0\)).

## Classifier-free guidance

\[
\hat\varepsilon = \varepsilon_{\text{uncond}} + s\,(\varepsilon_{\text{cond}} - \varepsilon_{\text{uncond}})
\]

Null class index = 10 in this model.

## SNR

\[
\mathrm{SNR}_t = \frac{\bar\alpha_t}{1-\bar\alpha_t}
\]
