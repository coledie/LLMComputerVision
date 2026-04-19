# 06 — Resizing: Aliasing, Anti-Alias Blur, Interpolation

## The naive way (and why it's often wrong)

```python
half = img[::2, ::2]        # fast, integer factor, no math
half = img[np.arange(0, H, 2)][:, np.arange(0, W, 2)]   # same thing
```

This is **nearest-neighbor decimation with no prefilter**. On images with high-frequency content (thin lines, text, textures), it produces moiré patterns and jagged edges. The strided pixels alias — high frequencies fold back into low frequencies.

## The right way: low-pass before downsampling

Nyquist says: to sample at half resolution safely, first remove any frequency content above the new Nyquist limit. In practice, blur a bit, then sample.

```python
from scipy.ndimage import gaussian_filter
blurred = gaussian_filter(img.astype(float), sigma=1.0)
half = blurred[::2, ::2].astype(img.dtype)
```

Rule of thumb: `sigma ≈ factor / 2` where `factor` is the downsample ratio.

## Better: use a real resize

```python
import cv2
# Downsample — INTER_AREA is the best default for shrinking
small = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

# Upsample — INTER_CUBIC (smooth) or INTER_LANCZOS4 (sharper)
big = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

# Nearest neighbor — preserves hard edges (pixel art, label maps)
big_nn = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)
```

| Interpolation | Use for |
|---|---|
| `INTER_NEAREST` | segmentation masks, pixel art, any integer label image |
| `INTER_AREA` | shrinking natural images |
| `INTER_LINEAR` | fast, default for most general use |
| `INTER_CUBIC` | enlarging natural images (smooth) |
| `INTER_LANCZOS4` | enlarging when sharpness matters (photo upscaling) |

**Never use bilinear/cubic on a label image** — you'll get fractional class IDs that don't mean anything.

## Upsampling: nearest vs. bilinear vs. bicubic

- **Nearest:** each source pixel becomes a block of output pixels. Hard, pixelated look. Correct for categorical data.
- **Bilinear:** weighted average of 4 nearest source pixels. Smooth but slightly blurry.
- **Bicubic:** weighted average of 16 nearest source pixels with a cubic kernel. Smoother than bilinear, sometimes introduces overshoot/halo.
- **Lanczos:** sinc-based, preserves sharpness well. More expensive.

## Pyramid (multi-scale) representation

Repeatedly blur-and-halve to get a Gaussian pyramid (used for scale-space search, coarse-to-fine matching):

```python
def gaussian_pyramid(img, levels=4):
    out = [img]
    for _ in range(levels - 1):
        out.append(cv2.pyrDown(out[-1]))
    return out
```

`cv2.pyrDown` = blur with a 5×5 Gaussian-ish kernel then take every other pixel. `cv2.pyrUp` does the inverse (upsample + blur).

## One-liner sanity check

If you just want "shrink this image, don't alias, don't overthink":

```python
cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
```

If you want "enlarge this image, look good":

```python
cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
```
