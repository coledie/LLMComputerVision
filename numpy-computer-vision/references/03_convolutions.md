# 03 — Convolutions and Filters

## What a convolution actually does

For each output pixel, place the kernel's center on the corresponding input pixel, multiply kernel values by the pixels underneath, and sum. The output at `(i, j)` is:

```
out[i,j] = sum over (u,v):  kernel[u,v] * img[i+u-k, j+v-k]
```

where `k = kernel_size // 2`. Stride 1, same-size padding (SciPy default is reflect).

## SciPy API

```python
from scipy.ndimage import convolve

# Grayscale
blurred_gray = convolve(gray, kernel)

# Color image, 2D kernel applied per channel: easiest is to stack the kernel into (1, H, W)
# so it broadcasts over the channel axis.
blurred_color = convolve(img.astype(float), kernel[None, :, :])

# Or just do each channel separately
blurred_color = np.stack([convolve(img[:,:,c].astype(float), kernel) for c in range(3)], axis=-1)
```

**Pre-flight checklist:**
1. `img` in float, normalized to `[0, 1]`.
2. Kernel's sum documents its purpose:
   - Sum ≈ 1.0 → brightness-preserving (blur, smooth).
   - Sum = 0.0 → zero-mean (edge/gradient, high-pass).
   - Sum > 1 → sharpening (boosts energy).
3. Odd kernel sizes (3×3, 5×5, 7×7) so there's a well-defined center.

## Canonical kernels

### Box blur (3×3)
```python
kernel = np.ones((3, 3)) / 9.0
```
Every pixel averaged equally with its 8 neighbors. Cheap; produces boxy-looking blur.

### Gaussian blur (3×3, σ ≈ 1)
```python
kernel = np.array([[1, 2, 1],
                   [2, 4, 2],
                   [1, 2, 1]]) / 16.0
```
Weighted by a 2D Gaussian — natural, isotropic blur. Preferred over box blur for almost everything.

General Gaussian:
```python
def gaussian_kernel(size=5, sigma=1.0):
    ax = np.arange(-(size//2), size//2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2*sigma**2))
    return k / k.sum()
```

### Sharpen
```python
kernel = np.array([[ 0, -1,  0],
                   [-1,  5, -1],
                   [ 0, -1,  0]])
```
Enhances high-frequency content (= edges). Sum is 1 (brightness preserved) but center has extra energy.

### Unsharp mask (softer sharpen)
```python
blurred = convolve(img, gaussian_kernel(5, 1.0))
sharpened = img + (img - blurred) * amount   # amount ~ 0.5 to 2.0
```

### Laplacian (edge detector, isotropic)
```python
kernel = np.array([[-1, -1, -1],
                   [-1,  8, -1],
                   [-1, -1, -1]])
```
Second derivative. Responds to any intensity change regardless of direction. Sum = 0. For directional edges, use Sobel/Prewitt/Scharr — see `04_gradients.md`.

### Emboss
```python
kernel = np.array([[-2, -1, 0],
                   [-1,  1, 1],
                   [ 0,  1, 2]])
```
Looks like stone engraving. Asymmetric kernel → directional shadow effect.

## Generic (non-linear) filters

`scipy.ndimage.generic_filter` is convolution's big brother: instead of a weighted sum, you pass a Python function that reduces the window however you want. Great for:

- **Median filter** (salt-and-pepper denoising): `generic_filter(gray, np.median, size=3)` — also available faster as `scipy.ndimage.median_filter`.
- **Local max / min / range**: `generic_filter(gray, np.max, size=3)` → morphological dilation.
- **Cellular automata / Wolfram rules**: use a callable that interprets the window as a bitstring and looks up the next state.

```python
from scipy.ndimage import generic_filter
def custom(window):
    # window is a flat 1D array of the neighborhood values
    return np.median(window)   # or anything
out = generic_filter(gray, custom, size=3)
```

Slow compared to a `convolve` because the function is called in Python for every pixel. Prefer vectorized ops when possible.

## Border handling

SciPy modes: `'reflect'` (default), `'constant'` (pad with `cval`), `'nearest'`, `'wrap'`, `'mirror'`. Pick `'reflect'` for most images — it minimizes boundary artifacts.

## Separable kernels (performance win)

Gaussian and box kernels are **separable**: a 2D convolution can be split into two 1D convolutions (one horizontal, one vertical), saving a ton of time on big kernels.

```python
from scipy.ndimage import convolve1d
def gaussian_1d(size=5, sigma=1.0):
    ax = np.arange(-(size//2), size//2 + 1)
    k = np.exp(-ax**2 / (2*sigma**2))
    return k / k.sum()

k1 = gaussian_1d(11, 2.0)
tmp = convolve1d(gray, k1, axis=0)
out = convolve1d(tmp, k1, axis=1)
```

For a `s × s` kernel this goes from `O(s²)` to `O(2s)` per pixel.
