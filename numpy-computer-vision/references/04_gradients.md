# 04 — Directional Gradients (Sobel, Prewitt, Scharr) and Edge Detection

This is the section the notebooks skipped. Gradients tell you *how fast the intensity is changing and in what direction* — the foundation of edge detection, feature descriptors (SIFT, HOG), and optical flow.

## The naming trap (read this first)

`sobel_x` computes `∂I/∂x` — the derivative **along** the x-axis. Pixels where intensity changes quickly as you move horizontally are places where a **vertical edge** lives.

| Kernel | Responds to | Highlights |
|---|---|---|
| `sobel_x` (∂/∂x) | horizontal change | **vertical** edges |
| `sobel_y` (∂/∂y) | vertical change | **horizontal** edges |

Always say "X gradient" rather than "X-direction edges" to avoid confusion.

## The three classical operators

### Sobel (standard, weighted by distance)

```python
sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float32)

sobel_y = np.array([[-1, -2, -1],
                    [ 0,  0,  0],
                    [ 1,  2,  1]], dtype=np.float32)
```

Center row/column has weight 2 (closer neighbors count more). Decent noise tolerance, rotationally OK.

### Prewitt (simplest, uniform weights)

```python
prewitt_x = np.array([[-1, 0, 1],
                      [-1, 0, 1],
                      [-1, 0, 1]], dtype=np.float32)

prewitt_y = np.array([[-1, -1, -1],
                      [ 0,  0,  0],
                      [ 1,  1,  1]], dtype=np.float32)
```

Fast to compute mentally, but worse at suppressing noise than Sobel. Rarely preferred in practice.

### Scharr (most rotationally symmetric)

```python
scharr_x = np.array([[ -3, 0,  3],
                     [-10, 0, 10],
                     [ -3, 0,  3]], dtype=np.float32)

scharr_y = np.array([[ -3, -10,  -3],
                     [  0,   0,   0],
                     [  3,  10,   3]], dtype=np.float32)
```

Designed to minimize angular error. If you care about *orientation* accuracy (e.g., for matching or HOG), prefer Scharr.

## Applying them

```python
from scipy.ndimage import convolve
gray = np.mean(img, axis=2).astype(np.float32)
# Optional but recommended: denoise first
from scipy.ndimage import gaussian_filter
gray = gaussian_filter(gray, sigma=1.0)

Gx = convolve(gray, sobel_x)
Gy = convolve(gray, sobel_y)
```

SciPy also has a built-in `scipy.ndimage.sobel` that avoids writing the kernel yourself:

```python
from scipy.ndimage import sobel
Gx = sobel(gray, axis=1)    # axis=1 is x (columns)
Gy = sobel(gray, axis=0)    # axis=0 is y (rows)
```

Note: SciPy's convention is `axis=1` for horizontal derivative. Sanity-check with a test image containing a known vertical edge.

## Gradient magnitude and orientation

```python
magnitude = np.sqrt(Gx**2 + Gy**2)          # correct
# magnitude ≈ np.abs(Gx) + np.abs(Gy)       # L1 approximation, faster, less round

orientation = np.arctan2(Gy, Gx)            # radians in [-π, π]
orientation_deg = np.degrees(orientation)   # in [-180, 180]
```

**Always use `arctan2`, never `arctan(Gy/Gx)`** — `arctan` loses the quadrant and blows up when `Gx = 0`.

## Visualizing orientation

Map orientation to hue (direction) and magnitude to value (strength):

```python
import cv2
# Normalize magnitude to [0, 1]
mag_norm = magnitude / (magnitude.max() + 1e-9)
# Hue in 0-179 (OpenCV convention), orientation mapped from [-π, π] → [0, 180)
hue = ((orientation + np.pi) / (2*np.pi) * 180).astype(np.uint8)
hsv = np.stack([hue,
                np.full_like(hue, 255),
                (mag_norm * 255).astype(np.uint8)], axis=-1)
rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
```

Result: each edge pixel is colored by the direction of its gradient, brightness by how strong it is.

## Thresholding the magnitude (basic edge detection)

```python
edges = magnitude > (0.1 * magnitude.max())
```

Use a ratio of the max, or a fixed fraction of the image's dynamic range, so it works across images of different contrast.

## Non-maximum suppression (NMS) — the Canny step

The threshold above gives edges that are several pixels thick. Real edge detection thins them to single-pixel ridges:

1. For each pixel, find the gradient direction.
2. Look at the two neighbors along that direction.
3. Keep the pixel only if it's a local maximum of magnitude along that direction; otherwise zero it.

This is what **Canny** does, plus hysteresis thresholding (two thresholds: a high one marks definite edges, a low one marks candidates, candidates are kept only if connected to a definite edge).

Reimplementing Canny from scratch is a good exercise but fiddly. In practice use:

```python
import cv2
gray8 = (gray * 255).astype(np.uint8) if gray.max() <= 1 else gray.astype(np.uint8)
edges = cv2.Canny(gray8, threshold1=100, threshold2=200)
```

Tuning tip: start with `threshold1 ≈ 0.5 * threshold2`.

## Higher-order: Laplacian of Gaussian (LoG) and Difference of Gaussians (DoG)

For blob detection or scale-space features:

```python
from scipy.ndimage import gaussian_laplace, gaussian_filter
log = gaussian_laplace(gray, sigma=2.0)

# DoG — cheap approximation of LoG
g1 = gaussian_filter(gray, sigma=1.0)
g2 = gaussian_filter(gray, sigma=1.6)
dog = g1 - g2
```

LoG zero-crossings are edges; LoG extrema are blobs (used in SIFT).

## HOG (Histogram of Oriented Gradients) in 20 lines

Bucket gradient orientations into a histogram per small cell — this is the core of pre-CNN pedestrian detection:

```python
def hog_cell(mag_cell, ori_cell, nbins=9):
    # ori in [-π, π] → [0, π) (undirected edges)
    ori = ori_cell % np.pi
    bin_w = np.pi / nbins
    bins = (ori / bin_w).astype(int).clip(0, nbins-1)
    hist = np.zeros(nbins)
    for b in range(nbins):
        hist[b] = mag_cell[bins == b].sum()
    return hist
```

Typical HOG: 8×8 cells, 9 orientation bins, block normalization across 2×2 cells.
