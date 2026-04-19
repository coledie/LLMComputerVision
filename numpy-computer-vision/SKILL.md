---
name: numpy-computer-vision
description: Implements classical, library-light computer vision in NumPy (with SciPy/OpenCV only where it genuinely helps) — loading/displaying images, channel math, masking, thresholding, convolutions, directional gradients (Sobel/Prewitt/Scharr), edge detection (Laplacian/Canny-style), blurring/sharpening, morphology, downsampling/upsampling, and K-means segmentation. Use this skill whenever the user asks for image manipulation or "CV from scratch" or "without OpenCV," for edge/gradient/Sobel/Prewitt/Scharr detection, for blurring/sharpening/thresholding/binarizing/inverting/masking/color-swapping images, for segmenting or posterizing an image with K-means, for explaining what a kernel or convolution does to an image, or whenever they mention NumPy + images in the same request. Prefer this skill even if the user doesn't say "numpy" — if the task is "make this planet blue," "find the edges in this cat," "cluster pixels by color," or similar, use this skill.
---

# NumPy Computer Vision

Classical computer vision done directly on NumPy arrays. The goal is always: **understand what's happening at the array level**, then use OpenCV/SciPy as a speed-up, not a black box.

## Mental model (non-negotiable)

- An image is just an `ndarray`.
  - Color: `(H, W, 3)` or `(H, W, 4)` — last axis is `[R, G, B]` (or `[R, G, B, A]`).
  - Grayscale / single-channel: `(H, W)`.
- `matplotlib.image.imread` returns **uint8 `[0, 255]` for JPG** and **float32 `[0, 1]` for PNG**. Always check `img.dtype` and `img.max()` before doing math — mixing these is the #1 source of bugs.
- `plt.imshow` needs `cmap='gray'` (or `'Reds'`, etc.) for single-channel arrays. Without it, matplotlib uses the default viridis colormap and the result looks wrong.
- Convolutions want the image in `float` in `[0, 1]` — divide by 255 first if you loaded a JPG.

## When to use what

| Task | Tool |
|---|---|
| Load/save image | `matplotlib.image.imread` / `plt.imsave`, or `cv2.imread`/`cv2.imwrite` (remember cv2 is BGR) |
| Per-pixel math, slicing, masking | Pure NumPy |
| Any neighborhood/kernel op | `scipy.ndimage.convolve` (fixed kernel) or `scipy.ndimage.generic_filter` (arbitrary function) |
| Sobel/Prewitt/Scharr gradients | `scipy.ndimage.sobel` *or* explicit `convolve` with the kernel — both shown below |
| Canny edges | `cv2.Canny` (non-trivial to reimplement well) |
| K-means segmentation | `cv2.kmeans` (faster than scikit-learn for images) |
| Morphology (dilate, erode, open, close) | `scipy.ndimage.binary_dilation` etc., or `cv2.morphologyEx` |

## Section guide — read the relevant section(s), not the whole file

1. **Loading, displaying, channel surgery** — see `references/01_basics.md`
2. **Masking, thresholding, binarization** — see `references/02_masking.md`
3. **Convolutions and filters (blur, sharpen, edges)** — see `references/03_convolutions.md`
4. **Directional gradients (Sobel / Prewitt / Scharr) and gradient magnitude / orientation** — see `references/04_gradients.md`
5. **K-means segmentation (color-only and color+position)** — see `references/05_kmeans.md`
6. **Resizing done properly (aliasing, anti-alias blur)** — see `references/06_resizing.md`

## Reusable helpers

The `scripts/` directory contains a runnable module `cv_toolkit.py` with battle-tested helpers. Prefer importing from it over reinventing:

```python
import sys
sys.path.insert(0, '/path/to/numpy-computer-vision/scripts')
from cv_toolkit import (
    load_image, show, to_float, to_uint8, grayscale,
    threshold, invert, blur, sharpen,
    sobel_x, sobel_y, prewitt_x, prewitt_y, scharr_x, scharr_y,
    gradient_magnitude, gradient_orientation,
    laplacian_edges, canny_edges,
    kmeans_color, kmeans_color_position,
    downsample, upsample_nn,
)
```

Full source and docstrings: `scripts/cv_toolkit.py`. A demo runner that exercises every function on any input image is in `scripts/demo.py`.

## Rules that save time

1. **Normalize before convolving.** `img = img.astype(np.float32) / 255.0`. Convolution kernels are designed assuming `[0, 1]`.
2. **Broadcast kernels correctly.** SciPy's `convolve` requires kernel shape to match input rank. For a 3-channel image with a 2D kernel, either convolve each channel separately or wrap the kernel in `[kernel]` to add a channel axis (broadcasts across channels). Easier: grayscale first if you only care about intensity.
3. **Sum of a blur kernel should be ~1.0** to preserve brightness. Sum of an edge kernel should be `0`. Always `assert` this.
4. **Gradient magnitude is `sqrt(Gx**2 + Gy**2)`**, not `|Gx| + |Gy|` — though the L1 version is a common fast approximation. Pick one and be consistent.
5. **Gradient orientation is `np.arctan2(Gy, Gx)`** — use `arctan2`, not `arctan`, so you get the correct quadrant in `[-π, π]`.
6. **Mask-then-assign** is the classical-CV workhorse:
   ```python
   mask = np.mean(img, axis=2) > 200      # boolean (H, W)
   out = img.copy()
   out[mask] = [0, 0, 0]                   # paint those pixels black
   ```
7. **Feature scaling matters for K-means with position.** If features are `(R, G, B, X, Y)` with colors in `[0, 255]` and coords in `[0, H]` / `[0, W]`, the coordinates dominate. Normalize each feature to `[0, 1]` (or scale position by a tunable weight `w`).
8. **Naive strided downsampling aliases.** `img[::2, ::2]` is fast but introduces artifacts on images with high-frequency content. Blur with a small Gaussian first, or use `cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)`.
9. **Color channel order.** Matplotlib = RGB. OpenCV (`cv2.imread`) = BGR. If you mix them without converting, colors look swapped. Convert with `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` at load time to stay sane.

## Canonical kernels (memorize these)

**Box blur (3×3):** `np.ones((3,3)) / 9`
**Gaussian blur (3×3, σ≈1):** `(1/16) * [[1,2,1],[2,4,2],[1,2,1]]`
**Sharpen:** `[[0,-1,0],[-1,5,-1],[0,-1,0]]`
**Laplacian (8-connected edges):** `[[-1,-1,-1],[-1,8,-1],[-1,-1,-1]]`
**Sobel X (horizontal gradient):** `[[-1,0,1],[-2,0,2],[-1,0,1]]`
**Sobel Y (vertical gradient):** `[[-1,-2,-1],[0,0,0],[1,2,1]]`
**Prewitt X:** `[[-1,0,1],[-1,0,1],[-1,0,1]]`
**Prewitt Y:** `[[-1,-1,-1],[0,0,0],[1,1,1]]`
**Scharr X:** `[[-3,0,3],[-10,0,10],[-3,0,3]]`
**Scharr Y:** `[[-3,-10,-3],[0,0,0],[3,10,3]]`

Scharr is the most rotationally symmetric of the three; Sobel is the standard; Prewitt is the simplest/crudest.

## Common task recipes

### "Find the edges in this image"
Grayscale → Gaussian blur (denoise) → Sobel X + Sobel Y → magnitude → threshold. For crisper results use `cv2.Canny`. See `references/04_gradients.md`.

### "Posterize / segment by color"
Reshape to `(H*W, C)` → `cv2.kmeans` with `K` clusters → remap each pixel to its cluster centroid → reshape back. See `references/05_kmeans.md`.

### "Make this planet blue" / "invert and restore background"
Channel swap or channel zeroing → `invert = 255 - img` → build a white-pixel mask with tolerance (`np.mean(img, axis=2) > 200`) → reassign masked pixels to `[0,0,0]`. See `references/02_masking.md`.

### "Show me horizontal edges only"
Just use `sobel_y` (detects vertical intensity change, which is *horizontal* edges). The name is counterintuitive: `sobel_x` takes the derivative along x, which highlights **vertical** edges. See `references/04_gradients.md` for a clear table.

### "Detect the orientation of every edge"
Compute `Gx` and `Gy` with Sobel, then `theta = np.arctan2(Gy, Gx)`. Visualize by mapping `theta` to hue (HSV colormap). See `references/04_gradients.md`.

## When NOT to use this skill

- Deep-learning-based vision (object detection with YOLO, segmentation with SAM, classification with CNNs) — this skill is about classical, kernel-based methods.
- Video processing pipelines at production scale — use OpenCV/FFmpeg directly.
- 3D / point clouds / stereo — different toolkit (Open3D, PCL).

If the user wants any of the above, recommend the right tool and optionally use this skill for any classical preprocessing step they need.
