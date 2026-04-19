# 05 — K-Means Segmentation

K-means groups points by proximity in feature space. For images, each pixel is a point; the features you choose determine what "similar" means.

## Color-only (posterization)

```python
import cv2
import numpy as np

def kmeans_color(img_rgb, K=5):
    data = img_rgb.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        data, K, None, criteria,
        attempts=10, flags=cv2.KMEANS_PP_CENTERS
    )
    centers = np.uint8(centers)
    out = centers[labels.flatten()].reshape(img_rgb.shape)
    return out, centers, labels.reshape(img_rgb.shape[:2])
```

Result: an image with exactly K colors. Clusters are based purely on color similarity — disconnected red patches end up in the same cluster.

Use `cv2.KMEANS_PP_CENTERS` (k-means++) not `cv2.KMEANS_RANDOM_CENTERS` — it picks better initial centroids and converges faster to better solutions.

## Color + position (spatial segmentation)

```python
def kmeans_color_position(img_rgb, K=5, pos_weight=1.0):
    H, W, _ = img_rgb.shape
    ys, xs = np.mgrid[0:H, 0:W]
    # Stack into (N, 5): R G B Y X
    feats = np.stack([
        img_rgb[..., 0].astype(np.float32) / 255.0,
        img_rgb[..., 1].astype(np.float32) / 255.0,
        img_rgb[..., 2].astype(np.float32) / 255.0,
        ys.astype(np.float32) / H * pos_weight,
        xs.astype(np.float32) / W * pos_weight,
    ], axis=-1).reshape(-1, 5)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        feats, K, None, criteria,
        attempts=10, flags=cv2.KMEANS_PP_CENTERS
    )
    # Display with centroid colors only
    colors = (centers[:, :3] * 255).astype(np.uint8)
    out = colors[labels.flatten()].reshape(img_rgb.shape)
    return out, labels.reshape(H, W)
```

## The normalization issue

If you feed raw `(R, G, B, X, Y)` without scaling:
- Colors are in `[0, 255]` (range 255).
- Y is in `[0, H]` (range maybe 1000+).

Euclidean distance is dominated by the largest-range feature, so **position overpowers color completely**. Without normalization you get a crude spatial grid instead of meaningful segmentation.

**Always normalize each feature.** The `pos_weight` parameter then gives you a clean dial: `pos_weight=0` is color-only, `pos_weight=1` gives color and position equal weight, larger values bias toward spatial contiguity.

## Choosing K

- **Elbow method:** Plot within-cluster sum of squares (compactness, returned by `cv2.kmeans` as its first output) against K. Pick the "elbow."
- **Visual inspection:** For posterization, try K ∈ {3, 5, 8, 16}.
- **Gap statistic / silhouette:** More principled but more work; scikit-learn has `silhouette_score`.

## K-means in LAB color space (better perceptually)

RGB distances don't match perceptual color differences. LAB does, roughly.

```python
lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
# ...run k-means on `lab.reshape(-1, 3)` same as before...
# Then convert each centroid back to RGB for display
centers_lab_uint8 = np.uint8(np.clip(centers, 0, 255)).reshape(1, -1, 3)
centers_rgb = cv2.cvtColor(centers_lab_uint8, cv2.COLOR_LAB2RGB).reshape(-1, 3)
```

## Beyond K-means: mean-shift, SLIC superpixels

- `cv2.pyrMeanShiftFiltering` — non-parametric clustering (no K), respects edges.
- `cv2.ximgproc.createSuperpixelSLIC` — compact, edge-respecting superpixels, great as a preprocessing step.

Prefer SLIC if you want superpixels for downstream processing (graph cuts, conditional random fields).
