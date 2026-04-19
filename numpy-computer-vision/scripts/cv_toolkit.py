"""
cv_toolkit.py — Reusable classical-computer-vision helpers built on NumPy + SciPy + OpenCV.

All functions are pure (no global state) and operate on NumPy arrays. Color images are
(H, W, 3) in RGB order; grayscale is (H, W). Floats are in [0, 1] unless stated otherwise.

Import style:
    from cv_toolkit import (
        load_image, show, to_float, to_uint8, grayscale,
        threshold, invert, blur, sharpen,
        sobel_x, sobel_y, prewitt_x, prewitt_y, scharr_x, scharr_y,
        gradient_magnitude, gradient_orientation, orientation_to_rgb,
        laplacian_edges, canny_edges,
        kmeans_color, kmeans_color_position,
        downsample, upsample_nn, gaussian_pyramid,
    )
"""
from __future__ import annotations
import numpy as np
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from scipy.ndimage import convolve, gaussian_filter, sobel as _scipy_sobel

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


# ---------------------------------------------------------------------------
# I/O and display
# ---------------------------------------------------------------------------
def load_image(path: str) -> np.ndarray:
    """Load an image as (H, W, 3) uint8 RGB. Handles JPG/PNG dtype differences."""
    img = mpimg.imread(path)
    if img.dtype != np.uint8:                     # PNG loads as float in [0,1]
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    if img.ndim == 2:                             # grayscale PNG
        img = np.stack([img] * 3, axis=-1)
    if img.shape[2] == 4:                         # strip alpha
        img = img[..., :3]
    return img


def show(img: np.ndarray, title: str = "", ax=None, cmap: str | None = None):
    """Display an image; picks a sensible cmap for grayscale automatically."""
    if ax is None:
        fig, ax = plt.subplots()
    if img.ndim == 2 and cmap is None:
        cmap = "gray"
    ax.imshow(img, cmap=cmap)
    ax.set_title(title)
    ax.axis("off")
    return ax


# ---------------------------------------------------------------------------
# Dtype / range helpers
# ---------------------------------------------------------------------------
def to_float(img: np.ndarray) -> np.ndarray:
    """Convert to float32 in [0, 1]."""
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    arr = img.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    return arr


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Convert float [0, 1] or any range to uint8 by clipping."""
    if img.dtype == np.uint8:
        return img
    arr = img
    if arr.max() <= 1.5:
        arr = arr * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def grayscale(img: np.ndarray, method: str = "luminance") -> np.ndarray:
    """Convert color to grayscale. method='mean' or 'luminance' (Rec. 601)."""
    if img.ndim == 2:
        return img.astype(np.float32)
    x = to_float(img)
    if method == "mean":
        return x.mean(axis=2)
    if method == "luminance":
        return x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    raise ValueError(f"unknown method: {method}")


# ---------------------------------------------------------------------------
# Point operations
# ---------------------------------------------------------------------------
def threshold(img: np.ndarray, t: float = 0.5) -> np.ndarray:
    """Binarize a grayscale image. Returns uint8 {0, 255}."""
    gray = grayscale(img) if img.ndim == 3 else to_float(img)
    return np.where(gray > t, 255, 0).astype(np.uint8)


def invert(img: np.ndarray) -> np.ndarray:
    """Photo-negative inversion. Preserves dtype."""
    if img.dtype == np.uint8:
        return 255 - img
    return 1.0 - to_float(img)


# ---------------------------------------------------------------------------
# Convolution-based filters
# ---------------------------------------------------------------------------
def _apply_2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply a 2D kernel to a grayscale or per-channel color image."""
    if img.ndim == 2:
        return convolve(img.astype(np.float32), kernel.astype(np.float32))
    channels = [convolve(img[..., c].astype(np.float32), kernel.astype(np.float32))
                for c in range(img.shape[2])]
    return np.stack(channels, axis=-1)


GAUSSIAN_3 = np.array([[1, 2, 1],
                       [2, 4, 2],
                       [1, 2, 1]], dtype=np.float32) / 16.0

SHARPEN = np.array([[ 0, -1,  0],
                    [-1,  5, -1],
                    [ 0, -1,  0]], dtype=np.float32)

LAPLACIAN_8 = np.array([[-1, -1, -1],
                        [-1,  8, -1],
                        [-1, -1, -1]], dtype=np.float32)

SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float32)

SOBEL_Y = np.array([[-1, -2, -1],
                    [ 0,  0,  0],
                    [ 1,  2,  1]], dtype=np.float32)

PREWITT_X = np.array([[-1, 0, 1],
                      [-1, 0, 1],
                      [-1, 0, 1]], dtype=np.float32)

PREWITT_Y = np.array([[-1, -1, -1],
                      [ 0,  0,  0],
                      [ 1,  1,  1]], dtype=np.float32)

SCHARR_X = np.array([[ -3, 0,  3],
                     [-10, 0, 10],
                     [ -3, 0,  3]], dtype=np.float32)

SCHARR_Y = np.array([[ -3, -10,  -3],
                     [  0,   0,   0],
                     [  3,  10,   3]], dtype=np.float32)


def blur(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Gaussian blur. Works on 2D or 3D arrays."""
    x = to_float(img)
    if x.ndim == 2:
        return gaussian_filter(x, sigma=sigma)
    return np.stack([gaussian_filter(x[..., c], sigma=sigma) for c in range(x.shape[2])], axis=-1)


def sharpen(img: np.ndarray) -> np.ndarray:
    """Apply the classic sharpen kernel."""
    x = to_float(img)
    out = _apply_2d(x, SHARPEN)
    return np.clip(out, 0, 1)


# ---------------------------------------------------------------------------
# Directional gradients
# ---------------------------------------------------------------------------
def sobel_x(img: np.ndarray) -> np.ndarray:
    return _apply_2d(grayscale(img), SOBEL_X)

def sobel_y(img: np.ndarray) -> np.ndarray:
    return _apply_2d(grayscale(img), SOBEL_Y)

def prewitt_x(img: np.ndarray) -> np.ndarray:
    return _apply_2d(grayscale(img), PREWITT_X)

def prewitt_y(img: np.ndarray) -> np.ndarray:
    return _apply_2d(grayscale(img), PREWITT_Y)

def scharr_x(img: np.ndarray) -> np.ndarray:
    return _apply_2d(grayscale(img), SCHARR_X)

def scharr_y(img: np.ndarray) -> np.ndarray:
    return _apply_2d(grayscale(img), SCHARR_Y)


def gradient_magnitude(img: np.ndarray, method: str = "sobel",
                       blur_sigma: float = 1.0) -> np.ndarray:
    """Gradient magnitude sqrt(Gx^2 + Gy^2). method in {'sobel','prewitt','scharr'}."""
    g = grayscale(img)
    if blur_sigma > 0:
        g = gaussian_filter(g, sigma=blur_sigma)
    kx, ky = {
        "sobel":   (SOBEL_X,   SOBEL_Y),
        "prewitt": (PREWITT_X, PREWITT_Y),
        "scharr":  (SCHARR_X,  SCHARR_Y),
    }[method]
    gx = _apply_2d(g, kx)
    gy = _apply_2d(g, ky)
    return np.sqrt(gx * gx + gy * gy)


def gradient_orientation(img: np.ndarray, method: str = "sobel",
                         blur_sigma: float = 1.0) -> np.ndarray:
    """Gradient orientation in radians, [-π, π]. Uses arctan2."""
    g = grayscale(img)
    if blur_sigma > 0:
        g = gaussian_filter(g, sigma=blur_sigma)
    kx, ky = {
        "sobel":   (SOBEL_X,   SOBEL_Y),
        "prewitt": (PREWITT_X, PREWITT_Y),
        "scharr":  (SCHARR_X,  SCHARR_Y),
    }[method]
    gx = _apply_2d(g, kx)
    gy = _apply_2d(g, ky)
    return np.arctan2(gy, gx)


def orientation_to_rgb(orientation: np.ndarray, magnitude: np.ndarray) -> np.ndarray:
    """Map (orientation, magnitude) to an RGB image — hue = direction, value = strength."""
    if not _HAS_CV2:
        raise RuntimeError("orientation_to_rgb needs OpenCV (pip install opencv-python).")
    hue = ((orientation + np.pi) / (2 * np.pi) * 180).astype(np.uint8)
    mag = magnitude / (magnitude.max() + 1e-9)
    hsv = np.stack([hue,
                    np.full_like(hue, 255),
                    (mag * 255).astype(np.uint8)], axis=-1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


# ---------------------------------------------------------------------------
# Edge detection
# ---------------------------------------------------------------------------
def laplacian_edges(img: np.ndarray, threshold_frac: float = 0.25) -> np.ndarray:
    """Isotropic edges via Laplacian + threshold. Returns boolean mask."""
    g = grayscale(img)
    edges = _apply_2d(g, LAPLACIAN_8)
    return np.abs(edges) > threshold_frac * np.abs(edges).max()


def canny_edges(img: np.ndarray, low: int = 100, high: int = 200) -> np.ndarray:
    """Canny edges. Returns uint8 {0, 255}."""
    if not _HAS_CV2:
        raise RuntimeError("canny_edges needs OpenCV.")
    g = grayscale(img)
    g8 = (np.clip(g, 0, 1) * 255).astype(np.uint8)
    return cv2.Canny(g8, low, high)


# ---------------------------------------------------------------------------
# K-means segmentation
# ---------------------------------------------------------------------------
def kmeans_color(img: np.ndarray, K: int = 5, attempts: int = 10):
    """Posterize an image to K dominant colors. Returns (out_image, centers, labels)."""
    if not _HAS_CV2:
        raise RuntimeError("kmeans_color needs OpenCV.")
    data = img.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(data, K, None, criteria, attempts, cv2.KMEANS_PP_CENTERS)
    centers = np.uint8(centers)
    out = centers[labels.flatten()].reshape(img.shape)
    return out, centers, labels.reshape(img.shape[:2])


def kmeans_color_position(img: np.ndarray, K: int = 5, pos_weight: float = 1.0,
                          attempts: int = 10):
    """K-means on (R, G, B, Y, X). All features normalized to [0, 1] then Y/X scaled by pos_weight."""
    if not _HAS_CV2:
        raise RuntimeError("kmeans_color_position needs OpenCV.")
    H, W, _ = img.shape
    ys, xs = np.mgrid[0:H, 0:W]
    rgb = img.astype(np.float32) / 255.0
    feats = np.stack([
        rgb[..., 0], rgb[..., 1], rgb[..., 2],
        (ys / H * pos_weight).astype(np.float32),
        (xs / W * pos_weight).astype(np.float32),
    ], axis=-1).reshape(-1, 5)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(feats, K, None, criteria, attempts, cv2.KMEANS_PP_CENTERS)

    colors = np.clip(centers[:, :3] * 255, 0, 255).astype(np.uint8)
    out = colors[labels.flatten()].reshape(img.shape)
    return out, labels.reshape(H, W)


# ---------------------------------------------------------------------------
# Resizing
# ---------------------------------------------------------------------------
def downsample(img: np.ndarray, factor: int = 2, antialias: bool = True) -> np.ndarray:
    """Downsample by an integer factor. Gaussian-blurs first to suppress aliasing."""
    if antialias:
        sigma = factor / 2.0
        img = blur(img, sigma=sigma)
        img = to_uint8(img)
    return img[::factor, ::factor]


def upsample_nn(img: np.ndarray, factor: int = 2) -> np.ndarray:
    """Nearest-neighbor upsample via repeat (preserves hard edges)."""
    return np.repeat(np.repeat(img, factor, axis=0), factor, axis=1)


def gaussian_pyramid(img: np.ndarray, levels: int = 4) -> list[np.ndarray]:
    """Build a Gaussian pyramid."""
    out = [img]
    cur = img
    for _ in range(levels - 1):
        cur = downsample(cur, factor=2, antialias=True)
        out.append(cur)
    return out
