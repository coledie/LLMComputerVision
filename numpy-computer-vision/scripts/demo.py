"""
demo.py — Exercise every helper in cv_toolkit on a given image and produce a summary figure.

Usage:
    python demo.py <input_image> <output_png>
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from cv_toolkit import (
    load_image, grayscale, invert, threshold, blur, sharpen,
    sobel_x, sobel_y, prewitt_x, prewitt_y, scharr_x, scharr_y,
    gradient_magnitude, gradient_orientation, orientation_to_rgb,
    laplacian_edges, canny_edges,
    kmeans_color, kmeans_color_position,
    downsample, upsample_nn,
)


def run(input_path: str, output_path: str):
    img = load_image(input_path)
    H, W = img.shape[:2]
    print(f"Loaded {input_path}: {img.shape} dtype={img.dtype}")

    # Basic
    gray = grayscale(img)
    inv = invert(img)
    binz = threshold(img, t=0.5)

    # Filters
    blurred = blur(img, sigma=2.0)
    sharpened = sharpen(img)

    # Directional gradients (Sobel)
    gx = sobel_x(img)
    gy = sobel_y(img)
    # Gradient magnitude for three operators
    mag_sobel   = gradient_magnitude(img, method="sobel")
    mag_prewitt = gradient_magnitude(img, method="prewitt")
    mag_scharr  = gradient_magnitude(img, method="scharr")

    # Orientation — visualized with hue=direction, value=magnitude
    ori = gradient_orientation(img, method="sobel")
    ori_rgb = orientation_to_rgb(ori, mag_sobel)

    # Edges
    lap = laplacian_edges(img, threshold_frac=0.15)
    canny = canny_edges(img, low=80, high=180)

    # K-means
    km_color, _, _ = kmeans_color(img, K=5)
    km_cp, _ = kmeans_color_position(img, K=5, pos_weight=1.0)

    # Resize
    small_alias = img[::4, ::4]          # naive, may alias
    small_aa    = downsample(img, factor=4, antialias=True)

    # --------- Plot everything on a big grid ---------
    panels = [
        ("Original",            img,          None),
        ("Grayscale (luminance)", gray,       "gray"),
        ("Inverted",            inv,          None),
        ("Threshold @ 0.5",     binz,         "gray"),
        ("Gaussian blur σ=2",   np.clip(blurred, 0, 1), None),
        ("Sharpen kernel",      sharpened,    None),

        ("Sobel X (∂/∂x, vertical edges)", np.abs(gx), "gray"),
        ("Sobel Y (∂/∂y, horizontal edges)", np.abs(gy), "gray"),
        ("|∇I| — Sobel magnitude", mag_sobel, "gray"),
        ("|∇I| — Prewitt magnitude", mag_prewitt, "gray"),
        ("|∇I| — Scharr magnitude", mag_scharr, "gray"),
        ("Orientation (hue) × magnitude (value)", ori_rgb, None),

        ("Laplacian edges", lap, "gray"),
        ("Canny edges",     canny, "gray"),
        ("K-means color, K=5", km_color, None),
        ("K-means color+pos, K=5", km_cp, None),
        ("Naive 4× downsample (aliasing)", small_alias, None),
        ("Anti-aliased 4× downsample",     small_aa, None),
    ]

    n = len(panels)
    cols = 6
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.0))
    axes = axes.flatten()
    for ax, (title, arr, cmap) in zip(axes, panels):
        a = arr
        if a.ndim == 2 and cmap is None:
            cmap = "gray"
        # normalize floats for display
        if a.dtype != np.uint8 and a.dtype != bool:
            a = np.clip(a, a.min(), a.max())
        ax.imshow(a, cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=110, bbox_inches="tight")
    print(f"Saved → {output_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python demo.py <input_image> <output_png>")
        sys.exit(1)
    run(sys.argv[1], sys.argv[2])
