# 01 — Loading, Displaying, and Channel Surgery

## Loading

```python
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

img = mpimg.imread('path/to/image.jpg')
print(img.shape, img.dtype, img.min(), img.max())
```

**Critical:** matplotlib returns different dtypes for different formats:
- `.jpg` → `uint8`, range `[0, 255]`
- `.png` → `float32`, range `[0.0, 1.0]`

Normalize immediately if you need consistent behavior:
```python
def to_float(img):
    return img.astype(np.float32) / 255.0 if img.dtype == np.uint8 else img.astype(np.float32)
```

## Displaying

```python
plt.imshow(img)            # 3-channel: fine
plt.imshow(gray, cmap='gray')   # single-channel: ALWAYS pass cmap
plt.axis('off')
plt.show()
```

Forgetting `cmap='gray'` on a `(H, W)` array gives the green/yellow viridis look. That is (almost always) a bug.

## Image dimensions

```python
H, W, C = img.shape      # color image
H, W = gray.shape        # grayscale
```

## Channel extraction

```python
R = img[:, :, 0]    # shape (H, W)
G = img[:, :, 1]
B = img[:, :, 2]

# Visualize a single channel:
plt.imshow(R, cmap='Reds')
```

## Channel manipulation

**Swap red and blue (BGR ↔ RGB):**
```python
out = img[:, :, ::-1]          # reverses the channel axis (cheap view!)
# or
out = img.copy()
out[:, :, 0], out[:, :, 2] = img[:, :, 2], img[:, :, 0]
```

**Zero a channel:**
```python
no_red = img.copy()
no_red[:, :, 0] = 0
```

**Grayscale (simple mean):**
```python
gray = np.mean(img, axis=2)
```

**Grayscale (perceptual luminance, better):**
```python
gray = img @ np.array([0.299, 0.587, 0.114])   # Rec. 601 weights
# or equivalently:
gray = 0.299*R + 0.587*G + 0.114*B
```

Humans are much more sensitive to green than red or blue — luminance weighting gives a more natural-looking grayscale than a plain mean.

## Cropping

```python
# Bottom half
bottom = img[H//2:, :]
# Center crop (ch × cw) square
y0 = (H - ch)//2; x0 = (W - cw)//2
center = img[y0:y0+ch, x0:x0+cw]
```

## Rotation & flipping

```python
np.rot90(img)         # 90° counterclockwise (works on 3-channel — rotates H,W, leaves C alone)
np.rot90(img, k=2)    # 180°
np.rot90(img, k=-1)   # 90° clockwise
np.flipud(img)        # vertical flip
np.fliplr(img)        # horizontal flip
```

**Don't** use `img.T` on a color image — that transposes every axis including channels and breaks the image.

## Splitting and reassembling

```python
h, w = img.shape[:2]
q1 = img[:h//2, :w//2]   # top-left
q2 = img[:h//2, w//2:]   # top-right
q3 = img[h//2:, :w//2]   # bottom-left
q4 = img[h//2:, w//2:]   # bottom-right

# Stitch back — axis=1 for horizontal, axis=0 for vertical
top = np.concatenate([q1, q2], axis=1)
bot = np.concatenate([q3, q4], axis=1)
full = np.concatenate([top, bot], axis=0)
```

## Building an image from scratch

```python
canvas = np.zeros((64, 64, 3), dtype=np.uint8)
canvas[10:20, 10:20] = [255, 0, 0]   # red square
canvas[30, :] = [0, 255, 0]          # green horizontal line
```
