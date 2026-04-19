# 02 — Masking, Thresholding, Binarization

The most reused pattern in classical CV: **build a boolean mask, then assign through it.**

## Global thresholding

```python
gray = np.mean(img, axis=2)
binary = np.where(gray > 127, 255, 0).astype(np.uint8)
```

`np.where(condition, if_true, if_false)` gives you a new array. For thresholding in place:

```python
mask = gray > 127       # boolean (H, W)
out = np.zeros_like(gray, dtype=np.uint8)
out[mask] = 255
```

## Inverting

```python
inverted = 255 - img            # for uint8
inverted = 1.0 - img            # for float in [0,1]
```

## Mask → assign pattern

```python
# "Replace all near-white pixels with black"
white_ish = np.mean(img, axis=2) > 200   # (H, W) boolean
out = img.copy()
out[white_ish] = [0, 0, 0]
```

The mask is 2D (`(H, W)`) but you can assign a 3-element list/array — NumPy broadcasts it across the channel axis.

**Strict vs. tolerant masks.** A naive mask `(img == 255).all(axis=2)` catches only pure white. Real images have anti-aliasing and JPEG noise, so use a tolerance:

```python
pure_white   = np.all(img == 255, axis=2)         # strict, misses edges
whiteish     = np.mean(img, axis=2) > 200         # tolerant, catches edges too
near_white   = np.linalg.norm(img - 255, axis=2) < 30   # Euclidean in color space
```

## Color-range masking (HSV is easier than RGB)

RGB is bad for color selection because "red" occupies a weird ellipsoid. HSV isolates hue:

```python
import cv2
hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
# Example: select blues — H around 100-130 in OpenCV's 0-180 scale
mask = ((hsv[:,:,0] > 100) & (hsv[:,:,0] < 130) &
        (hsv[:,:,1] > 50)  & (hsv[:,:,2] > 50))
blues_only = img * mask[:,:,None]
```

## Otsu (automatic threshold)

For bimodal images (clear foreground/background) you don't want to pick a threshold by hand:

```python
import cv2
gray8 = (gray * 255).astype(np.uint8) if gray.max() <= 1 else gray.astype(np.uint8)
_, binary = cv2.threshold(gray8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
```

Otsu picks the threshold that maximizes inter-class variance — the mathematically best split of a bimodal histogram.

## Adaptive thresholding (varying illumination)

```python
binary = cv2.adaptiveThreshold(
    gray8, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    blockSize=11, C=2
)
```

Each pixel is compared against a local mean, so uneven lighting doesn't destroy the segmentation.

## Combining masks

```python
both   = mask1 & mask2
either = mask1 | mask2
not_a  = ~mask1
xor    = mask1 ^ mask2
```

## Overlay a mask on the original

```python
overlay = img.copy()
overlay[edges > 0] = [0, 255, 255]   # cyan where edges are
```
