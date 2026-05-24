# numpy-computer-vision — source bundle

This is the unpacked source of the `numpy-computer-vision` Claude skill: classical
computer vision done directly on NumPy arrays (loading, masking, convolutions,
Sobel/Prewitt/Scharr gradients, Laplacian/Canny edges, K-means segmentation,
anti-aliased resizing).

## Layout
```
LLMComputerVision/
├── build.sh                      # compiles numpy-computer-vision.skill
├── README.md                     # this file
├── demo.png                      # full toolkit demo on a real photograph
└── numpy-computer-vision/        # the skill itself
    ├── SKILL.md                  # frontmatter + top-level instructions
    ├── references/               # deep-dive docs loaded on demand
    │   ├── 01_basics.md
    │   ├── 02_masking.md
    │   ├── 03_convolutions.md
    │   ├── 04_gradients.md
    │   ├── 05_kmeans.md
    │   └── 06_resizing.md
    └── scripts/
        ├── cv_toolkit.py         # reusable helper library
        └── demo.py               # end-to-end demonstration runner
```

## Demo output

Every helper in `cv_toolkit.py` run on a real photograph, arranged in a 4-column
grid showing the full classical-CV pipeline end to end:

![Full toolkit demo on a real cat photo](demo.png)

Panels, in reading order:
1. **Original**, **Grayscale** (luminance), **Box Blur**, **Gaussian Blur**
2. **Sharpen**, **Laplacian Edges**, **Sobel X** (vertical edges), **Sobel Y** (horizontal edges)
3. **Gradient Magnitude**, **Edge Orientation** (hue-encoded), **Canny Edges**, **Otsu Threshold**
4. **Invert**, **Emboss**, **Dilate**, **Erode**
5. **K-means (K=5)**, **Red / Green / Blue channel isolation**
6. **Downsampled ×8**, **False Color (Jet colormap)**

![Labeled grid of toolkit outputs](llmcv_grid_labeled.png)

![Overlay grid](overlay_grid_50pct.png)

### Regenerate the demo
```
cd numpy-computer-vision/scripts
python demo.py <any_image.jpg> ../../demo.png
```

## Build the `.skill` file
```
./build.sh
```
Produces `numpy-computer-vision.skill` (just a zip archive with the `.skill`
extension) in the repository root. Tested and verified on this machine.

Requires `bash` and `zip`. On Windows either use Git Bash + a `zip` binary
(e.g. `winget install GnuWin32.Zip`) or run under WSL.

## Install into Claude Desktop
Claude Desktop loads skills through its UI, not through `claude_desktop_config.json`
(that file is only for MCP servers). To install:

1. Run `./build.sh` to produce `numpy-computer-vision.skill`.
2. Open Claude Desktop → **Settings → Capabilities → Skills** (or **Settings → Extensions → Skills**, depending on version).
3. Click **Upload skill** and pick `numpy-computer-vision.skill`.
4. Enable it; restart Claude Desktop if the new skill doesn't appear immediately.

## Edit & rebuild
Edit any file under `numpy-computer-vision/`, then re-run `./build.sh`. Inspect
the contents of an existing build with `unzip -l numpy-computer-vision.skill`.

## Try the toolkit directly (no Claude required)
```
cd numpy-computer-vision/scripts
python demo.py /path/to/any_image.jpg demo_output.png
```

## Dependencies
numpy, matplotlib, scipy, opencv-python, pillow
```
pip install numpy matplotlib scipy opencv-python pillow
```
