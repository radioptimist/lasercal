# Handoff: Laser Grayscale Calibration Toolkit (`lasercal`)

## Purpose

Build a small Python toolkit that calibrates the tonal response of an **xTool P2 CO2 laser** on a given material, then pre-corrects grayscale images so they engrave with predictable, evenly spaced tones in **xTool Creative Space / xTool Studio (XCS) grayscale mode**.

The loop:

1. **Impart:** generate a calibration target image, then engrave it in XCS grayscale mode.
2. **Read in:** scan or photograph the engraved target, and measure each patch's lightness (CIE L*).
3. **Fit:** estimate the monotone transfer curve *input gray → measured L\**, and its inverse.
4. **Apply:** remap any grayscale image through the inverse curve, so that XCS grayscale mode produces the intended tones.

Favor clear, well-documented, explainable code over clever shortcuts. Put the math in docstrings.

---

## Background and constraints

- **Machine:** the original xTool P2 (not the P2S or P3), which has a 55 W **glass DC CO2 tube**. Glass tubes respond slowly to power changes and have a **firing threshold**: below some power they don't lase at all. Expect a dead zone at the light end of the curve, a flat region at the dark end where the burn maxes out, and a nonlinear middle.
- **Software:** XCS / xTool Studio. Its bitmap modes are Grayscale, plus several dithers (Bayer, Floyd, Stucki, Atkinson, Jarvis, Sierra). It has **no pass-through mode**, so this project targets **grayscale mode** with a pre-corrected image.
- **Calibrate end to end.** How XCS internally maps pixel value to power is unknown, and possibly includes a minimum power or its own gamma. That doesn't matter, as long as calibration and production use **identical settings**: power, speed, lines/cm, passes, focus, material, and all XCS image adjustments (brightness, contrast, sharpness) left at neutral. The profile must record these settings.
- **Unknowns to note but not solve:** whether XCS respects PNG DPI metadata, and how it resamples. The workflow should tell the user to set the physical size in mm in XCS explicitly.
- Tonal response depends on **speed** (tube response time) and on **feature size**. Large patches measure large-area response, so fine detail may engrave differently. Note this in the docs. A resolution test is a possible later extension, not part of the first version.
- Material varies from board to board and batch to batch. Profiles are per material, per settings combination.

---

## Tech stack

- Python 3.11+, packaged with `pyproject.toml`, with CLI entry points via `argparse`. No heavy CLI frameworks.
- Dependencies: `numpy`, `scipy`, `opencv-contrib-python` (for ArUco), `scikit-image`, `Pillow`, `matplotlib`. `pytest` for tests.
- Every random step is seeded and reproducible.

## Proposed layout

```
lasercal/
  pyproject.toml
  README.md                 # user-facing workflow, step by step
  lasercal/
    __init__.py
    color.py                # sRGB <-> linear <-> XYZ(D65) <-> CIELAB
    target.py               # calibration target generation + layout sidecar
    measure.py              # marker detection, rectification, flat-field, patch sampling
    fit.py                  # monotone fit, inverse, usable range, diagnostics
    profile.py              # profile JSON read/write + schema
    apply.py                # image -> corrected grayscale for XCS
    simulate.py             # synthetic engrave + capture forward model (testing)
    cli.py                  # subcommands
  tests/
    test_color.py
    test_fit.py
    test_roundtrip_sim.py   # target -> simulate -> measure -> fit -> recover curve
  examples/
```

CLI subcommands, roughly:

```
lasercal target   --out target.png [--levels 32 --repeats 2 --patch-mm 8 --gap-mm 3 --px-per-mm 10 --seed 0]
lasercal measure  --image scan.jpg --layout target.layout.json --out meas.csv [--debug overlay.png]
lasercal fit      --meas meas.csv --out profile.json [--clip-dark L --plot fit.png] + metadata flags
lasercal apply    --image photo.jpg --profile profile.json --width-mm 150 --out engrave.png [--px-per-mm 10]
lasercal simulate --target target.png --layout target.layout.json --out fake_scan.jpg [--curve ...]
lasercal verify   ...   # optional: corrected-ramp check (see "Verification")
```

---

## Module specs

### 1. `target.py`: calibration target

- Defaults: **32 levels** spanning 0–255, including both endpoints, with **2 repeats** each. Place patches on a grid in **shuffled order**, using a fixed seed, so material non-uniformity (grain, focus tilt, bed flatness) doesn't line up with any one level.
- Patch size is about 8 mm with gaps of about 3 mm. The **unburned gaps (pixel value 255) are the background reference**, used later for flat-fielding. Keep the gaps wide enough to sample reliably.
- **ArUco markers** (e.g. `DICT_4X4_50`, IDs 0–3), about 10 mm, one at each corner, rendered at pixel value 0 with a white quiet zone around each. These give orientation and the homography for free.
- Render at an exact pixel pitch (default 10 px/mm, i.e. 254 DPI). Write the DPI into the PNG metadata anyway.
- No text labels. Patch identity comes from position.
- Write a **sidecar layout JSON** (`target.layout.json`) containing: overall size in mm, px/mm, seed, the corners of each marker in mm, and each patch's center, size in mm and input level.
- Print the exact physical size the user must enter in XCS.

### 2. `measure.py`: reading the engraved target

- Accept a flatbed scan (preferred: even lighting, fixed exposure) or a phone photo (lock exposure and white balance, diffuse light, minimize glare from glossy char).
- Detect the ArUco markers and compute a homography from image coordinates to target millimeters. Warp to a canonical grid of about 20 px/mm.
- **Fallback:** if the markers aren't found, let the user click the four marker centers manually (matplotlib `ginput`).
- Convert to linear luminance Y (sRGB decode). Camera images aren't truly colorimetric, but relative measurement is fine. Keep a\* and b\* as informational columns, since wood burns brown.
- **Flat-field:** sample the background gap pixels (masking out patches and markers with a margin), fit a low-order 2-D polynomial (degree 2–3, robust/IRLS) to Y, and divide it out. This corrects lighting gradients and vignetting.
- Sample each patch's central ~50–60% to avoid edge effects. Report a robust center (median or trimmed mean), the spread (MAD), and the pixel count. Convert to L\* after flat-fielding, normalizing so that the background is the material's white.
- Write a CSV with one row per patch (`patch_id, level, L, a, b, L_mad, n_px, x_mm, y_mm`), plus a per-level aggregate.
- A `--debug` overlay image shows the detected markers and sample regions on the rectified image. This is essential for trusting the result.

### 3. `fit.py`: the transfer curve

- Data: (g_i, L_i), with repeats. The forward model f: g → L\* should be **monotone non-decreasing**, since g = 0 is full burn (dark) and g = 255 is no burn (material white). Auto-detect the direction so that materials which burn lighter (slate, anodized aluminum, etc.) also work.
- Approach: weighted **isotonic regression** (pool-adjacent-violators; sklearn is fine), followed by a **monotone smooth interpolant** (PCHIP on the isotonic knots, or a monotone smoothing spline). Optionally fit a parametric model too, such as a threshold plus a sigmoid, and compare residuals in the diagnostics.
- Detect and report:
  - the **dead zone**: the range of g over which L is within noise of the background white, i.e. the tube isn't firing.
  - **saturation**: the range of g over which L has stopped decreasing.
  - the **usable range** [L_min, L_max] and the corresponding g range.
- Let the user clip the dark end with `--clip-dark`, e.g. to exclude glossy or charred patches that look wrong even if they measure dark.
- Inverse: evaluate f on a dense grid and invert by interpolation. On flat segments, choose the edge nearest the usable range.
- Diagnostic plot: raw points with error bars, the isotonic fit, the smooth curve, the dead and saturation zones shaded, and the resulting LUT.

### 4. `profile.py`: profile format (JSON)

```json
{
  "schema_version": 1,
  "metadata": {
    "machine": "xTool P2 (original)",
    "software": "XCS/xTool Studio <version>",
    "mode": "grayscale",
    "material": "...", "power_pct": 0, "speed_mm_s": 0,
    "lines_per_cm": 0, "passes": 1, "focus": "...",
    "capture": "flatbed scan | phone", "date": "...", "notes": "..."
  },
  "measurements": [ {"level": 0, "L": 0.0, "L_mad": 0.0, "n": 0} ],
  "forward_curve": {"g": [], "L": []},
  "usable_range": {"L_min": 0, "L_max": 0, "g_min": 0, "g_max": 0},
  "lut": { "description": "desired-normalized-lightness (0..255) -> XCS input gray", "values": [] }
}
```

### 5. `apply.py`: correcting an image

Order matters, because the curve is nonlinear.

1. Load the image and convert it to grayscale. For color input, use L\* from CIELAB rather than a naive channel average.
2. **Resize first**, to the exact final physical size (`--width-mm` or `--height-mm`) at the chosen px/mm. Use Lanczos, preferably in linear light. Resizing after applying the LUT would distort the correction.
3. Convert pixels to L\*_in on a 0–100 scale. Map linearly into the material's usable range: L_target = L_min + (L_max − L_min)·L_in/100. Offer optional black point, white point and gamma controls for artistic tuning.
4. Compute g = f⁻¹(L_target) in float.
5. Add **TPDF dither (±0.5 LSB)**, seeded, before quantizing to 8 bits. This prevents banding when the usable g range is narrow.
6. Save a PNG with DPI metadata, and print the physical size to enter in XCS.

### 6. `simulate.py`: synthetic forward model (for testing)

- Configurable "true" response: a firing threshold, a nonlinear middle (sigmoid or power law), and saturation. Optionally add a slow-tube smear along the scan direction.
- Render the engraved target with patch response, a wood-grain-like texture, mild blur, illumination falloff, a perspective warp, sensor noise and JPEG compression.
- Used by tests and by the user to sanity-check the pipeline before burning material.

---

## Verification

1. **Simulation round trip (automated test):** target → simulate → measure → fit. Recovered f should match the true curve within about 1.5 ΔL\* (max) over the usable range. Then apply the LUT to a linear ramp → simulate → measure, and check that the output L\* is linear, with an R² near 1 and a small max deviation.
2. **Real material (documented in the README):** after calibrating, engrave a **corrected verification ramp** (for example 16 steps run through `apply`) and measure it with the same pipeline. Optionally support a second iteration, where measured residuals refine the LUT (`lasercal verify --refine`).

## Milestones

1. `color.py` + `target.py` + layout sidecar, with tests.
2. `simulate.py`, so everything after this can be tested without the laser.
3. `measure.py` with the debug overlay and the manual-corner fallback.
4. `fit.py` + `profile.py` + diagnostic plot.
5. `apply.py` + the round-trip test.
6. README: the full workflow, including XCS setup steps (grayscale mode, neutral adjustments, exact mm sizing, record your settings) and capture tips (scanner preferred; for phones, locked exposure and diffuse light).

## Possible later extension: pre-dithered path

XCS re-dithers imported images, but running error diffusion or ordered dither on an image that's already pure 0/255 changes nothing, **as long as XCS doesn't resample it**. A future mode could dither images in Python at exactly 1 px = 1 scan line (pixel pitch = line interval), with the same calibration loop applied to dithered patches. That would account for dot gain, i.e. burns spreading past each pixel. Validate the 1:1 pass-through first with single-pixel line, checkerboard and isolated-dot patterns. This is out of scope for the first version, but keep the architecture friendly to it: calibrate any "render method", not only grayscale.
