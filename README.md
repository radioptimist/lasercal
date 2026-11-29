# lasercal

**Grayscale calibration for laser engravers.** Engrave a test coupon, photograph it, and `lasercal`
measures how your material actually responds to each gray level. It then pre-corrects your images
so they engrave with **evenly spaced, predictable tones**. It also maps the trade-off between
**tonal range** and **engrave time** across speed and power settings.

Developed for an **xTool P2 (55 W glass CO2 tube)** with **xTool Creative Space (XCS)** in Grayscale
mode. Nothing in it is xTool-specific beyond the defaults, so it should carry over to other machines
with a grayscale raster mode.

![Predicted engraving with and without correction](examples/astronaut_preview.png)

> **Status:** every command works end to end and is covered by 64 tests, including full
> *target → simulated engraving → photo → measure → fit* round trips. It has **not yet been validated
> on real engravings**: the simulator stands in for the laser. Treat the first real burns as part of
> the experiment, and please report what you find.

---

## Contents

1. [Why calibrate?](#why-calibrate)
2. [How it works](#how-it-works)
3. [Install](#install)
4. [Quick start: try everything without a laser](#quick-start-try-everything-without-a-laser)
5. [The real workflow, step by step](#the-real-workflow-step-by-step)
   - [Step 0: Plan your sweep](#step-0-plan-your-sweep)
   - [Step 1: Generate the coupon sheet](#step-1-generate-the-coupon-sheet)
   - [Step 2: Set up the job in XCS](#step-2-set-up-the-job-in-xcs)
   - [Step 3: Engrave](#step-3-engrave)
   - [Step 4: Capture a photo or scan](#step-4-capture-a-photo-or-scan)
   - [Step 5: Measure](#step-5-measure)
   - [Step 6: Fit profiles](#step-6-fit-profiles)
   - [Step 7: Choose settings with `tradeoff`](#step-7-choose-settings-with-tradeoff)
   - [Step 8: Verify on real material (recommended)](#step-8-verify-on-real-material-recommended)
   - [Step 9: Correct and engrave your images](#step-9-correct-and-engrave-your-images)
6. [Command reference](#command-reference)
7. [The simulator](#the-simulator)
8. [File formats](#file-formats)
9. [Troubleshooting](#troubleshooting)
10. [The math, briefly](#the-math-briefly)
11. [Limitations and open questions](#limitations-and-open-questions)
12. [Development](#development)

---

## Why calibrate?

Send a gray ramp to a laser and the result is anything but a ramp:

- **Dead zone.** A glass CO2 tube doesn't lase below a firing threshold (often around 10% power).
  In grayscale mode the light grays command less power than that, so a whole band of light tones
  comes out as bare material. At 30% job power that can be the lightest **third** of your image.
- **Saturation.** Past a certain energy the char can't get any darker, so the darkest grays all merge.
- **A nonlinear middle.** In between, the burn follows a curved, material-specific response.

So an uncorrected photo engraves with blown highlights, crushed shadows and uneven midtones (the
orange curve in the image above). `lasercal` measures that response and inverts it. Your image's tones are
spread evenly across whatever range the material can actually produce (the blue line).

How much range there is depends on **speed and power**. Slow, hot passes give deep blacks but take
longer. Fast passes save time but can't burn as dark. `lasercal tradeoff` measures exactly how much
range you give up for each speed-up.

## How it works

```mermaid
flowchart LR
    A["lasercal target<br/>coupon sheet SVG"] --> B["XCS<br/>engrave the sweep"]
    B --> C["phone photo<br/>or flatbed scan"]
    C --> D["lasercal measure<br/>patch lightness CSV"]
    D --> E["lasercal fit<br/>profile per setting"]
    E --> F["lasercal tradeoff<br/>pick a setting"]
    E --> G["lasercal verify<br/>check + refine"]
    G --> E
    E --> H["lasercal apply<br/>corrected image"]
    H --> I["XCS<br/>engrave your image"]
```

1. **`target`** makes a sheet of *coupons*, one per speed/power combination. Each coupon is a
   shuffled grid of gray patches from 0 (full power) to 255 (no burn), with ArUco markers at the
   corners and a QR code holding the coupon's settings.
2. You engrave it in XCS, giving each coupon the speed and power printed on its label.
3. You photograph or scan the result.
4. **`measure`** finds every coupon by its markers, reads its QR code, and corrects for uneven
   lighting. It then measures each patch's lightness, L\*, relative to the bare material (L\* = 100).
5. **`fit`** turns each coupon's measurements into a smooth, monotone *profile*: the curve from
   gray value to lightness, its usable range, and the inverse lookup table.
6. **`tradeoff`** compares the profiles: tonal range vs engrave time, and whether the burn depends
   only on energy density.
7. **`verify`** (optional) engraves a corrected step wedge to confirm the profile on real
   material, and refines the profile if it's off.
8. **`apply`** pre-corrects any image with a profile, ready to engrave in XCS with the same settings.

Calibration is **end to end**. We don't need to know how XCS maps pixels to power internally, as
long as calibration and production use **identical settings**.

---

## Install

Requires **Python 3.11+**.

```bash
git clone https://github.com/radioptimist/lasercal.git
cd lasercal
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e '.[dev]'            # the [dev] extra adds pytest
lasercal --version
```

Dependencies (installed automatically): numpy, scipy, opencv-contrib-python-headless (for ArUco and
QR), scikit-image, Pillow, matplotlib.

Every command has `--help`, for example `lasercal measure --help` or `lasercal verify check --help`.

---

## Quick start: try everything without a laser

The built-in simulator fakes the engraving and the photo, so you can run the whole pipeline in a
couple of minutes. These are exactly the commands that produced the files in [`examples/`](examples/).

```bash
mkdir demo && cd demo

# 1. Coupon sheet: 3 speeds x 2 powers at 100 lines/cm
lasercal target --out sweep.svg --speeds 100,200,400 --powers 30,60 --lines-per-cm 100

# 2. Fake "engrave + phone photo" (also writes the true curves to fake_photo.truth.json)
lasercal simulate --layout sweep.layout.json --out fake_photo.jpg --material basswood --capture phone

# 3. Measure every coupon in the photo
lasercal measure --image fake_photo.jpg --layout sweep.layout.json --out meas.csv --debug debug/overlay.png

# 4. Fit one profile per coupon (+ plots, summary, family chart)
lasercal fit --meas meas.csv --out profiles/basswood.json --material "basswood (simulated)"

# 5. Compare settings: tonal range vs engrave time
lasercal tradeoff --profiles profiles/basswood_c*.json --out tradeoff.png --title "basswood (simulated)"

# 6. Verify the suggested profile with a corrected step wedge
lasercal verify make  --profile profiles/basswood_c4.json --out verify.svg
lasercal simulate     --layout verify.layout.json --out verify_photo.jpg
lasercal verify check --image verify_photo.jpg --layout verify.layout.json --out verify_report.png

# 7. Correct a picture with it
lasercal apply --image ../examples/astronaut.png --profile profiles/basswood_c4.json \
               --width-mm 100 --out engrave.png --preview preview.png
```

Open the PNGs as you go. The [debug overlays](#reading-the-debug-overlays), the
[fit plots](#reading-the-fit-plot), the [tradeoff chart](#reading-the-tradeoff-chart) and the
preview are the main ways to understand what's happening.

---

## The real workflow, step by step

### Step 0: Plan your sweep

Decide these before generating anything:

| Choice | Advice |
|---|---|
| **Material** | One profile per material *and batch*. Board-to-board variation is real, so use the same sheet for calibration and production if you can. |
| **Lines/cm** | Pick the value you'll use in production (for example 100 lines/cm, i.e. 0.1 mm line spacing) and **keep it fixed**. It changes both energy density and time. The tools record it but don't sweep it. |
| **Speeds** | At least **3** (for example 100, 200, 400 mm/s), so `tradeoff` can test the energy law. Spacing them by factors of 2 works well. |
| **Powers** | 2–3 values (for example 30, 60). Start lower on materials that scorch or flare. |
| **Passes, focus, air assist** | Whatever you'll use in production. Record them (Step 6). |

Coupons take up bed space. With the defaults (32 levels × 2 repeats, 8 mm patches, 3 mm gaps) each
coupon is **91 × 127 mm**. Some example sheets (the original P2 bed is roughly 600 × 300 mm):

| Configuration | Coupon | 3 × 2 sheet |
|---|---|---|
| default (`--levels 32`) | 91 × 127 mm | 285 × 260 mm |
| `--levels 16` | 69 × 105 mm | 219 × 216 mm |
| `--levels 16 --patch-mm 6 --gap-mm 2.5` | 58 × 90 mm | 3 × 3: 185 × 283 mm |

Fewer levels save material but sample the curve more coarsely; 16 is usually enough for a first look.
Use 32 for profiles you'll print with. Keep patches **at least about 6 mm**, so the photo has
enough pixels per patch and edge effects stay out of the sampled centre.

### Step 1: Generate the coupon sheet

```bash
lasercal target --out sweep.svg --speeds 100,200,400 --powers 30,60 --lines-per-cm 100
```

```
Wrote sweep.svg
      sweep.png
      sweep.layout.json
Layout 9d4695cf: 6 coupon(s), 32 levels x 2 repeats
Sheet size: 285 x 259.6 mm   (each coupon 91 x 126.8 mm)
In XCS: set the sheet's size to exactly this (or scale it uniformly and note the factor).
Assign each coupon's patch image these Grayscale settings:
  #0  100 mm/s  30%
  #1  200 mm/s  30%
  ...
```

![Coupon sheet](examples/sweep.png)

What you get:

| File | Purpose |
|---|---|
| `sweep.svg` | **Upload this to XCS.** Each coupon's patch grid is an embedded grayscale image (`patches-0`, `patches-1`, …). Markers, QR codes and labels are vector shapes in a separate `fiducials` group. |
| `sweep.png` | The whole sheet as one bitmap, for preview, or as a fallback import if your XCS doesn't handle the SVG (see [Troubleshooting](#xcs-wont-import-the-svg-properly)). |
| `sweep.layout.json` | Exact geometry of every patch and marker. **Keep it**: `measure` needs it. |

Anatomy of a coupon:

- **Patches:** gray levels evenly spaced over 0–255, each repeated, in a **seeded random order**
  with no equal levels side by side. Wood grain, focus tilt or uneven bed height then can't line up
  with any one gray level.
- **ArUco markers** (4 per coupon, dictionary `DICT_4X4_250`). Coupon *k* uses marker IDs 4k–4k+3,
  so one photo can contain the whole sheet and each coupon identifies itself.
- **QR code:** the coupon's index, speed, power, lines/cm and a hash of the layout. `measure` uses
  it to confirm you passed the right layout file.
- **Label:** "#3  100 mm/s  60%", so you know what to set in XCS.
- **Gaps and margins:** unburned material, used as the white reference and for lighting correction.

Useful options: `--levels`, `--repeats`, `--patch-mm`, `--gap-mm`, `--seed`. Omit `--speeds` and
`--powers` for a single unlabeled coupon. The full list is in the
[command reference](#lasercal-target).

### Step 2: Set up the job in XCS

> ⚠️ This SVG import workflow hasn't yet been confirmed on a real XCS install. If something
> doesn't behave as described, see [Troubleshooting](#xcs-wont-import-the-svg-properly).

1. **Import `sweep.svg`.** Check that the size reads exactly what `target` printed (for example
   285 × 259.6 mm). If not, **type the size in**. If you scale it, scale it uniformly; that's fine,
   but write the factor down (see [Limitations](#limitations-and-open-questions)).
2. **Patch images** (`patches-0` … `patches-N`): select each one and set
   - Processing: **Engrave → Grayscale** bitmap mode (not a dither mode)
   - **Speed and power** from that coupon's label
   - **Lines/cm** as planned (the same for all coupons)
   - Passes, focus and air assist as you'll use in production
   - **Brightness, contrast and sharpness at neutral** (the defaults). Any image adjustment in XCS
     changes the curve you're measuring.
3. **Fiducials** (markers, QR codes, labels): engrave as a **vector fill** at one reliable,
   high-contrast setting. They only need to be crisp and dark; their settings don't affect the
   calibration. A fast, low-power coupon's own settings would make them too faint, which is why
   they're separate.
4. **Write the settings down.** You'll record them in the profile in Step 6.

### Step 3: Engrave

- Use a **flat, clean** piece of the exact material you'll engrave later.
- Don't move the material between coupons.
- After engraving, **gently** remove loose soot (a soft brush or a slightly damp cloth, the same way
  every time). Smoke staining between patches skews the white reference; `measure` will warn you if
  the gaps look darker than the margins.

### Step 4: Capture a photo or scan

The camera is part of the measurement, so this step matters.

**Flatbed scanner (best).** Even lighting, fixed exposure, no perspective. Scan at 300 dpi or more,
in color, with all "auto enhance", "descreen" and color-correction options **off**. Save as PNG or
TIFF (8 or 16 bit).

**Phone camera (fine if careful):**

- **Turn HDR / Smart HDR / auto-enhance off.** Phone tone mapping distorts lightness
  non-uniformly. In simulation it biases the measured curve by about **6 L\***, and checking with the
  same phone **won't catch it**, because the error cancels out.
- **Lock exposure and focus** (long-press on most phones), with the exposure set so the bare
  material is bright but not clipped.
- **Diffuse, even light:** overcast daylight, or a light box. Avoid direct lamps; glossy char
  reflects glare.
- Shoot **straight on**, with the sheet filling most of the frame. Aim for **8 or more photo pixels
  per mm** (`measure` reports this).
- Save as **JPEG** at full resolution. Convert HEIC first.

You can photograph the whole sheet at once, or coupons separately. `measure` skips coupons that
aren't in the photo.

### Step 5: Measure

```bash
lasercal measure --image photo.jpg --layout sweep.layout.json --out meas.csv --debug debug/overlay.png
```

```
Detected 24 marker(s); measured 6 coupon(s).
  #0     100 mm/s   30%  4/4 markers, reproj 0.90 px, QR ok, L* 28.3..100.1, 8.5 px/mm, gap-margin -0.01 L*
  ...
Wrote meas.csv
      meas_levels.csv
      meas.json
      debug/overlay.png
      debug/overlay_c0.png ...
```

For each coupon found, `measure`:

1. Locates its markers (at least 3 of 4) and fits the mapping from coupon millimetres to photo
   pixels.
2. Reads the QR code and checks it against the layout file.
3. Resamples the coupon onto a straight grid at 20 px/mm, **in linear light**.
4. Fits a smooth lighting model to the bare material between and around the patches, and divides
   it out. This removes lamp gradients and vignetting.
5. Samples the central 55% of each patch and reports lightness L\* (bare material = 100), a\*/b\*
   (burn color), and the spread.

#### Reading the debug overlays

**Always look at these** before trusting the numbers.

- `overlay.png`: the photo with detected markers (green, with IDs), coupon outlines (blue), sample
  boxes (yellow) and "QR ok" tags. Every yellow box must sit inside its patch.
- `overlay_c<k>.png`: each coupon straightened and lighting-corrected. Blue tint marks the pixels
  used as white reference, red boxes the sampled areas, and each patch is labeled `gray:L*`.
  Values should rise smoothly with gray, and patches beyond the firing threshold should read about 100.

#### Warnings and what to do

| Warning | Meaning | Fix |
|---|---|---|
| *pixels are clipped* | Highlights are saturated, so the white reference is wrong | Lower exposure, re-shoot |
| *gaps between patches are X L\* darker than the unburned margin* | XCS is firing the tube for white pixels, or smoke stained the surface | Clean the surface; if it persists, see [Troubleshooting](#gap-warning-xcs-firing-on-white) |
| *lighting varies Nx across the coupon* | Strong light gradient | More diffuse light |
| *background scatter* | Glare, texture or uneven light the model can't remove | Diffuse light, avoid glare |
| *marker reprojection error* | Lens distortion, or a warped or curled coupon | Shoot from further away / flatten the material |
| *only N photo px per mm* | Too little resolution | Move closer or use a higher resolution |
| *QR says layout … but the layout file is …* | Wrong `--layout` file | Use the layout that matches this sheet |

If markers aren't found at all (low contrast, damage), add `--manual` and click each missing
coupon's four marker **centres** (TL, TR, BR, BL as printed on the coupon). This needs a desktop
session with a display.

### Step 6: Fit profiles

```bash
lasercal fit --meas meas.csv --out profiles/basswood.json \
    --material "3 mm basswood ply, batch 2026-11" --software "xTool Creative Space 2.x" \
    --focus "auto" --passes 1 --capture "flatbed scan"
```

```
  #0   100 mm/s 30% 100 L/cm        usable ΔL*  67.2  (L*  32.8..100.0, g   0..173)  -> profiles/basswood_c0.json
  ...
Wrote profiles/basswood_summary.csv
Wrote profiles/basswood_family.png
```

For each coupon, `fit`:

1. Detects the **direction**: wood gets darker when burned; slate or anodized aluminum get lighter.
2. Fits the best **monotone** curve to the measurements (isotonic regression), then a smooth
   monotone interpolant through it.
3. Finds the **dead zone** (grays where the tube doesn't fire) and **saturation** (grays below
   which it can't get darker), and makes both exactly flat.
4. Determines the **usable range** between them, and builds the inverse lookup table.
5. Fits a small **physics model** as a cross-check: firing threshold, characteristic drive, steepness.

Outputs, for several coupons:

| File | Contents |
|---|---|
| `basswood_c<k>.json` | One [profile](#profile-json) per coupon (`--out basswood.json` itself for a single coupon) |
| `basswood_c<k>.png` | Its diagnostic plot |
| `basswood_summary.csv` | Usable range, zones, noise and physics parameters for every coupon |
| `basswood_family.png` | All curves, one panel per power |

The `--material`, `--software`, `--focus`, `--passes`, `--capture` and `--notes` options are only
recorded in the profile, but future-you will want them. If the layout had no speeds or powers
(a single coupon), give them with `--speed`, `--power` and `--lines-per-cm`.

#### Reading the fit plot

![Fit plot](examples/profiles/basswood_c3.png)

- **Left:** measured patches (gray dots), the isotonic fit (thin steps), the smooth profile (blue)
  and the physics model (orange, dashed). Shaded bands mark saturation and the dead zone.
  The subtitle gives the usable range ΔL\* and the repeat noise σ.
- **Right:** the correction table. It maps desired lightness (as a percentage of the usable
  range) to the gray to send to XCS. The jump at 100% is deliberate: pure white maps to gray 255,
  so the tube never flickers at its threshold in highlights.

![Family of curves](examples/profiles/basswood_family.png)

#### Clipping glossy char

The darkest burns are sometimes **glossy** and photograph *lighter* than they look, so the curve
bends back at the dark end. `fit` warns about this ("non-monotone response … consider
--clip-dark"). Refit with `--clip-dark 35`, for example, so the profile never targets anything
darker than L\* 35. `--clip-light` does the same at the light end (for example to always leave a
faint burn).

### Step 7: Choose settings with `tradeoff`

```bash
lasercal tradeoff --profiles profiles/basswood_c*.json --out tradeoff.png --title "3 mm basswood"
```

```
Reference job 100 x 100 mm. Tones use step = max(2.3 L*, 2σ).
  setting                 ΔL*     σ  tones     time  pareto
  400 mm/s, 30%          21.0  0.14   10.1     4.3m
  400 mm/s, 60%          57.8  0.22   26.1     4.3m  *
  200 mm/s, 30%          43.1  0.20   19.7     8.7m
  200 mm/s, 60%          71.8  0.18   32.2     8.7m  *
  100 mm/s, 30%          67.2  0.15   30.2    17.3m
  100 mm/s, 60%          72.3  0.10   32.4    17.3m  *
Most tones: 100 mm/s, 60% (32 tones, 17.3 min).
Suggested:  200 mm/s, 60% (32 tones = 99% of best, 8.7 min = 2.0x faster)  -> profiles/basswood_c4.json
Energy law: X0 ∝ v^-β with β = 0.149 ± 0.001 (0 = burn depends only on energy density; > 0 = slow passes lose heat).
```

- **Distinguishable tones** = 1 + ΔL\* / step, where step = max(2.3 L\*, 2σ). 2.3 is about the
  smallest lightness difference you can see; σ is the patch-to-patch noise of the material. On
  grainy wood the noise sets the step, so you don't count tones the wood can't hold.
- **Time** is an estimate for a reference job (default 100 × 100 mm; change it with
  `--job-width-mm` / `--job-height-mm`). Ratios between settings are what matter. For absolute
  minutes, compare with XCS's own estimate for the same job and adjust `--overscan-mm` (or give
  `--accel` in mm/s²).
- **Pareto frontier**: settings that no other setting beats on both time and tones.
- **Suggested**: the fastest setting with at least 90% of the best tone count (`--min-fraction`).

#### Reading the tradeoff chart

![Tradeoff](examples/profiles/basswood_tradeoff.png)

1. **Range vs time:** each setting is a point (color = speed, marker = power). The line is the
   Pareto frontier, and the circle marks the suggestion.
2. **Energy-density collapse:** every curve plotted against energy above threshold,
   (P − P_th)·lines/cm ÷ speed. If burning depended only on energy, all curves would lie on top of
   each other. Here different powers do overlap at each speed, but different speeds stay apart.
3. **Energy-law check:** the energy each coupon needs to burn, against speed, with the fitted exponent β:
   - **β ≈ 0**: power and speed trade off exactly, so a slow pass buys nothing that more power
     couldn't.
   - **β > 0**: slow passes lose heat to the surrounding wood, so high power at high speed is more
     efficient per joule.

   You need at least 3 speeds to estimate β.

### Step 8: Verify on real material (recommended)

```bash
lasercal verify make  --profile profiles/basswood_c4.json --out verify.svg
# engrave verify.svg exactly like a coupon, with the profile's settings, then photograph it
lasercal verify check --image verify_photo.jpg --layout verify.layout.json --out verify_report.png \
                      --refine profiles/basswood_c4_refined.json
```

`verify make` creates a **step wedge**: 16 evenly spaced *desired* tones, run through the profile
exactly as `apply` would. Fractional grays are dithered within each patch, so each patch's average
is exact. The coupon is labeled `VERIFY #60`, and its marker IDs (240–243) can't collide with sweep
coupons, so both can share a photo. The profile is embedded in `verify.layout.json`, so `check`
needs nothing else.

`verify check` measures the wedge and compares every step with its target:

```
PASS: max |dev| 0.26 L* (tolerance 2.3), RMS 0.12, R² 1.0000, slope 0.998, offset -0.02
```

It passes when every step is within max(2.3 L\*, 2σ). On a fail it names the kind of error:

| Diagnosis | Likely cause |
|---|---|
| **uniform offset** | Lighting or exposure differs from calibration, or a different board |
| **range scaled** (slope ≠ 1) | The material responds more or less strongly: batch, focus, or tube drift |
| **curve shape** | The curve itself is off somewhere |

`--refine` writes a corrected profile. It measures how far each wedge step missed, smoothly
corrects the whole curve by that amount, and refits. Then `verify make` + `verify check` again with
the refined profile.

![Verification report](examples/verify/batch2_report.png)

*Simulated example: a board 30% less sensitive than the calibrated one fails by 12 L\*. After one
`--refine` it passes at 0.7 L\* (see `examples/verify/`).*

### Step 9: Correct and engrave your images

```bash
lasercal apply --image portrait.jpg --profile profiles/basswood_c4.json \
               --width-mm 100 --out engrave.png --preview preview.png
```

```
Wrote engrave.png  (1000 x 1000 px, 10 px/mm = 254 DPI)
      preview.png
Tones mapped into L* 28.2..100.0 (gray 8..214).
In XCS:
  size      100.00 x 100.00 mm  (type it in; don't rely on DPI)
  mode      Grayscale; brightness/contrast/sharpness at neutral (as during calibration)
  settings  200 mm/s 60% 100 L/cm, 1 pass(es)  [material: 3 mm basswood]
```

What `apply` does, in order (the order matters because the correction is nonlinear):

1. Converts to **CIE lightness**. Color is handled properly, transparency becomes "don't burn", and
   phone rotation is applied.
2. **Resizes to the final physical size first**, averaging in linear light. The default resolution
   is the profile's lines/cm (1 pixel = 1 scan line), so XCS has no reason to resample.
3. Maps tones evenly into the material's usable range (optionally through levels and gamma).
4. Inverts the profile.
5. Adds a little seeded **dither** so there's no banding, and saves an 8-bit PNG.

Then in XCS: import the PNG, **type in the printed size**, choose Grayscale mode, use the profile's
speed, power and lines/cm, and leave all image adjustments at neutral.

**Tone controls:**

| Option | Effect |
|---|---|
| `--auto-levels` | Stretch the image's own 0.5–99.5 percentile range to the material's full range. Good for flat photos. |
| `--black L` / `--white L` | Input lightness mapped to the darkest / lightest tone (defaults 0 / 100). |
| `--gamma G` | >1 darkens midtones, <1 lightens them. Applied after levels. |
| `--px-per-mm` | Override the output resolution (you'll get a note if it doesn't match the profile's lines/cm). |
| `--dither none` | Disable dithering (not recommended). |

The **preview** shows your image, the *predicted* engraving without correction, the predicted
engraving with correction, and the tone curves. Remember the corrected version has the material's
range, not your screen's: it looks flatter than the original on screen because its tones are
*evenly spaced*, not clipped.

---

## Command reference

Every command prints a summary and the next thing to do. Defaults are shown in brackets.

### `lasercal target`

Generate a coupon sheet.

| Option | Description |
|---|---|
| `--out PATH` | Output; writes `.svg`, `.png` and `.layout.json` [`target.svg`] |
| `--speeds LIST` | Comma list of speeds in mm/s; one coupon column each |
| `--powers LIST` | Comma list of powers in %; one coupon row each |
| `--lines-per-cm N` | The lines/cm you'll use (recorded in the label, QR and layout) |
| `--levels N` | Gray levels evenly spanning 0–255, both ends included [32] |
| `--repeats N` | Copies of each level per coupon [2] |
| `--patch-mm`, `--gap-mm` | Patch size and gap [8, 3] |
| `--marker-mm`, `--quiet-mm` | Marker size and white margin [10, 3] |
| `--px-per-mm N` | Bitmap resolution [10 = 254 DPI] |
| `--seed N` | Shuffle seed [0] |
| `--no-qr`, `--no-label` | Omit the QR code / settings label |

### `lasercal measure`

Measure an engraved sheet from a photo or scan.

| Option | Description |
|---|---|
| `--image PATH` | Photo or scan (JPEG/PNG/TIFF, 8 or 16 bit) — required |
| `--layout PATH` | The `.layout.json` from `target` — required |
| `--out PATH` | Per-patch CSV; also writes `<stem>_levels.csv` and `<stem>.json` [`meas.csv`] |
| `--debug PATH` | Write overlay images (overview + `<stem>_c<k>` per coupon) |
| `--coupons LIST` | Only these coupon indices [all found] |
| `--manual` | Click marker centres for coupons that weren't detected |
| `--rect-px-per-mm N` | Resampling resolution [20] |
| `--sample-frac F` | Central fraction of each patch to sample [0.55] |
| `--flat-degree N` | Polynomial degree of the lighting model [2] |

### `lasercal fit`

Fit tone curves and write profiles.

| Option | Description |
|---|---|
| `--meas PATH` | Per-patch CSV from `measure` — required |
| `--out PATH` | Profile path; with several coupons writes `<stem>_c<k>.json`, `_summary.csv`, `_family.png` [`profile.json`] |
| `--coupons LIST` | Only these coupons [all] |
| `--clip-dark L` / `--clip-light L` | Limit the usable range to L\* ≥ / ≤ this |
| `--tol L` | Plateau tolerance in L\* [from repeat noise: max(0.5, 2.5σ/√n)] |
| `--no-plot` | Skip plots |
| `--material`, `--machine`, `--software`, `--focus`, `--passes`, `--capture`, `--notes` | Metadata recorded in the profile |
| `--speed`, `--power`, `--lines-per-cm` | Settings for coupons that have none recorded |

### `lasercal tradeoff`

Compare settings by tonal range and engrave time.

| Option | Description |
|---|---|
| `--profiles P1 P2 …` | Profiles from `fit` (one per setting) — required |
| `--out PATH` | Plot; also writes a `.csv` with the same stem [`tradeoff.png`] |
| `--job-width-mm`, `--job-height-mm` | Reference job size for time estimates [100, 100] |
| `--overscan-mm N` | Extra travel per line end [2] |
| `--accel A` | Head acceleration in mm/s² (replaces overscan) |
| `--jnd L` | Smallest visible L\* step [2.3] |
| `--min-fraction F` | Suggest the fastest setting with at least this fraction of the best tone count [0.9] |
| `--title TEXT` | Plot title suffix, for example the material |

### `lasercal verify make` / `lasercal verify check`

| `verify make` option | Description |
|---|---|
| `--profile PATH` | Profile to verify — required |
| `--out PATH` | Output (`.svg`, `.png`, `.layout.json`) [`verify.svg`] |
| `--steps N`, `--repeats N` | Wedge steps and copies of each [16, 2] |
| `--index N` | Coupon index; marker IDs 4N–4N+3 [60] |
| `--patch-mm`, `--gap-mm`, `--px-per-mm`, `--seed` | As for `target` (px/mm defaults to the profile's lines/cm ÷ 10) |

| `verify check` option | Description |
|---|---|
| `--image PATH` | Photo or scan of the engraved wedge — required |
| `--layout PATH` | The `.layout.json` from `verify make` — required |
| `--out PATH` | Report plot; also writes a `.json` summary [`verify_report.png`] |
| `--refine PATH` | Also write a refined profile here |
| `--debug PATH` | Measurement overlays |
| `--jnd L` | Tolerance floor in L\* [2.3] |

### `lasercal apply`

Pre-correct an image.

| Option | Description |
|---|---|
| `--image PATH` | Any image Pillow can read — required |
| `--profile PATH` | Profile from `fit` — required |
| `--width-mm` / `--height-mm` | Engraved size (give one to keep the aspect ratio, or both) — at least one required |
| `--out PATH` | Output PNG [`engrave.png`] |
| `--px-per-mm N` | Output resolution [profile lines/cm ÷ 10, else 10] |
| `--black`, `--white`, `--gamma`, `--auto-levels` | Tone controls (see [Step 9](#step-9-correct-and-engrave-your-images)) [0, 100, 1, off] |
| `--dither {tpdf,none}` | Dither before quantizing [tpdf] |
| `--seed N` | Dither seed [0] |
| `--preview PATH` | Before/after prediction image |

### `lasercal simulate`

See [The simulator](#the-simulator).

---

## The simulator

`lasercal simulate` renders what an engraved layout (sweep or verify) would look like, then what a
camera would record. It also writes `<out>.truth.json` with each coupon's **true** curve and the
exact millimetre-to-pixel mapping. It's used by the tests and is handy for:

- trying the workflow before burning material,
- seeing how capture problems (HDR, glare, low resolution) affect results,
- exploring "what if" physics: a higher firing threshold, a slower tube, a less sensitive batch.

```bash
lasercal simulate --layout sweep.layout.json --out fake.jpg \
    --material basswood --capture phone --seed 0
```

**What it models:**

- **Engraving:**
  - XCS maps gray to power linearly.
  - The tube has a firing threshold, and its output rises linearly above it.
  - The tube's output lags the command (first order), smearing alternately as the head scans in
    both directions.
  - Burn is a saturating function of energy density, with a speed-efficiency exponent β.
  - Wood grain modulates both the color and how easily the wood burns.
  - Char is brown.
- **Capture:** lamp gradient, perspective (phone) or flat (scan), vignetting, blur,
  signal-dependent noise, a tone curve, 8-bit quantization and JPEG compression.

| Option | Description [default] |
|---|---|
| `--layout PATH` | Layout from `target` or `verify make` — required |
| `--out PATH` | Output `.jpg` or `.png` [`fake_photo.jpg`] |
| `--material` | `basswood`, `plywood`, or `slate` (gets *lighter* when burned) [basswood] |
| `--capture` | `phone`, `phone-hdr` (adds phone-style tone mapping), or `scan` [phone] |
| `--seed N` | Noise/texture seed [0] |
| `--threshold-pct P` | Tube firing threshold, % power [10] |
| `--xcs-min-power-pct P` | Power XCS commands for white pixels (tests the gap warning) [0] |
| `--e0 E` | Burn energy scale, J/mm² [0.5; raise it for a less sensitive board] |
| `--k K` | Burn steepness [1.5] |
| `--beta B` | Speed-efficiency exponent [0.15; 0 = pure energy law] |
| `--tau-ms T` | Tube response time, ms [1] |

The parameters are plausible guesses for a 55 W glass tube, not measurements. Once real data
exists they can be tuned to match.

---

## File formats

All files are plain JSON or CSV. L\* is always *relative*: bare material = 100.

### Layout JSON (`*.layout.json`)

Written by `target` and `verify make`; read by `measure`, `simulate` and `verify check`.

- `layout_hash`: short hash of the geometry (also in every QR code)
- `spec`: every option used to generate it (so it can be regenerated)
- `sheet_size_mm`
- `coupon`: the geometry shared by all coupons, in coupon-local mm (`size_mm`, `grid_rect`,
  `markers[]` with `corners_mm`, `patches[]` with `id`, `level` (gray), `rect`, `center_mm`
  (plus `t`, the desired tone, on verify coupons), `qr_rect`, `label_rect`)
- `coupons[]`: `index`, `offset_mm` on the sheet, `marker_ids`, `settings`
  (`speed_mm_s`, `power_pct`, `lines_per_cm`), `qr_payload`
- `verify` (verify layouts only): steps, desired tones, grays, targets, and the full embedded profile

### Measurement CSVs

`meas.csv`, one row per patch:

| Column | Meaning |
|---|---|
| `coupon`, `speed_mm_s`, `power_pct`, `lines_per_cm` | Which coupon, and its settings |
| `patch_id`, `level` | Patch and the gray it was engraved with |
| `L`, `a`, `b` | Median relative L\*, and a\*/b\* relative to the material's own white |
| `L_mad` | Robust spread of L\* within the patch (1.4826 × MAD) |
| `n_px` | Pixels sampled |
| `x_mm`, `y_mm` | Patch centre on the coupon |

`meas_levels.csv` aggregates the repeats: `L` (mean), `L_sd` (SD across repeats), `L_mad`, `a`,
`b`, `n_patches`.

`meas.json` holds per-coupon diagnostics: markers used, reprojection error, photo px/mm, QR
contents and match, gap-minus-margin L\*, background scatter, lighting range, clipped fraction,
the homography, and warnings.

### Profile JSON

Written by `fit` (and `verify check --refine`); read by `apply`, `tradeoff` and `verify`.

```jsonc
{
  "schema_version": 1,
  "metadata": { "machine": "...", "software": "...", "mode": "grayscale", "material": "...",
                "power_pct": 60, "speed_mm_s": 200, "lines_per_cm": 100, "passes": 1,
                "focus": "...", "capture": "...", "date": "2026-11-28", "notes": "...",
                "coupon": 4, "layout_hash": "9d4695cf", "source": {...},
                "refinement": {...} },                    // only on refined profiles
  "direction": "darkens",                                 // or "lightens"
  "measurements": [ {"level": 0, "L": 28.2, "L_sd": 0.2, "n": 2}, ... ],
  "forward_curve": { "g": [0, 1, ..., 255], "L": [...] }, // smooth profile at every gray
  "knots": { "g": [...], "L": [...] },
  "zones": { "saturation_g": [0, 8], "dead_zone_g": [214, 255] },
  "usable_range": { "L_min": 28.2, "L_max": 100.0, "g_min": 8, "g_max": 214, "dL": 71.8,
                    "clipped": {} },
  "noise": { "repeat_sd_L": 0.18, "plateau_tol_L": 0.5 },
  "fit_quality": { "rmse_L": 0.04, "max_abs_resid_L": 0.12,
                   "parametric": { "u_th": 0.165, "u0": 0.25, "k": 1.51, "B": 0.95, "Yw": 1.0,
                                   "g_threshold": 213, "rmse": 0.16 } },
  "lut": { "description": "...", "values": [ /* 256 floats */ ] },
  "warnings": []
}
```

The **LUT** maps desired normalized lightness *i*/255 (0 = darkest the material can do,
255 = lightest) to the gray to send to XCS. `apply` uses `forward_curve` directly for full
precision; the LUT is there for other tools.

### Other outputs

- `<stem>_summary.csv` (fit): per coupon `L_min`, `L_max`, `dL`, `g_min`, `g_max`, `repeat_sd_L`,
  `rmse_L`, `g_threshold`, `u0`, `k`, `profile`.
- `tradeoff.csv`: per setting `dL`, `tones`, `job_seconds`, `pareto`, `X0`, `profile`.
- `verify_report.json`: `summary` (pass, deviations, R², slope, tolerance, diagnosis) and per-step
  `t`, `g`, `L_target`, `L_mean`, `L_sd`, `n`.
- `*.truth.json` (simulate): model parameters, camera parameters, the homography, and `L_true` for
  every gray, per coupon.

---

## Troubleshooting

### XCS won't import the SVG properly

The SVG embeds each patch grid as a base64 PNG `<image>`. If XCS drops the images or doesn't let
you set grayscale mode on them:

1. Import **`sweep.png`** instead. It's the whole sheet (patches plus markers) as one grayscale
   bitmap, at the same size.
2. Engrave it in Grayscale mode. The catch: a single bitmap can only have **one** speed/power
   setting. Either generate one coupon per setting (`lasercal target --speeds 200 --powers 60`,
   one file per combination), or split the PNG in an image editor.
3. Markers engraved in grayscale at the coupon's own setting may come out faint at fast or
   low-power settings. If detection fails, use `--manual`.

Please open an issue describing what your XCS version does.

### No coupons found

- Check the debug overview: are green marker outlines drawn? If not, the markers are too faint,
  blurred or glared. Re-shoot, or use `--manual`.
- Make sure `--layout` belongs to this sheet (the QR check will tell you if any coupon is found).
- Very low resolution: aim for 8 or more photo pixels per mm.

### Gap warning: XCS firing on white

If gaps inside the patch grid read darker than the margins outside it, XCS may be commanding some
power even for white (255) pixels. Profiles are still correct, because measurement uses the
*margins* as white. But it means XCS never truly leaves white areas untouched. Clean the surface
first to rule out smoke staining.

### Usable range is tiny / "the laser barely marks the material"

Too little energy at that setting: lower the speed or raise the power. That coupon is still
useful data for `tradeoff`.

### The fit says "non-monotone response … consider --clip-dark"

The darkest patches read lighter than mid-dark ones, usually because of glossy char reflecting
light. Refit with `--clip-dark` set just above where the curve bends back, and use more diffuse
lighting when you shoot.

### Corrected image looks flat

Expected: it's mapped into the material's real range (for example L\* 28–100). Use `--auto-levels`
or `--black`/`--white` to make better use of it, or pick a setting with more range.

### Verification fails with a uniform offset

Usually capture conditions: the calibration and verification photos were shot under different
light or exposure. Re-shoot both the same way (a scanner avoids this), or `--refine`.

### iPhone photos

iPhones save in Display P3 and HEIC. Export or convert to JPEG. P3 is read as sRGB, which slightly
misweights color in the lightness calculation; this is minor for brown burns, but a scanner avoids it.

---

## The math, briefly

Full derivations are in each module's docstring.

- **Lighting correction** ([`measure.py`](lasercal/measure.py)). Lighting multiplies reflectance,
  so the bare material is modeled as log Y(u,v) = Σ c<sub>ij</sub> u<sup>i</sup>v<sup>j</sup> + δ·1[gap].
  This is a low-order polynomial, fit robustly (iteratively reweighted least squares with Tukey's
  biweight). The term δ measures the gap-vs-margin white difference without biasing the lighting fit.
- **Profile fit** ([`fit.py`](lasercal/fit.py)):
  - Weighted pool-adjacent-violators (the exact L2 projection onto monotone sequences).
  - Plateau merging within max(0.5, 2.5σ/√n).
  - A PCHIP (Fritsch–Carlson) interpolant through the block knots, which is monotone with no overshoot.
  - Inversion restricted to the usable range.
- **Physics model** (fit + tradeoff). With u = 1 − g/255 (the commanded power fraction):
  - Burn fraction: D = 1 − exp(−((u − u<sub>th</sub>)/u<sub>0</sub>)<sup>k</sup>)
  - Lightness: L = L\*(Y<sub>w</sub>(1 − B·D))
  - In `tradeoff`, one joint fit across all coupons shares B, k and the threshold, with the energy
    scale X(v) = X<sub>ref</sub>·(v/100)<sup>−β</sup>.
- **Apply** ([`apply.py`](lasercal/apply.py)):
  - Lanczos resize of linear luminance.
  - L<sub>target</sub> = L<sub>min</sub> + (L<sub>max</sub> − L<sub>min</sub>)·t.
  - g = f<sup>−1</sup>(L<sub>target</sub>).
  - TPDF dither (two ±0.5 LSB uniforms), then rounding.
- **Verify** ([`verify.py`](lasercal/verify.py)). Residuals r<sub>i</sub> = L̄<sub>i</sub> − f(g<sub>i</sub>)
  are interpolated with PCHIP and held constant beyond the wedge; then f<sub>new</sub> = f + r,
  refit monotone.

## Limitations and open questions

- **Not yet validated on real engravings.** Everything is tested against the simulator. Real wood is
  noisier, char can be glossy, and phones process images.
- **XCS internals are unverified:** how it maps gray to power (an assumption that doesn't matter,
  because calibration is end to end), whether it honours PNG DPI (so always type the size in),
  how it resamples, and whether it fires on white pixels (`measure` checks).
- **Feature size.** Calibration uses large (about 8 mm) patches. Fine detail may engrave differently:
  heat spreads, and the tube can't follow rapid power changes, especially at high speed.
- **Scaling the sheet** in XCS is fine for measurement (coupons are located by their markers), but
  the profile applies to the scale it was engraved at.
- **Settings are part of the profile.** A different lines/cm, focus, number of passes, or XCS image
  adjustment means you need a new calibration.
- **Possible future work:** pre-dithered output at 1 pixel = 1 scan line, calibrated with the same
  loop, to account for dot gain; a resolution test target; a phone app.

---

## Development

```bash
pip install -e '.[dev]'
pytest                 # 64 tests, about a minute
```

```
lasercal/
  color.py      sRGB ↔ linear ↔ XYZ (D65) ↔ CIELAB
  target.py     coupon sheets: layout, ArUco/QR fiducials, SVG/PNG rendering
  simulate.py   engrave + capture forward model with ground truth
  measure.py    marker registration, rectification, flat-field, patch sampling
  fit.py        monotone curve fit, zones, inverse, physics model
  profile.py    profile JSON schema, read/write, inverse
  tradeoff.py   tones vs time, Pareto frontier, joint energy-law fit
  apply.py      image pre-correction
  verify.py     step-wedge verification and refinement
  plots.py      diagnostic plots
  cli.py        the `lasercal` command
tests/          unit tests + simulated end-to-end round trips
examples/       outputs of the quick start (the debug overlays aren't committed)
```

Issues and pull requests are welcome, especially **real-world results**: your machine, material,
settings, and whether the verification passes.

## License

MIT. See [LICENSE](LICENSE). The example portrait (`examples/astronaut.png`) is a NASA photograph
in the public domain, distributed with scikit-image.
