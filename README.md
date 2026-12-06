# lasercal

**Grayscale calibration for laser engravers.** Engrave a small test sheet, photograph it, and
`lasercal` measures how your material actually responds to each gray level. It then pre-corrects
your images so they engrave with **evenly spaced, predictable tones**. Sweep a few speeds or line
densities, and it shows how much tonal range each setting gives you.

Developed for an **xTool P2 (55 W glass CO2 tube)** with **xTool Creative Space (XCS)** in Grayscale
mode. Nothing in it is xTool-specific beyond the defaults, so it should carry over to other machines
with a grayscale raster mode.

![Predicted engraving with and without correction](examples/astronaut_preview.png)

> **Status:** every command works end to end and is covered by tests, including full
> *target → simulated engraving → photo → measure → fit → verify* round trips. **Two real burns** on
> maple (xTool P2) have been measured, and they taught us a lot (see
> [Lessons from the real burns](#lessons-from-the-real-burns)). Profiles from real material are not
> yet validated with `verify`, so treat early results as part of the experiment, and please report
> what you find.

---

## Contents

1. [Why calibrate?](#why-calibrate)
2. [How it works](#how-it-works)
3. [Install](#install)
4. [Quick start: try everything without a laser](#quick-start-try-everything-without-a-laser)
5. [The real workflow, step by step](#the-real-workflow-step-by-step)
   - [Step 0: Plan your sweep](#step-0-plan-your-sweep)
   - [Step 1: Generate the test sheet](#step-1-generate-the-test-sheet)
   - [Step 2: Set up the job in XCS](#step-2-set-up-the-job-in-xcs)
   - [Step 3: Engrave](#step-3-engrave)
   - [Step 4: Capture a photo or scan](#step-4-capture-a-photo-or-scan)
   - [Step 5: Measure](#step-5-measure)
   - [Step 6: Fit profiles and choose a setting](#step-6-fit-profiles-and-choose-a-setting)
   - [Step 7: Verify on real material (recommended)](#step-7-verify-on-real-material-recommended)
   - [Step 8: Correct and engrave your images](#step-8-correct-and-engrave-your-images)
6. [Command reference](#command-reference)
7. [The simulator](#the-simulator)
8. [File formats](#file-formats)
9. [Troubleshooting](#troubleshooting)
10. [Lessons from the real burns](#lessons-from-the-real-burns)
11. [The math, briefly](#the-math-briefly)
12. [Limitations and open questions](#limitations-and-open-questions)
13. [Development](#development)

---

## Why calibrate?

Send a gray ramp to a laser and the result is anything but a ramp:

- **The light end.** Two opposite things can happen. A glass CO2 tube doesn't lase below a firing
  threshold, so light grays could come out as bare material (a dead zone). Or, as on our first real
  burn in XCS, the software fires hard on *every* gray except pure white, so even the lightest gray
  burns quite dark and the pale tones can't be reached.
- **Saturation.** Past a certain energy the char can't get any darker, so the darkest grays all merge.
- **A nonlinear middle.** In between, the burn follows a curved, material-specific response.

So an uncorrected photo engraves with blown highlights, crushed shadows and uneven midtones (the
orange curve in the image above). `lasercal` measures that response and inverts it. Your image's tones are
spread evenly across whatever range the material can actually produce (the blue line).

**What about speed?** Darkness depends mostly on energy per area, roughly
power × lines/cm ÷ speed. Halving the speed and doubling the power land in about the same place,
and the faster version finishes sooner. So slowing down mainly helps when you're already at the
highest power you're willing to run (glass tubes last longer below about 70–80%) and still want
darker blacks. Speed and lines/cm are your choice; `lasercal` tells you how many distinguishable
tones each choice gives you on your material.

## How it works

```mermaid
flowchart LR
    A["lasercal target<br/>test sheet SVG"] --> B["XCS<br/>engrave the sheet"]
    B --> C["phone photo<br/>or flatbed scan"]
    C --> D["lasercal measure<br/>patch lightness CSV"]
    D --> E["lasercal fit<br/>profile per setting"]
    E --> F["lasercal verify<br/>(optional check)"]
    E --> G["lasercal apply<br/>corrected image"]
    G --> H["XCS<br/>engrave your image"]
```

1. **`target`** makes one small *test sheet*: a numbered block of gray patches for each setting you
   want to try, from 0 (full power) to 255 (no burn), inside one shared frame with an ArUco marker
   in each corner and a small QR code. (In option names and output files, a block is called a
   *coupon*.)
2. You engrave it in XCS, giving each block the settings that `target` printed for its number.
3. You photograph or scan the result.
4. **`measure`** finds the sheet by its markers, checks its QR code, corrects for uneven lighting,
   and reads every block. It then measures each patch's lightness, L\*, relative to the bare material (L\* = 100).
5. **`fit`** turns each block's measurements into a smooth, monotone *profile*: the curve from
   gray value to lightness, its usable range, how many tones it holds, and the inverse lookup table.
6. **`verify`** (optional) engraves a corrected step wedge to confirm a profile on real material.
7. **`apply`** pre-corrects any image with a profile, ready to engrave in XCS with the same settings.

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
minute. These are exactly the commands that produced the files in [`examples/`](examples/).

```bash
mkdir demo && cd demo

# 1. A test sheet with three blocks: 100, 200 and 400 mm/s at 60% power, 100 lines/cm
lasercal target --out sweep.svg --speeds 100,200,400 --powers 60 --lines-per-cm 100

# 2. Fake "engrave + phone photo" (also writes the true curves to fake_photo.truth.json)
lasercal simulate --layout sweep.layout.json --out fake_photo.jpg --material basswood --capture phone

# 3. Measure every block in the photo
lasercal measure --image fake_photo.jpg --layout sweep.layout.json --out meas.csv --debug overlay.jpg

# 4. Fit one profile per block (+ plots, summary, family chart)
lasercal fit --meas meas.csv --out profiles/basswood.json --material "basswood (simulated)"

# 5. Verify the 200 mm/s profile with a corrected step wedge
lasercal verify make  --profile profiles/basswood_c1.json --out verify.svg
lasercal simulate     --layout verify.layout.json --out verify_photo.jpg
lasercal verify check --image verify_photo.jpg --layout verify.layout.json --out verify_report.png

# 6. Correct a picture with it
lasercal apply --image ../examples/astronaut.png --profile profiles/basswood_c1.json \
               --width-mm 100 --out engrave.png --preview preview.png
```

Open the images as you go. The [debug overlay](#check-the-debug-overlay), the
[fit plots](#reading-the-fit-plot) and the preview are the main ways to understand what's happening.

---

## The real workflow, step by step

### Step 0: Plan your sweep

Decide these before generating anything:

| Choice | Advice |
|---|---|
| **Material** | One profile per material *and batch*. Board-to-board variation is real, so use the same sheet for calibration and production if you can. |
| **Power** | Usually **one** value: the highest you're comfortable running. Glass tubes last longer below about 70–80%. |
| **Speeds** | 2–4 values, for example 100, 200, 400 mm/s. Spacing them by factors of 2 works well. |
| **Lines/cm** | Usually one value. You can sweep it too (for example `--lines-per-cm 80,100,140`). It changes both darkness and time. |
| **Passes, focus, air assist** | Whatever you'll use in production. Record them (Step 6). |

`target` makes one block for every combination of the speeds, powers and lines/cm you list:
**one column per speed, one row per power × lines/cm**, all inside one shared frame.

By default each block has 20 gray levels, each engraved once, in 4 mm patches with 1.5 mm gaps:
**26 × 26 mm per block**. The frame adds markers and a QR code once per sheet, not per block.

| Option | One block | 3 speeds | 3 speeds × 2 lines/cm |
|---|---|---|---|
| default | 26 × 26 mm | 88 × 51.5 mm | 88 × 80.5 mm |
| `--levels 16` | 26 × 20.5 mm | 88 × 46 mm | 88 × 69.5 mm |
| `--levels 32` | 31.5 × 31.5 mm | 104.5 × 57 mm | 104.5 × 91.5 mm |
| `--repeats 2` | 37 × 31.5 mm | 121 × 57 mm | 121 × 91.5 mm |
| `--patch-mm 6 --gap-mm 2` | 38 × 38 mm | 124 × 63.5 mm | 124 × 104.5 mm |

In simulation, the defaults recover the true curve to about 1 L\* (half a visible step). Use
`--levels 32` for a finer curve, `--gray-range LO,HI` to spend all the levels on one part of it, or
`--values` to choose exact grays (for example, dense near white). Use bigger patches
(`--patch-mm 6`) if you engrave **very fast** (about 400 mm/s and up): the tube can't change power
instantly, which blurs each patch's edges by a fraction of a millimetre, and bigger patches keep the
measured centre clear of that.

### Step 1: Generate the test sheet

```bash
lasercal target --out sweep.svg --speeds 100,200,400 --powers 60 --lines-per-cm 100
```

```
Wrote sweep.svg
      sweep.png
      sweep.layout.json
Layout 4f776ffe: 3 block(s), 20 levels x 1 repeat(s)
Sheet size: 88 x 51.5 mm   (each block 26 x 26 mm)
Blocks #0..#2, sheet marker IDs 0..3. Sheets with different --first-coupon numbers can share one photo.
In XCS: set the sheet's size to exactly this (or scale it uniformly and note the factor).
Set each block's patch image (patches-N) to Grayscale with these settings:
  #0  100 mm/s  60%  100 L/cm
  #1  200 mm/s  60%  100 L/cm
  #2  400 mm/s  60%  100 L/cm
```

![Test sheet](examples/sweep.png)

What you get:

| File | Purpose |
|---|---|
| `sweep.svg` | **Upload this to XCS.** Each block is an embedded grayscale image (`patches-0`, `patches-1`, …). The markers, QR code and block numbers are vector shapes in a separate `fiducials` group. |
| `sweep.png` | The whole sheet as one bitmap, for preview, or as a fallback import (see [Troubleshooting](#xcs-wont-import-the-svg-properly)). |
| `sweep.layout.json` | Exact geometry and settings of every block. **Keep it**: `measure` needs it. |

Anatomy of a sheet:

- **Blocks:** one per setting. Gray levels are evenly spaced over 0–255, each engraved once, in a
  **seeded random order** with no equal levels side by side. Wood grain, focus tilt or uneven bed
  height then can't line up with any one gray level. (Patches at 255 are "no burn", so they look
  like empty cells.)
- **Block numbers:** each block's number is engraved small in its top-left cell. `target` prints
  which settings go with which number.
- **One frame per sheet:** an ArUco marker in each corner (dictionary `DICT_4X4_250`). A sheet whose
  first block is number *k* uses marker IDs 4k–4k+3.
- **QR code** (one per sheet): the sheet's first block number and the layout's ID. `measure` uses it
  to confirm you passed the right layout file.
- **Gaps and margins:** unburned material, used as the white reference and for lighting correction.

**Making a second sheet?** Give it a different `--first-coupon` number, for example 3 if the first
sheet's blocks are #0–2. Its markers then don't collide with the first sheet's, so both can be engraved
on one board and share one photo. (The verify wedge uses #60.)

The full option list is in the [command reference](#lasercal-target).

### Step 2: Set up the job in XCS

> ⚠️ This SVG import workflow hasn't yet been confirmed on a real XCS install. If something
> doesn't behave as described, see [Troubleshooting](#xcs-wont-import-the-svg-properly).

`lasercal` doesn't control the laser. The SVG can't carry speed or power, so **you set them in XCS**,
block by block, from the legend `target` printed.

1. **Import `sweep.svg`.** Check that the size reads exactly what `target` printed (for example
   88 × 51.5 mm). If not, **type the size in**. If you scale it, scale it uniformly; that's fine,
   but write the factor down (see [Limitations](#limitations-and-open-questions)).
2. **Patch images** (`patches-0` … `patches-N`): select each one and set
   - Processing: **Engrave → Grayscale** bitmap mode (not a dither mode)
   - **Speed, power and lines/cm** for that block's number
   - Passes, focus and air assist as you'll use in production
   - **Brightness, contrast and sharpness at neutral** (the defaults). Any image adjustment in XCS
     changes the curve you're measuring.

   Tick each block off as you go. A swapped setting can't be detected later: the data would just be
   filed under the wrong settings.
3. **Fiducials** (markers, QR code, block numbers): engrave as a **vector fill** at one setting that burns
   **dark, not deep**, for example your slowest coupon's speed and power. Their settings don't affect
   the calibration; they only need high contrast. Pale markers with shadowed edges are hard to detect,
   and QR codes then don't decode at all.
4. **Write the settings down.** You'll record them in the profile in Step 6.

### Step 3: Engrave

- Use a **flat, clean** piece of the exact material you'll engrave later.
- Don't move the material during the job.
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
- **Diffuse, even light:** shade, overcast daylight, or a light box. **No direct sun or lamps:**
  the laser cuts real depth into the patches, so low-angle light casts shadows inside them, and glossy
  char reflects glare. Keep your own shadow off the sheet.
- Shoot **straight on**, with the sheet filling most of the frame. Aim for **8 or more photo
  pixels per mm** (`measure` reports this).
- Save as **JPEG** at full resolution. Convert HEIC first.

**Several sheets can share one photo** if they have different `--first-coupon` numbers (Step 1):
run `measure` once per sheet, each with its own layout file.

### Step 5: Measure

```bash
lasercal measure --image photo.jpg --layout sweep.layout.json --out meas.csv --debug overlay.jpg
```

```
Sheet found: 4/4 markers, QR ok, 27.8 px/mm, gap-margin -0.12 L*. Measured 3 block(s):
  #0   100 mm/s 60% 100 L/cm    L* 27.4..100.1
  #1   200 mm/s 60% 100 L/cm    L* 28.2..100.1
  #2   400 mm/s 60% 100 L/cm    L* 42.9..100.2
Wrote meas.csv
      meas_levels.csv
      meas.json
      overlay.jpg
```

`measure`:

1. Locates the sheet's markers (at least 3 of 4) and fits the mapping from sheet millimetres to
   photo pixels. Pale, low-contrast markers are handled: if the standard detector misses some, it retries
   with wider thresholds, the blue channel and smoothing, keeping only marker IDs that exist in the
   layout.
2. Resamples the sheet onto a straight grid at 20 px/mm, **in linear light**.
3. **Finds each block by its own pattern of patches.** A smudged or missing marker, or a sheet that
   isn't quite flat, can leave a block a millimetre or two from where the markers predict, so each
   block is measured where its pattern actually is (searching ±5 mm). Shifts over 1 mm are reported.
4. Checks the QR code against the layout file.
5. Fits a smooth lighting model to the bare material between and around the patches, and divides
   it out. This removes lamp gradients and vignetting.
6. Samples the central 45% of each patch of each block and reports its lightness L\* (bare
   material = 100) and the spread.

#### Check the debug overlay

**Always look at it** before trusting the numbers: detected markers (green, with IDs), sheet and block outlines
(blue), sample boxes (yellow), and "QR ok" tags. Every yellow box must sit inside its patch.

![Measurement overlay](examples/sweep_overlay.jpg)

#### Warnings and what to do

| Warning | Meaning | Fix |
|---|---|---|
| *pixels are clipped* | Highlights are saturated, so the white reference is wrong | Lower exposure, re-shoot |
| *gaps between patches are X L\* darker than the unburned margin* | XCS is firing the tube for white pixels, or smoke stained the surface | Clean the surface; if it persists, see [Troubleshooting](#gap-warning-xcs-firing-on-white) |
| *lighting varies Nx across the sheet* | Strong light gradient | More diffuse light |
| *background scatter* | Glare, texture or uneven light the model can't remove | Diffuse light, avoid glare |
| *markers disagree by X mm* | Lens distortion, or a warped or curled sheet | Shoot from further away / flatten the material |
| *block #N found X mm from where the markers put it* | A smudged or missing marker, or a sheet that isn't flat. The block was measured where it was found | Usually fine; clean the markers if it's large |
| *block #N couldn't be located by its pattern* | The block was measured where the markers put it, which may be off | Check the overlay; re-shoot |
| *only N photo px per mm* | Too little resolution | Move closer or use a higher resolution |
| *QR says layout … but the layout file is …* | Wrong `--layout` file | Use the layout that matches this sheet |

### Step 6: Fit profiles and choose a setting

```bash
lasercal fit --meas meas.csv --out profiles/basswood.json \
    --material "3 mm basswood ply, batch 2026-11" --software "xTool Creative Space 2.x" \
    --focus "auto" --passes 1 --capture "flatbed scan"
```

```
  #0   100 mm/s 60% 100 L/cm      32 tones  usable ΔL*  72.3  (L*  27.6.. 99.9, g  81..215)  -> profiles/basswood_c0.json
  #1   200 mm/s 60% 100 L/cm      32 tones  usable ΔL*  71.6  (L*  28.4.. 99.9, g  13..215)  -> profiles/basswood_c1.json
  #2   400 mm/s 60% 100 L/cm      26 tones  usable ΔL*  57.1  (L*  42.9..100.1, g   0..215)  -> profiles/basswood_c2.json
Wrote profiles/basswood_summary.csv
Wrote profiles/basswood_family.png
```

For each coupon, `fit`:

1. Detects the **direction**: wood gets darker when burned; slate or anodized aluminum get lighter.
2. Fits the best **monotone** curve to the measurements (isotonic regression), then a smooth
   monotone interpolant through it.
3. Finds the **dead zone** (grays where the tube doesn't fire) and **saturation** (grays below
   which it can't get darker), and makes both exactly flat.
4. Detects a **light gap**: a jump from the lightest burn straight to bare material, with no
   measured tones in between (see [below](#the-light-gap)).
5. Determines the **usable range** between them, and builds the inverse lookup table.
6. Counts **distinguishable tones**: the usable range divided by the smallest step that's both
   visible (2.3 L\*) and real (twice the material's patch-to-patch noise), plus bare material if
   there's a light gap.

Outputs, for several blocks:

| File | Contents |
|---|---|
| `basswood_c<k>.json` | One [profile](#profile-json) per block (`--out basswood.json` itself for a single block) |
| `basswood_c<k>.png` | Its diagnostic plot |
| `basswood_summary.csv` | One row per block: settings, usable range, tones, noise |
| `basswood_family.png` | All curves; one panel per power × lines/cm, one curve per speed |

The `--material`, `--software`, `--focus`, `--passes`, `--capture` and `--notes` options are only
recorded in the profile, but future-you will want them. If the layout had no settings (a single
block made without `--speeds`), give them with `--speed`, `--power` and `--lines-per-cm`.

#### Choosing a setting

![Family of curves](examples/profiles/basswood_family.png)

Pick the **fastest setting that still has enough tones** for your image. In this (simulated) example,
200 mm/s gives the same 32 tones as 100 mm/s in half the time. At 100 mm/s, everything darker than
gray ≈ 80 burns equally black, so a third of the input range does nothing. 400 mm/s is faster
still, but can't burn as dark (26 tones). Whether that's enough is your call: a portrait might want
every tone, while a logo doesn't.

#### Reading the fit plot

![Fit plot](examples/profiles/basswood_c1.png)

- **Left:** measured patches (gray dots), the isotonic fit (thin steps) and the smooth profile
  (blue). Shaded bands mark saturation and the dead zone. The subtitle gives the usable range,
  the tone count and the noise σ (from repeats if there are any, otherwise from how smoothly
  neighbouring levels change).
- **Right:** the correction table. It maps desired lightness (as a percentage of the usable
  range) to the gray to send to XCS. The jump at 100% is deliberate: pure white maps to gray 255,
  so the tube never flickers at its threshold in highlights.

#### The light gap

On real XCS burns, every gray except near-white burns at least a little, and burning stops abruptly
a few grays below white: at about gray 250 at 30% power and 253 at 60%. Below that cutoff the
lightest burn depends mostly on **speed** (on maple: L\* ~45 at 64 mm/s, ~63 at 128, ~80 at 256).
So tones between that lightest burn and bare wood can't be reached in grayscale mode.

When `fit` sees that jump (the last step into bare material is bigger than both 12 L\* and four
times the noise), it:

- says so: *"no measured tones between L\* 45 (gray 250) and bare material (gray 253)"*;
- stops the usable range at the lightest burn, so nothing is ever aimed into the gap;
- keeps pure white mapped to gray 255 (left bare);
- records the gap in the profile (`light_gap`) and shades it in the fit plot ("jump").

To get paler highlights, use a faster speed. To check whether a jump is truly a jump rather than a
steep slope, measure grays between the two levels it names (`target --values`).

#### Bridging the gap: the dither test sheet (experimental)

Tones inside the gap can be faked by mixing bare pixels with burned ones: from a distance the eye
averages them. How well that works depends on how single burned pixels actually come out, so it's
calibrated like everything else, with its own small sheet:

```bash
lasercal target --out dither.svg --speeds 64,128,256 --powers 30 --lines-per-cm 100 \
                --first-coupon 20 --dither-dots 240,0
```

Each block mixes bare wood with "dot" pixels of the given grays (240 = the lightest burn, 0 = full
black) at coverages from 5% to 95%, plus solid and all-bare references. The dots are laid out by error
diffusion at 1 pixel per scan line, so **engrave it at exactly the printed size, at lines/cm =
10 × px/mm (100 lines/cm by default)**, and don't scale it.

`measure` reads dithered patches by their *average reflected light* and reports each patch's
`coverage`. One all-bare patch and one solid patch per dot gray are always included, whatever
`--dither-coverages` you give.

What the two dither burns on maple showed (30% power, 100 lines/cm, gray-240 dots):

| Coverage | 5% | 10% | 20% | 30% | 50% | 65% | solid |
|---|---|---|---|---|---|---|---|
| 32 mm/s | 95 | 90 | 80 | 66 | 57 | 45 | 42 |
| 64 mm/s | 99 | 99 | 95 | 88 | 75 | 66 | 53 |

- At **32 mm/s** every dot fires: even 5% coverage shows, the steps are smooth, and repeated
  patches agree within about 1 L\*. Above ~65% the dots merge and the patch is as dark as solid.
- At **64 mm/s and faster**, isolated light dots fire unreliably: nothing shows below ~15–20%
  coverage, and repeated patches disagree by up to 10 L\*. At 128 and 256 mm/s, gray-240 dots barely
  burn at all.
- **Full-black dots spread** a lot (20% coverage looked about 70% burned at 64 mm/s), so they make
  coarse jumps: use the lightest burn as the dot gray.

So the plan for the light gap is **one image at one setting** (32 mm/s on maple): dark and mid tones
come from power via the tone curve, and tones between the lightest solid burn and bare wood come
from gray-240 dots on bare wood, at the density the measured ladder calls for.

#### The calibration sheet with a dither ladder

To calibrate both halves in one burn, add a dither ladder to an ordinary calibration sheet:

```bash
lasercal target --out cal32.svg --speeds 32 --powers 30 --lines-per-cm 100 --levels 24 --dither-ladder 240
```

Each block then holds the gray levels *and* a ladder of gray-240 dots at 5–65% coverage, plus bare
and solid references (one block is 31.5 × 31.5 mm; the sheet is 36.5 × 57 mm). As with the dither
test sheet, engrave it at exactly the printed size.

`fit` builds the tone curve from the gray levels and stores the ladder in the profile
(`dither_ladder`), cleaned up so more dots never come out lighter. It's kept only when the curve has
a light gap, since that's what it's for:

```
  #26  32 mm/s 30% 100 L/cm       12 tones  usable ΔL*  35.8  (L*   3.1.. 39.0, g 111..244)
       light gap bridged: gray-240 dots on bare material cover L* 37.8..100.1 (10 ladder steps)
```

`apply` then uses the whole range from the darkest tone to bare wood (see
[Step 8](#step-8-correct-and-engrave-your-images)).

On maple at 32 mm/s and 30% (burn 4), power alone covers only L\* 3–39 (grays 111–244; everything
darker burns the same deep black), while the gray-240 ladder covers L\* 38–100. The two meet
without a seam, so most of the light half of an image is dots. The ladder is steep between 20% and
30% coverage (L\* 87 → 68), where the dots start to touch, so tones around L\* 70–85 are the least
certain.

#### Clipping glossy char

The darkest burns are sometimes **glossy** and photograph *lighter* than they look, so the curve
bends back at the dark end. `fit` warns about this ("non-monotone response … consider
--clip-dark"). Refit with `--clip-dark 35`, for example, so the profile never targets anything
darker than L\* 35. `--clip-light` does the same at the light end (for example to always leave a
faint burn).

### Step 7: Verify on real material (recommended)

```bash
lasercal verify make  --profile profiles/basswood_c1.json --out verify.svg
# engrave verify.svg exactly like a coupon, with the profile's settings, then photograph it
lasercal verify check --image verify_photo.jpg --layout verify.layout.json --out verify_report.png
```

`verify make` creates a **step wedge**: 16 evenly spaced *desired* tones, run through the profile
exactly as `apply` would. Fractional grays are dithered within each patch, so each patch's average
is exact. The wedge is block #60, and its marker IDs (240–243) can't collide with your test sheets,
so both can share a photo. The profile is embedded in `verify.layout.json`, so
`check` needs nothing else.

`verify check` measures the wedge and compares every step with its target:

```
PASS: max |dev| 0.59 L* (tolerance 2.3), RMS 0.35, R² 0.9997, slope 0.993, offset +0.08
```

It passes when every step is within max(2.3 L\*, 2σ). On a fail it names the kind of error:

| Diagnosis | Likely cause |
|---|---|
| **uniform offset** | Lighting or exposure differs from calibration, or a different board |
| **range scaled** (slope ≠ 1) | The material responds more or less strongly: batch, focus, or tube drift |
| **curve shape** | The curve itself is off somewhere |

Any fail means the profile doesn't match this material under these conditions: recalibrate.
If the profile has a light gap, the wedge's white step is expected to come out as bare material.

![Verification report](examples/verify/drifted_board_report.png)

*Simulated example: the profile above checked against a board 30% less sensitive than the
calibrated one. It fails by 12 L\* and is diagnosed as "range scaled". On the calibrated board the
same wedge passes at 0.6 L\* (see `examples/verify/`).*

### Step 8: Correct and engrave your images

```bash
lasercal apply --image portrait.jpg --profile profiles/basswood_c1.json \
               --width-mm 100 --out engrave.png --preview preview.png
```

```
Wrote engrave.png  (1000 x 1000 px, 10 px/mm = 254 DPI)
      preview.png
Tones mapped into L* 28.4..99.9 (gray 13..215).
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

**With a light gap,** pure white stays bare, and every other tone is mapped into the burnable range
(from the darkest tone up to the lightest burn). So a nearly-white highlight burns at the lightest
burn, not as a faint tint. `--white` sets how pale an input must be to count as white: for example,
`--white 92` leaves everything at L\* 92 or above bare.

**With a dither ladder in the profile** (a sheet made with `--dither-ladder`), the gap is bridged
instead. Tones are spread from the darkest tone all the way to bare material: up to the curve's
light end they're made with power, and lighter tones become dots of the ladder's gray on bare
material, at the density the measured ladder calls for. The dots are placed by the same error
diffusion as the calibration patches, so they cluster the way the measured ones did. Pure white
stays bare.

```
Tones mapped into L* 3.1..100.1: power (gray 111..244) up to L* 39.0, then gray-240 dots on bare material (66% of the image is dotted).
The dots only work at one pixel per scan line: don't scale or resample the image in XCS.
```

Keep `--px-per-mm` at its default, type in the printed size in XCS, and don't let XCS resample it.
`--no-ladder` ignores the ladder (the gap is then handled as above). `verify` checks only the power
part of the curve so far.

**Tone controls:**

| Option | Effect |
|---|---|
| `--auto-levels` | Stretch the image's own 0.5–99.5 percentile range to the material's full range. Good for flat photos. |
| `--black L` / `--white L` | Input lightness mapped to the darkest / lightest tone (defaults 0 / 100). |
| `--gamma G` | >1 darkens midtones, <1 lightens them. Applied after levels. |
| `--px-per-mm` | Override the output resolution (you'll get a note if it doesn't match the profile's lines/cm). |
| `--dither none` | Disable dithering (not recommended). |
| `--no-ladder` | Ignore the profile's dither ladder. |

The **preview** shows your image, the *predicted* engraving without correction, the predicted
engraving with correction, and the tone curves. Remember the corrected version has the material's
range, not your screen's: it looks flatter than the original on screen because its tones are
*evenly spaced*, not clipped.

---

## Command reference

Every command prints a summary and the next thing to do. Defaults are shown in brackets.

### `lasercal target`

Generate a test sheet: one block per combination of speed × power × lines/cm.

| Option | Description |
|---|---|
| `--out PATH` | Output; writes `.svg`, `.png` and `.layout.json` [`target.svg`] |
| `--speeds LIST` | Comma list of speeds in mm/s; one block column each |
| `--powers LIST` | Comma list of powers in % |
| `--lines-per-cm LIST` | Comma list of lines/cm; one block row per power × lines/cm |
| `--levels N` | Gray levels, evenly spaced, both ends included [20] |
| `--gray-range LO,HI` | Spread the levels over this range only [0,255] |
| `--values LIST` | Use exactly these grays as the levels, e.g. dense near white (overrides `--levels`) |
| `--dither-dots LIST` | Make a dither test sheet: dot grays to mix with bare pixels, e.g. `240,0` (experimental) |
| `--dither-ladder GRAY` | Add a ladder of GRAY dots on bare wood to every block of a calibration sheet, e.g. `240` |
| `--dither-coverages LIST` | Dot coverages in %; 0 and 100 are always added [test sheet: 5,10,20,35,50,65,80,90,95; ladder: 5,10,15,20,30,40,50,65] |
| `--repeats N` | Copies of each level per block [1] |
| `--patch-mm`, `--gap-mm` | Patch size and gap [4, 1.5] |
| `--marker-mm`, `--quiet-mm` | Marker size and white margin [7, 2] |
| `--px-per-mm N` | Bitmap resolution [10 = 254 DPI] |
| `--seed N` | Shuffle seed [0] |
| `--first-coupon N` | Number blocks from N; the sheet's marker IDs are 4N–4N+3. Give sheets different numbers to share a photo [0] |
| `--no-qr`, `--no-label` | Omit the QR code / the engraved block numbers |

### `lasercal measure`

Measure an engraved test sheet from a photo or scan.

| Option | Description |
|---|---|
| `--image PATH` | Photo or scan (JPEG/PNG/TIFF, 8 or 16 bit) — required |
| `--layout PATH` | The `.layout.json` from `target` — required |
| `--out PATH` | Per-patch CSV; also writes `<stem>_levels.csv` and `<stem>.json` [`meas.csv`] |
| `--debug PATH` | Write the overlay image |
| `--coupons LIST` | Only these block numbers [all] |
| `--rect-px-per-mm N` | Resampling resolution [20] |
| `--sample-frac F` | Central fraction of each patch to sample [0.45] |
| `--flat-degree N` | Polynomial degree of the lighting model [2] |

### `lasercal fit`

Fit tone curves and write profiles.

| Option | Description |
|---|---|
| `--meas PATH` | Per-patch CSV from `measure` — required |
| `--out PATH` | Profile path; with several blocks writes `<stem>_c<k>.json`, `_summary.csv`, `_family.png` [`profile.json`] |
| `--coupons LIST` | Only these blocks [all] |
| `--clip-dark L` / `--clip-light L` | Limit the usable range to L\* ≥ / ≤ this |
| `--tol L` | Plateau tolerance in L\* [from the noise: max(0.5, 2.5σ/√n)] |
| `--no-plot` | Skip plots |
| `--material`, `--machine`, `--software`, `--focus`, `--passes`, `--capture`, `--notes` | Metadata recorded in the profile |
| `--speed`, `--power`, `--lines-per-cm` | Settings for blocks that have none recorded |

### `lasercal verify make` / `lasercal verify check`

| `verify make` option | Description |
|---|---|
| `--profile PATH` | Profile to verify — required |
| `--out PATH` | Output (`.svg`, `.png`, `.layout.json`) [`verify.svg`] |
| `--steps N`, `--repeats N` | Wedge steps and copies of each [16, 2] |
| `--index N` | Block number; marker IDs 4N–4N+3 [60] |
| `--patch-mm`, `--gap-mm`, `--px-per-mm`, `--seed` | As for `target` [4, 1.5, profile's lines/cm ÷ 10, 0] |

| `verify check` option | Description |
|---|---|
| `--image PATH` | Photo or scan of the engraved wedge — required |
| `--layout PATH` | The `.layout.json` from `verify make` — required |
| `--out PATH` | Report plot; also writes a `.json` summary [`verify_report.png`] |
| `--debug PATH` | Measurement overlay |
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
| `--black`, `--white`, `--gamma`, `--auto-levels` | Tone controls (see [Step 8](#step-8-correct-and-engrave-your-images)) [0, 100, 1, off] |
| `--dither {tpdf,none}` | Dither before quantizing [tpdf] |
| `--seed N` | Dither seed [0] |
| `--no-ladder` | Don't bridge the light gap with the profile's dither ladder |
| `--preview PATH` | Before/after prediction image |

### `lasercal simulate`

See [The simulator](#the-simulator).

---

## The simulator

`lasercal simulate` renders what an engraved layout (a test sheet or a verify wedge) would look like,
then what a camera would record. It also writes `<out>.truth.json` with each coupon's **true** curve
and the exact millimetre-to-pixel mapping. It's used by the tests and is handy for:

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
  - Burn is a saturating function of energy density, with a small speed-efficiency term.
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
| `--xcs-floor-pct P` | Minimum power for every gray below the white cutoff, like real XCS [0] |
| `--xcs-white-cutoff G` | Grays at or above this don't fire at all, e.g. 251 (with the floor, this makes a light gap) [none] |
| `--e0 E` | Burn energy scale, J/mm² [0.5; raise it for a less sensitive board] |
| `--k K` | Burn steepness [1.5] |
| `--beta B` | Speed-efficiency exponent: > 0 makes slow passes slightly less efficient per joule [0.15] |
| `--tau-ms T` | Tube response time, ms [1] |

The parameters are plausible guesses for a 55 W glass tube, not measurements. Once real data
exists they can be tuned to match.

---

## File formats

All files are plain JSON or CSV. L\* is always *relative*: bare material = 100.

### Layout JSON (`*.layout.json`)

Written by `target` and `verify make`; read by `measure`, `simulate` and `verify check`.

- `layout_hash`: short ID of the geometry (also in every QR code)
- `spec`: every option used to generate it (so it can be regenerated)
- `sheet_size_mm`
- `frame`: the sheet's `markers[]` (`id`, `rect`, `corners_mm`), `qr_rect` and `qr_payload`
  (`LC3:<first block>:<layout ID>`), in sheet mm
- `block`: the geometry shared by every block, in block-local mm (`size_mm`, `grid_shape`,
  `patches[]` with `id`, `level` (gray), `rect`, `center_mm` (plus `t`, the desired tone, on
  verify wedges), `number_rect`)
- `coupons[]`, one per block: `index` (its number), `offset_mm` on the sheet, `settings`
  (`speed_mm_s`, `power_pct`, `lines_per_cm`)
- `verify` (verify layouts only): steps, desired tones, grays, targets, and the full embedded profile

### Measurement CSVs

`meas.csv`, one row per patch:

| Column | Meaning |
|---|---|
| `coupon`, `speed_mm_s`, `power_pct`, `lines_per_cm` | Which block, and its settings |
| `patch_id`, `level` | Patch and the gray it was engraved with |
| `coverage` | Dither patches only: fraction of dot pixels (`L` is then the lightness of the average light) |
| `L` | Median relative lightness L\* |
| `L_mad` | Robust spread of L\* within the patch (1.4826 × MAD) |
| `n_px` | Pixels sampled |
| `x_mm`, `y_mm` | Patch centre on the sheet |

`meas_levels.csv` aggregates the repeats: `L` (mean), `L_sd` (SD across repeats), `L_mad`,
`n_patches`.

`meas.json` holds per-block diagnostics (most are sheet-wide, so they repeat): markers used, reprojection error, photo px/mm, QR
contents and match, gap-minus-margin L\*, background scatter, lighting range, clipped fraction,
each block's shift from the marker-predicted position (`block_shift_mm`) and pattern-match score,
the homography, and warnings.

### Profile JSON

Written by `fit`; read by `apply` and `verify`.

```jsonc
{
  "schema_version": 1,
  "metadata": { "machine": "...", "software": "...", "mode": "grayscale", "material": "...",
                "power_pct": 60, "speed_mm_s": 200, "lines_per_cm": 100, "passes": 1,
                "focus": "...", "capture": "...", "date": "2026-11-29", "notes": "...",
                "coupon": 1, "layout_hash": "4f776ffe", "source": {...} },
  "direction": "darkens",                                 // or "lightens"
  "measurements": [ {"level": 0, "L": 28.3, "L_sd": 0.2, "n": 2}, ... ],
  "forward_curve": { "g": [0, 1, ..., 255], "L": [...] }, // smooth profile at every gray
  "knots": { "g": [...], "L": [...] },
  "zones": { "saturation_g": [0, 13], "dead_zone_g": [215, 255] },
  "light_gap": null,  // or {"g_floor": 250, "L_floor": 45.2, "g_white": 253, "L_white": 99.6}
  "dither_ladder": null,  // or {"dot_gray": 240, "coverage": [0, 0.05, ...], "L": [100.1, 97.7, ...],
                          //     "L_measured": [...], "n": [...]}: only with a light gap
  "usable_range": { "L_min": 28.3, "L_max": 100.1, "g_min": 13, "g_max": 215, "dL": 71.8,
                    "clipped": {} },
  "noise": { "repeat_sd_L": 0.18, "plateau_tol_L": 0.5 },
  "fit_quality": { "rmse_L": 0.05, "max_abs_resid_L": 0.12, "tones": 32.2 },
  "lut": { "description": "...", "values": [ /* 256 floats */ ] },
  "warnings": []
}
```

The **LUT** maps desired normalized lightness *i*/255 (0 = darkest the material can do,
255 = lightest) to the gray to send to XCS. `apply` uses `forward_curve` directly for full
precision; the LUT is there for other tools.

### Other outputs

- `<stem>_summary.csv` (fit): per block the settings, `direction`, `L_min`, `L_max`, `dL`,
  `g_min`, `g_max`, `tones`, `repeat_sd_L`, `rmse_L`, `profile`.
- `verify_report.json`: `summary` (pass, deviations, R², slope, tolerance, diagnosis) and per-step
  `t`, `g`, `L_target`, `L_mean`, `L_sd`, `n`.
- `*.truth.json` (simulate): model parameters, camera parameters, the homography, and `L_true` for
  every gray, per block.

---

## Troubleshooting

### XCS won't import the SVG properly

The SVG embeds each patch grid as a base64 PNG `<image>`. If XCS drops the images or doesn't let
you set grayscale mode on them:

1. Import **`sweep.png`** instead. It's the whole sheet (patches plus markers) as one grayscale
   bitmap, at the same size.
2. Engrave it in Grayscale mode. The catch: a single bitmap can only have **one** setting, so
   generate one file per setting (for example `lasercal target --speeds 200 --powers 60`) and
   engrave them as separate jobs.
3. Markers engraved in grayscale at the coupon's own setting may come out faint at fast or
   low-power settings. If detection fails, engrave them again on top, darker.

Please open an issue describing what your XCS version does.

### Sheet not found

- Check the debug overlay: are green marker outlines drawn? If not, the markers are too faint,
  blurred or glared. Re-shoot with even, diffuse light, closer and in focus. Next time, engrave the
  fiducials darker (Step 2).
- Make sure `--layout` belongs to this sheet (the QR check tells you once the sheet is found).
- Very low resolution: aim for 8 or more photo pixels per mm.

### Gap warning: XCS firing on white

If gaps inside the patch grid read darker than the margins outside it, XCS may be commanding some
power even for white (255) pixels. Profiles are still correct, because measurement uses the
*margins* as white. But it means XCS never truly leaves white areas untouched. Clean the surface
first to rule out smoke staining.

### Usable range is tiny / "the laser barely marks the material"

Too little energy at that setting: lower the speed, raise the power, or raise lines/cm.

### The fit says "non-monotone response … consider --clip-dark"

The darkest patches read lighter than mid-dark ones, usually because of glossy char reflecting
light. Refit with `--clip-dark` set just above where the curve bends back, and use more diffuse
lighting when you shoot.

### Corrected image looks flat

Expected: it's mapped into the material's real range (for example L\* 28–100). Use `--auto-levels`
or `--black`/`--white` to make better use of it, or pick a setting with more tones.

### Verification fails with a uniform offset

Usually capture conditions: the calibration and verification photos were shot under different
light or exposure. Re-shoot both the same way (a scanner avoids this), or recalibrate.

### iPhone photos

iPhones save in Display P3 and HEIC. Export or convert to JPEG. P3 is read as sRGB, which slightly
misweights color in the lightness calculation; this is minor for brown burns, but a scanner avoids it.

---

## Lessons from the real burns

### Burn 1

Three coupons on maple (64, 128, 256 mm/s at 60% power, 100 lines/cm), photographed with a phone in
direct sun:

- **XCS fires hard on every gray except white.** Gray 242 already burned to L\* 53 / 62 / 74 (slow
  to fast), while 255 stayed bare. The simulator's dead zone at the light end didn't happen. The
  response between 242 and 255 is unmeasured; a `--gray-range 230,255` coupon will map it.
- **The dark half barely changed.** At 128 and 256 mm/s, grays 0–134 all came out within a few L\*.
  Most of the tonal change happened between about 150 and 242.
- **Engraved markers came out deep but pale,** with dark shadowed edges. The standard ArUco detector
  missed them; `measure` now retries with more forgiving passes and found every coupon. The QR codes
  didn't decode at all (a known issue; engraving fiducials darker should help).
- **Capture noise dominated:** repeat patches differed by 3–4 L\* (direct sun, relief shadows, phone
  HDR+), which limited the usable tone count to 7–11. Diffuse light or a scanner should do much better.

### Burn 2

One 6-block sheet on maple (64, 128, 256 mm/s × 30% and 60%, 100 lines/cm), with 12 of each block's
24 levels packed into grays 230–255:

- **The light end is a true jump.** At 30% power gray 248 still burns and 250 is bare; at 60%, 250
  burns and 253 is bare. That's consistent with XCS switching the tube off once the commanded power
  drops below about 0.7%.
- **The lightest burn depends on speed, not power:** L\* ~45–49 at 64 mm/s, ~63 at 128 mm/s,
  ~77–83 at 256 mm/s, at both 30% and 60%. Faster is the way to paler highlights.
- **Most tonal change happens between grays ~124 and ~228;** grays 230–248 all give the lightest burn.
- **Slower, lower-power settings burn darker at the dark end** than faster, higher-power ones with
  the same nominal energy, so power and speed don't trade evenly.
- **A smudged marker shifted the blocks.** On the first photo, smoke on one marker left only three
  readable, and blocks came out up to 2.6 mm from where the markers predicted. `measure` now finds
  each block by its own pattern. Cleaning the sheet and re-shooting gave all four markers.

## The math, briefly

Full derivations are in each module's docstring.

- **Lighting correction** ([`measure.py`](lasercal/measure.py)). Lighting multiplies reflectance,
  so the bare material is modeled as log Y(u,v) = Σ c<sub>ij</sub> u<sup>i</sup>v<sup>j</sup> + δ·1[gap].
  This is a low-order polynomial, fit robustly (iteratively reweighted least squares with Tukey's
  biweight). The term δ measures the gap-vs-margin white difference without biasing the lighting fit.
- **Block alignment** (`measure.py`): normalised cross-correlation of each block's expected darkness
  pattern with the rectified sheet, within ±5 mm, with a parabolic sub-pixel peak. The absolute
  correlation is used, so lightening materials align too.
- **Profile fit** ([`fit.py`](lasercal/fit.py)):
  - Weighted pool-adjacent-violators (the exact L2 projection onto monotone sequences).
  - Plateau merging within max(0.5, 2.5σ/√n).
  - A PCHIP (Fritsch–Carlson) interpolant through the block knots, which is monotone with no overshoot.
  - Inversion restricted to the usable range.
  - Without repeats, σ is estimated from each level's deviation from the line through its neighbours
    (median absolute deviation).
  - A light gap is a final step into bare material larger than max(12, 4σ); the curve stops below it.
  - Tones = 1 + ΔL\* / max(2.3, 2σ), plus 1 for bare material across a light gap.
- **Apply** ([`apply.py`](lasercal/apply.py)):
  - Lanczos resize of linear luminance.
  - L<sub>target</sub> = L<sub>min</sub> + (L<sub>max</sub> − L<sub>min</sub>)·t.
  - g = f<sup>−1</sup>(L<sub>target</sub>).
  - TPDF dither (two ±0.5 LSB uniforms), then rounding.
- **Verify** ([`verify.py`](lasercal/verify.py)): per-step deviation from the target line, pass if
  every step is within max(2.3, 2σ), and a least-squares slope and offset to classify failures.

### Dither burns and burn 4

Two dither test sheets and one calibration sheet with a dither ladder, all on maple at 30% and
100 lines/cm (details in [Bridging the gap](#bridging-the-gap-the-dither-test-sheet-experimental)):

- **Single light dots only fire reliably at 32 mm/s.** At 64 mm/s nothing shows below ~15–20%
  coverage, and at 128–256 mm/s gray-240 dots barely burn at all.
- **Full-black dots spread a lot,** so the dots should be the lightest burn (gray 240).
- **At 32 mm/s power covers L\* 3–39 and the gray-240 ladder covers 38–100,** with no seam between
  them. That's the setting the hybrid `apply` was built on.
- The cells darker than gray ~111 burn very deep at 32 mm/s and 30%, but they're all the same black,
  so the profile never uses them.

### First image: a photo on maple

A color photo, 80 mm wide, run through `apply` with the 32 mm/s maple profile
(`profiles/maple_32mms_30pct.json`) and engraved at 32 mm/s, 30%, 100 lines/cm:

- **It worked.** The highlights have real gradation (faces, fur, sky) instead of jumping from the
  lightest burn straight to bare wood. The dotted light tones and the power-made dark tones blend
  without a visible seam.
- **One flaw: a strip about 10 mm wide, running along the scan lines,** where the dotted light areas
  came out darker. The dark, solid areas barely changed. Along the scan lines means it covers a
  stretch of *time*: at 32 mm/s each line takes about 3 s, so roughly 4–5 minutes, with sharp start
  and end edges. Nothing in `apply` can make a band like that (every row is processed the same way),
  so the laser's output changed for a while. A thunderstorm was going on during the burn, so mains
  voltage is the prime suspect; a cooling or warm-up change is the other possibility.
- **Dotted highlights are the most sensitive part of the process.** Single light dots sit right at
  the tube's firing threshold, so a small change in power changes how many of them fire. A solid
  dark burn hides the same change. Power stability matters more with the dither ladder than without
  it.
- **To avoid it:** don't engrave during storms, or run the laser from an online (double-conversion)
  UPS or a voltage regulator; let the machine warm up for a few minutes before a long job. If strips
  keep appearing at random places, suspect mains power; if they appear at about the same time into
  every job, suspect cooling or warm-up.

## Limitations and open questions

- **Validated only lightly on real engravings** (a few maple sheets and one photo so far). Real wood is noisier than
  the simulator, char can be glossy, and phones process images.
- **XCS internals are unverified:** how it maps gray to power (an assumption that doesn't matter,
  because calibration is end to end), whether it honours PNG DPI (so always type the size in),
  how it resamples, and whether it fires on white pixels (`measure` checks).
- **Feature size.** Calibration uses 4 mm patches, which measure *large-area* tone. Fine detail may
  engrave differently: heat spreads, and the tube can't follow rapid power changes, especially at
  high speed. That's where slower speeds might genuinely help; a detail test pattern would show it.
- **Scaling the sheet** in XCS is fine for measurement (they're located by their markers), but
  the profile applies to the scale it was engraved at.
- **QR codes on real burns** haven't decoded yet, even on the second burn's darker fiducials. They're only a safety check for
  the layout file, so measurement works without them.
- **Settings are part of the profile.** A different lines/cm, focus, number of passes, or XCS image
  adjustment means you need a new calibration.
- **The light-gap dithering is new.** One real photo looked right, but dotted highlights are
  sensitive to the laser's power stability (see
  [First image: a photo on maple](#first-image-a-photo-on-maple)).
- **Possible future work:** a detail/resolution test pattern; checking dotted tones in `verify`;
  a phone app.

---

## Development

```bash
pip install -e '.[dev]'
pytest                 # under a minute
```

```
lasercal/
  color.py      sRGB ↔ linear ↔ XYZ (D65) ↔ CIELAB
  target.py     test sheets: layout, ArUco/QR frame, SVG/PNG rendering
  simulate.py   engrave + capture forward model with ground truth
  measure.py    marker registration, rectification, flat-field, patch sampling
  fit.py        monotone curve fit, zones, inverse, tone count
  profile.py    profile JSON schema, read/write, inverse
  apply.py      image pre-correction
  verify.py     step-wedge verification
  plots.py      diagnostic plots
  cli.py        the `lasercal` command
tests/          unit tests + simulated end-to-end round trips
examples/       outputs of the quick start
```

Issues and pull requests are welcome, especially **real-world results**: your machine, material,
settings, and whether the verification passes.

## License

MIT. See [LICENSE](LICENSE). The example portrait (`examples/astronaut.png`) is a NASA photograph
in the public domain, distributed with scikit-image.
