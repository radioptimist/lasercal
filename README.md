# lasercal

Grayscale calibration for laser engravers (developed on an xTool P2 55 W CO2 with xTool Creative Space / XCS).

Engrave a coupon sheet, photograph or scan it, and lasercal measures the material's tonal response
L\*(gray; speed, power) at a fixed lines/cm. From that it builds a profile that pre-corrects any image,
so the engraved result has evenly spaced tones. Sweeping speed and power shows the trade-off between
**dynamic range** and **engrave time**.

> Status: all commands work end to end on simulated data. Validation on real engravings is next.

## The workflow at a glance

```bash
lasercal target   --out sweep.svg --speeds 100,200,400 --powers 30,60 --lines-per-cm 100   # 1. coupons -> XCS
# engrave sweep.svg in XCS, then photograph or scan it
lasercal measure  --image photo.jpg --layout sweep.layout.json --out meas.csv --debug dbg/overlay.png  # 2.
lasercal fit      --meas meas.csv --out profiles/wood.json --material "3 mm basswood"                 # 3.
lasercal tradeoff --profiles profiles/wood_c*.json --out tradeoff.png                                # 3b. pick a setting
lasercal verify make  --profile profiles/wood_c4.json --out verify.svg                              # 3c. optional check
lasercal verify check --image verify_photo.jpg --layout verify.layout.json --refine wood_c4_v2.json
lasercal apply    --image portrait.jpg --profile profiles/wood_c4.json --width-mm 100 --out engrave.png  # 4.
```

No laser yet? `lasercal simulate --layout sweep.layout.json --out fake_photo.jpg` makes a realistic fake photo,
so you can try every step.

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
```

## 1. Make a coupon sheet

```bash
lasercal target --out sweep.svg --speeds 100,200,400 --powers 30,60 --lines-per-cm 100
```

This writes `sweep.svg` (upload to XCS), `sweep.png` (preview/fallback) and `sweep.layout.json`
(geometry, which `measure` needs). Each coupon is labeled with the speed and power to assign it.

In XCS:

- Import the SVG. Set the sheet to the printed size in mm (or scale it uniformly and write the factor down).
- **Patch images** (`patches-N`): Grayscale mode, at the speed and power on that coupon's label, with your fixed lines/cm.
  Leave brightness, contrast and sharpness at neutral.
- **Fiducials** (markers, QR, labels): a vector fill at a reliable, dark setting. They only have to be detectable.

## 2. Photograph or scan it, then measure

```bash
lasercal measure --image photo.jpg --layout sweep.layout.json --out meas.csv --debug debug/overlay.png
```

For each coupon in the photo, `measure` does the following:

1. Finds the coupon's markers and maps millimetres to pixels.
2. Reads its QR code, and warns you if the photo doesn't match the layout file.
3. Corrects for uneven lighting, using the unburned material between and around the patches.
4. Reports each patch's lightness relative to the bare material (L\* = 100).

One photo can hold any number of coupons, and coupons that aren't in the photo are skipped. If a coupon's
markers can't be found automatically, add `--manual` and click their centres.

Outputs:

- `meas.csv`: one row per patch (`L`, `a`, `b`, spread `L_mad`, pixel count, position, and the coupon's settings).
- `meas_levels.csv`: repeats averaged per gray level.
- `meas.json`: per-coupon diagnostics.
- `--debug`: overlay images. Always look at them: the sample boxes must sit inside the patches.

`measure` warns about:

- **clipped highlights:** lower the exposure.
- **gaps darker than the margins:** XCS is firing the tube on white pixels, or smoke stained the surface.
- **uneven lighting or glare.**
- **too little resolution:** aim for 8 or more photo pixels per mm.
- **a layout/photo mismatch.**

Capture tips:

- **A flatbed scanner is best**: even light and a fixed exposure.
- **On a phone:**
  - turn HDR / Smart HDR off, and lock exposure and focus
  - use diffuse light, with no direct glare on glossy char
  - shoot straight on, filling the frame
  - export as JPEG, not HEIC
- Materials that engrave lighter (slate, anodized aluminum) work too: inverted markers are detected.

## 3. Fit tone curves and write profiles

```bash
lasercal fit --meas meas.csv --out profiles/basswood.json --material "3 mm basswood" --capture "flatbed scan"
```

For each coupon, `fit` produces a smooth curve of lightness against input gray, and its inverse. The curve
always moves in one direction: it only gets lighter as the input gray rises, or only darker for materials like
slate, and the direction is detected automatically. It finds:

- the **dead zone**: grays where the tube doesn't fire
- **saturation**: grays below which the burn stops getting darker
- the **usable range** ΔL\* between them

It also fits a small physics model as a cross-check: firing threshold, characteristic drive, and steepness.

With several coupons you get:

- one profile per coupon (`basswood_c3.json` etc.), each with its own diagnostic plot
- `basswood_summary.csv`: the usable range for every speed and power
- `basswood_family.png`: every curve, grouped by power

If the darkest, glossy char reads lighter than it looks, use `--clip-dark <L*>` so the profile never targets
anything darker than that.

The profile JSON records the measurements, the curve, the zones and a 256-entry LUT. In the LUT, desired
lightness (0 = darkest the material can do, 255 = lightest) maps to the gray to send to XCS. Image white maps
to exactly 255, so the tube never flickers at its threshold in highlights.

## 3b. Choose settings: range vs time

```bash
lasercal tradeoff --profiles profiles/basswood_c*.json --out basswood_tradeoff.png --title "3 mm basswood"
```

For every setting in the sweep, this reports:

- **Distinguishable tones**: usable ΔL\* divided by a step of max(2.3 L\*, 2 × the material's patch-to-patch noise).
- **Estimated time** for a reference 100 × 100 mm job. Change it with `--job-width-mm` and `--job-height-mm`;
  compare with XCS's own estimate and tune `--overscan-mm` or `--accel`.
- The **Pareto frontier**: settings that no other setting beats on both time and tones.
- **A suggestion**: the fastest setting with at least 90% of the best tone count (`--min-fraction`).

It also tests the physics. Is the burn a function of energy density alone, (P − P_threshold) · lines/cm ÷ speed?
A joint fit across all coupons estimates the exponent β in X0 ∝ v^−β:

- **β = 0**: power and speed trade off exactly, so the slowest settings buy nothing that more power can't.
- **β > 0**: slow passes waste heat, so high power at high speed is more efficient.

You need at least 3 speeds to test β.

![tradeoff](examples/profiles/basswood_tradeoff.png)

## 3c. Verify on real material (and refine)

```bash
lasercal verify make  --profile profiles/wood_c4.json --out verify.svg
# engrave verify.svg with the profile's settings, photograph it
lasercal verify check --image verify_photo.jpg --layout verify.layout.json --out verify_report.png \
                      --refine profiles/wood_c4_refined.json
```

The verification coupon is a corrected **step wedge**: 16 evenly spaced *desired* tones, sent through the
profile exactly as `apply` would send them. Fractional grays are dithered within each patch. Its markers use
different IDs from the sweep coupons, so the two can share a photo.

`check` measures the wedge and reports the maximum and RMS deviation from the intended straight line, R², and
slope. It passes when every step is within max(2.3 L\*, 2σ). On a fail it says what kind of error it found:

- **uniform offset**: lighting, or a different board
- **slope**: the material is responding more or less strongly (batch, focus, tube drift)
- **shape**: the curve itself is off

`--refine` corrects the profile with the wedge's residuals. Make and check a fresh wedge with the refined
profile to confirm. In simulation, a board 30% less sensitive than the calibrated one goes from FAIL
(12 L\* off) to PASS (0.7 L\*) in one refinement.

## 4. Correct an image and engrave it

```bash
lasercal apply --image photo.jpg --profile profiles/basswood_c4.json --width-mm 100 --out engrave.png --preview preview.png
```

`apply` prepares the image in this order:

1. Converts it to CIE lightness. Color is handled properly, and transparent areas become "don't burn".
2. **Resizes to the final physical size first**, averaging in linear light.
3. Maps the image's tones evenly onto the material's usable range.
4. Inverts the measured curve, and adds a little seeded dither so there's no banding.

The output resolution defaults to the profile's lines/cm (1 pixel = 1 scan line). The command then prints the
exact settings to use in XCS.

Grayscale mode, at the profile's speed, power and lines/cm, with brightness, contrast and sharpness at neutral.
**Type in the printed size in mm**.

`--preview` shows your image beside the *predicted* engraving with and without correction.

Tone controls: `--black` / `--white` (input L\* levels), `--gamma`, and `--auto-levels`.

![preview](examples/astronaut_preview.png)

(Example image: NASA astronaut portrait, public domain, via scikit-image.)

## Try it without a laser: `simulate`

```bash
lasercal simulate --layout sweep.layout.json --out fake_photo.jpg --material basswood --capture phone
```

This renders a realistic fake photo of the engraved sheet, plus `fake_photo.truth.json`, which holds the true
tone curve of every coupon and the exact mm→pixel mapping. The model includes:

- the CO2 tube's firing threshold (a dead zone at light grays)
- tube response lag, scanning in both directions
- burn as a saturating function of energy density, P·(lines/cm)/v, with a weak speed-efficiency term
- wood grain, and brown burn color
- perspective, lamp gradient, vignetting, blur, sensor noise and JPEG compression

Materials: `basswood`, `plywood`, `slate` (slate gets *lighter* when burned). Captures: `scan`, `phone`, and
`phone-hdr`. The last adds the kind of tone mapping a phone applies; in the tests it shifts measured lightness by
about 6 L\*. **Turn HDR off and lock exposure when photographing coupons, or use a scanner.**

## Development

```bash
pytest
```
