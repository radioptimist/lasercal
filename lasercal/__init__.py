"""lasercal: grayscale calibration for laser engravers.

Pipeline: ``target`` (make a coupon sheet) -> engrave -> photograph/scan ->
``measure`` -> ``fit`` (transfer curve + inverse LUT) -> ``apply`` (pre-correct
an image so it engraves with evenly spaced tones).
"""

__version__ = "0.1.0"
