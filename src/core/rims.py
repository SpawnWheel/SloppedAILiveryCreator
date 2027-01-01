"""
Wheel rim textures: true recolouring, AI paint layers and the spinning (blur) rim - everything but the AI call.

How a rim texture is put together here
  template  the car's rim_diff. Its spoke holes are see-through (alpha 0) and its paint is usually almost black,
            because the game lights it.
  shading   the template's brightness relative to its own paint (1 = plain paint, < 1 = groove / shadow, > 1 =
            highlight). Painting = colour x shading, so plain paint gets exactly the chosen colour, white included.
  layer     what the AI painted: a transparent sheet laid over the base colour and shaded the same way.
  blur      rim_blur_diff: the finished rim, turned around its centre. Reiza's own blur textures are made like this
            (the Revuelto's alpha is a 40 degree spin to within 1/255).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

DEFAULT_SPIN = 25           # degrees; stock rims measure 20 (Ginetta G40, Viper) to 40 (Revuelto)
SPIN_RANGE = (5, 60)
# without FILL_OUTLIERS, warpPolar leaves old memory in the pixels that have no source (outside the circle / sheet)
_POLAR = cv2.INTER_LINEAR | cv2.WARP_FILL_OUTLIERS
_HIGHLIGHT = 0.6            # how far a highlight twice as bright as the paint goes towards white
_DARK = 0.08                # darker than this share of the paint = background / hole, not rim
_GRAIN = 0.1                # brightness differences up to this are paint grain, not detail: they'd speckle white paint
_ANGLES = 4096              # samples per turn in the polar picture


@dataclass(frozen=True)
class RimFace:
    """The round rim face on the sheet, in pixels."""
    cx: float
    cy: float
    r_in: float             # where the spoke holes start
    r_holes: float          # where they end
    r_out: float            # outer edge of the lip: everything inside spins


def _float(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGBA")).astype(np.float32) / 255.0


def _image(a: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")


def _luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def has_holes(img: Image.Image) -> bool:
    """True when part of the texture is see-through."""
    if "A" not in img.getbands():
        return False
    return float((np.asarray(img.getchannel("A")) < 128).mean()) > 0.001


def load_rim_image(path) -> Image.Image:
    """
    Opens a rim texture with its transparency. A PSD's spoke holes sit in an extra alpha channel, which psd-tools'
    composite() leaves out; Pillow's copy of the merged picture has it.
    """
    from src.core.image_io import load_any_image

    img = load_any_image(path).convert("RGBA")
    if Path(path).suffix.lower() == ".psd" and not has_holes(img):
        try:
            with Image.open(path) as merged:
                if merged.mode == "RGBA" and merged.size == img.size and has_holes(merged):
                    img.putalpha(merged.getchannel("A"))
        except Exception as e:
            print(f"[rims] no alpha channel read from {Path(path).name}: {e}")
    return img


# ---------------------------------------------------------------------- where the rim is

def _inner_blobs(mask: np.ndarray) -> np.ndarray:
    """The big closed areas of a mask: no specks, nothing that touches the sheet's edge."""
    h, w = mask.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    x, y, bw, bh, area = st.T
    ok = (area > 0.0005 * h * w) & (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h)
    ok[0] = False
    if ok.any():
        ok &= area >= 0.15 * area[ok].max()         # not the bolt holes of a small nut elsewhere on the sheet
    ok[lab[h // 2, w // 2]] = False                 # the hub's own opening isn't a spoke hole
    return ok[lab] if n > 1 else np.zeros_like(mask, bool)


def dark_holes(img: Image.Image) -> np.ndarray:
    """Spoke holes painted black instead of see-through (bool mask)."""
    a = _float(img)
    lum = _luma(a[..., :3])
    return _inner_blobs(lum < max(1.5 / 255, _DARK * _paint_level(lum, a[..., 3])))


def _paint_level(lum: np.ndarray, alpha: np.ndarray) -> float:
    """Brightness of the plain rim paint: the middle brightness of the solid, not-black part of the rim."""
    h, w = lum.shape
    yy, xx = np.mgrid[:h, :w]
    face = (xx - w / 2) ** 2 + (yy - h / 2) ** 2 < (0.49 * min(h, w)) ** 2
    solid = (alpha > 0.5) & (lum > 3 / 255)
    use = solid & face
    if use.sum() < 0.002 * h * w:
        use = solid
    return max(float(np.median(lum[use])), 4 / 255) if use.any() else 0.5


def find_face(img: Image.Image) -> RimFace:
    """Finds the rim by its spoke holes (see-through, else black). Without any: a circle in the middle."""
    a = _float(img)
    h, w = a.shape[:2]
    holes = _inner_blobs(a[..., 3] < 0.5)
    if not holes.any():
        holes = dark_holes(img)
    cx, cy, r = (w - 1) / 2, (h - 1) / 2, 0.36 * min(h, w)
    r_in = 0.4 * r
    if holes.any():
        (x, y), found = cv2.minEnclosingCircle(cv2.findNonZero(holes.astype(np.uint8)))
        # every rim sheet has the wheel in the middle; a circle elsewhere is some other part
        if np.hypot(x - cx, y - cy) < 0.05 * min(h, w) and found > 0.1 * min(h, w):
            cx, cy, r = float(x), float(y), float(found)
            yy, xx = np.nonzero(holes)
            r_in = float(np.hypot(xx - cx, yy - cy).min())
    # the lip runs outwards until the circle meets the black gaps between the sheet's parts
    edge = min(cx, cy, w - 1 - cx, h - 1 - cy)
    lum = _luma(a[..., :3])
    polar = cv2.warpPolar(lum, (int(edge) + 1, 720), (cx, cy), int(edge) + 1, _POLAR)
    dark = (polar < _DARK * _paint_level(lum, a[..., 3])).mean(axis=0)
    r_out = edge
    start = int(r + 0.02 * min(h, w))
    if start < len(dark) and dark[start] < 0.02:
        gap = np.flatnonzero(dark[start:] > 0.02)
        if len(gap):
            r_out = float(start + gap[0] - 1)
    return RimFace(cx, cy, r_in, r, max(r_out, min(r + 2, edge)))


# ---------------------------------------------------------------------- colour

def shading(template: Image.Image) -> np.ndarray:
    """
    Brightness relative to the plain paint (H x W, 1 = paint). Colour-blind, so a coloured rim works as well.
    On a two-tone rim (dark spokes in a light lip) each large area is measured against its own paint. Otherwise
    white on the darker one would come out grey.
    """
    a = _float(template)
    lum = _luma(a[..., :3])
    level = _paint_level(lum, a[..., 3])
    s = lum / level
    rim = (s >= _DARK) & (a[..., 3] > 0.5)
    if not rim.any():
        return s
    h, w = s.shape
    # local paint tone: holes and gaps take the nearest rim colour, then a wide median drops everything thin
    idx = cv2.distanceTransformWithLabels((~rim).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
    filled = s.ravel()[np.flatnonzero(rim.ravel())[idx - 1]]
    k = max(5, round(0.03 * max(h, w)) | 1)
    tone = cv2.medianBlur((np.clip(filled, 0, 4) * 63).astype(np.uint8), k).astype(np.float32) / 63
    parts = []                                      # (pixels, tone, share of the sheet)
    for mask in (rim & (tone < 0.75), rim & (tone > 1.33)):
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
        for i in range(1, n):
            share = st[i, cv2.CC_STAT_AREA] / s.size
            if share < 0.003:
                continue
            px = lab == i
            lo, mid, hi = np.percentile(s[px], (25, 50, 75))
            if hi - lo < 0.35 * mid:                # one paint, not a gradient
                parts.append((px, float(mid), share))
    tones = [mid for _px, mid, share in parts if share > 0.04]
    for px, mid, _share in parts:                   # small parts only count in the tone of a large area
        if any(abs(mid / t - 1) < 0.2 for t in tones):
            band = cv2.dilate(px.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            # along its border a pixel belongs to whichever paint it is closer to
            own = band & (np.abs(np.log(np.maximum(s, 1e-3) / mid)) < np.abs(np.log(np.maximum(s, 1e-3))))
            s = np.where(own | (px & cv2.erode(px.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)), s / mid, s)
    return s


def shade(rgb: np.ndarray, shadow: np.ndarray, detail: float = 1.0) -> np.ndarray:
    """
    Paints flat colours (0..1, H x W x 3 or one colour) with the template's shading. Plain paint keeps its exact
    colour; grooves get darker, highlights go towards white. detail: 0 = flat, 1 = as in the template, 2 = double.
    """
    s = shadow[..., None]
    paint = np.broadcast_to(np.asarray(rgb, np.float32), shadow.shape + (3,))
    down = np.clip(s / (1 - _GRAIN), 0, 1) ** max(detail, 0.0)
    up = np.clip((s - 1 - _GRAIN) * _HIGHLIGHT * detail, 0, 1)
    out = paint * down + (1 - paint) * up
    return np.where(s < _DARK, paint * np.clip(s, 0, 1), out)       # background and black holes stay black


def compose(template: Image.Image, colour: Optional[Tuple[int, int, int]] = None,
            layer: Optional[Image.Image] = None, detail: float = 1.0) -> Image.Image:
    """
    The finished rim: `colour` (0-255, None = the template's own paint) under the AI `layer`. The template's
    transparency always stays.
    """
    a = _float(template)
    s = shading(template)
    out = a.copy()
    if colour is not None:
        out[..., :3] = shade(np.asarray(colour, np.float32) / 255.0, s, detail)
    if layer is not None:
        if layer.size != template.size:
            # colour and alpha shrink together here, so the clear area's black never bleeds into the edges
            layer = layer.convert("RGBA").resize(template.size, Image.Resampling.LANCZOS)
        la = _float(layer)
        k = la[..., 3:]
        out[..., :3] = out[..., :3] * (1 - k) + shade(la[..., :3], s, detail) * k
    return _image(out)


def same_layout(a: Image.Image, b: Image.Image) -> bool:
    """True when two textures show the same rim (e.g. a recoloured copy), so a design for one fits the other."""
    def small(img):
        s = np.clip(shading(img), 0, 2)
        s[_float(img)[..., 3] < 0.5] = 0
        s[dark_holes(img)] = 0
        return cv2.resize(s, (128, 128), interpolation=cv2.INTER_AREA).ravel()

    x, y = small(a), small(b)
    if x.std() < 1e-3 or y.std() < 1e-3:
        return a.size == b.size
    return float(np.corrcoef(x, y)[0, 1]) > 0.75


# ---------------------------------------------------------------------- AI layer

def ai_guide(template: Image.Image, colour: Tuple[int, int, int] = (200, 200, 200)) -> Image.Image:
    """
    The rim as the AI gets it: painted in a visible colour, see-through wherever there is no rim. The template itself
    is nearly black on black.
    """
    a = _float(compose(template, colour))
    dark = (shading(template) < _DARK).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=4)
    gone = st[:, cv2.CC_STAT_AREA] > 0.0002 * dark.size
    gone[0] = False
    if n > 1:
        a[..., 3] *= ~gone[lab]
    return _image(a)


def tyre_guide(template: Image.Image) -> Image.Image:
    """The tyre as the AI gets it: brightness stretched so the dark rubber, its ring and lettering show."""
    a = np.asarray(template.convert("RGB")).astype(np.float32)
    lum = _luma(a / 255.0) * 255
    lo, hi = np.percentile(lum, (1, 99.5))
    out = np.clip((a - lo) / max(hi - lo, 1.0) * 190 + 40, 0, 255)
    return Image.fromarray(out.astype(np.uint8), "RGB")


def tyre(template: Image.Image, layer: Optional[Image.Image]) -> Image.Image:
    """Lettering on the tyre: its colours exact, with only a little of the rubber's grain in them."""
    return compose(template, None, layer, detail=0.35)


def fit_layer(layer: Image.Image, template: Image.Image) -> Image.Image:
    """
    Makes a whole-rim AI painting cover the rim: scaled to the template when its spoke holes came back slightly
    off, with its colours carried a few pixels on so no base colour shows along the spokes.
    """
    w, h = template.size
    img = layer.convert("RGBA")
    if img.size != (w, h):
        img = img.resize((w, h), Image.Resampling.LANCZOS)
    a = _float(img)
    if has_holes(img) and has_holes(template):
        got, want = find_face(img), find_face(template)
        k = want.r_holes / got.r_holes
        off = np.hypot(got.cx - want.cx, got.cy - want.cy) / min(w, h)
        if 0.95 < k < 1.05 and off < 0.03 and (abs(k - 1) > 0.002 or off > 0.001):
            m = np.float32([[k, 0, want.cx - k * got.cx], [0, k, want.cy - k * got.cy]])
            a[..., :3] *= a[..., 3:]
            a = cv2.warpAffine(a, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            a[..., :3] /= np.maximum(a[..., 3:], 1e-3)
    core = cv2.erode((a[..., 3] > 0.9).astype(np.uint8), np.ones((3, 3), np.uint8))
    if not core.any():
        return _image(a)
    dist, idx = cv2.distanceTransformWithLabels(1 - core, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    near = (dist > 0) & (dist <= 0.012 * max(w, h))
    src = np.flatnonzero(core.ravel())[idx[near] - 1]
    a[near, :3] = a[..., :3].reshape(-1, 3)[src]
    a[near, 3] = 1.0
    return _image(a)


# ---------------------------------------------------------------------- spin

def _spin(pm: np.ndarray, face: RimFace, degrees: float) -> Tuple[np.ndarray, np.ndarray]:
    """Turns a premultiplied picture. Returns (turned picture, average per radius over a full turn)."""
    h, w = pm.shape[:2]
    rn = int(np.ceil(face.r_out)) + 8
    polar = cv2.warpPolar(pm, (rn, _ANGLES), (face.cx, face.cy), rn, _POLAR)
    t = np.arange(_ANGLES)
    k = max(1.0, degrees / 360 * _ANGLES)
    kernel = np.clip(k / 2 + 0.5 - np.minimum(t, _ANGLES - t), 0, 1)
    spectrum = np.fft.rfft(polar, axis=0) * np.fft.rfft(kernel / kernel.sum())[:, None, None]
    turned = np.fft.irfft(spectrum, n=_ANGLES, axis=0).astype(np.float32)
    back = cv2.warpPolar(turned, (w, h), (face.cx, face.cy), rn, _POLAR | cv2.WARP_INVERSE_MAP)
    return back, polar.mean(axis=0)


def _radius(shape, face: RimFace) -> np.ndarray:
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return np.hypot(xx - face.cx, yy - face.cy).astype(np.float32)


def spin_blur(rim: Image.Image, degrees: float = DEFAULT_SPIN, stock_blur: Optional[Image.Image] = None,
              face: Optional[RimFace] = None) -> Image.Image:
    """
    The rim as it looks when it spins: turned over `degrees` around its centre. Parts next to the rim on the sheet
    stay as they are.
    stock_blur: the car's own rim_blur_diff. Its transparency is used as it is, so the rim is exactly as see-through
    as the game's; only the colours come from `rim`.
    Holes painted black (a rim without transparency) count as holes, otherwise they'd smear dark rings into it.
    """
    a = _float(rim)
    face = face or find_face(rim)
    if not has_holes(rim):
        a[dark_holes(rim), 3] = 0
    pm = a.copy()
    pm[..., :3] *= a[..., 3:]
    turned, mean = _spin(pm, face, degrees)
    d = _radius(a.shape, face)

    # Nearly clear spots get the colour of the full turn, so compression and mipmaps can't darken them
    r = np.arange(len(mean))
    solid = mean[:, 3] > 0.01
    if solid.any():
        ring = np.stack([np.interp(r, r[solid], mean[solid, c] / mean[solid, 3]) for c in range(3)], axis=1)
    else:
        ring = np.zeros((len(mean), 3))
    ring = np.stack([np.interp(d, r, ring[:, c]) for c in range(3)], axis=-1).astype(np.float32)
    k = np.clip(turned[..., 3:] * 12, 0, 1)
    turned[..., :3] = turned[..., :3] / np.maximum(turned[..., 3:], 1e-3) * k + ring * (1 - k)

    inside = np.clip(face.r_out - d, 0, 1)[..., None]
    out = a * (1 - inside) + turned * inside
    if stock_blur is not None and has_holes(stock_blur):
        alpha = stock_blur.getchannel("A")
        if alpha.size != rim.size:
            alpha = alpha.resize(rim.size, Image.Resampling.LANCZOS)
        out[..., 3] = np.asarray(alpha).astype(np.float32) / 255.0
    return _image(out)


def match_spin(rim: Image.Image, stock_blur: Image.Image) -> Optional[int]:
    """The spin angle the car's own blur texture was made with, or None when it can't be told."""
    if not has_holes(stock_blur):
        return None
    size = (512, 512)
    small = rim.convert("RGBA").resize(size, Image.Resampling.BILINEAR)
    a = _float(small)
    if not has_holes(small):
        a[dark_holes(small), 3] = 0
        small = _image(a)
    if not has_holes(small):
        return None
    face = find_face(small)
    want = _float(stock_blur.convert("RGBA").resize(size, Image.Resampling.BILINEAR))[..., 3]
    d = _radius(want.shape, face)
    ring = (d > face.r_in) & (d < face.r_holes)

    def error(deg: int) -> float:
        return float(np.abs(_spin(a[..., 3:].repeat(3, axis=2), face, deg)[0][..., 0] - want)[ring].mean())

    coarse = min(range(SPIN_RANGE[0], SPIN_RANGE[1] + 1, 5), key=error)
    best = min((d for d in range(coarse - 4, coarse + 5) if SPIN_RANGE[0] <= d <= SPIN_RANGE[1]), key=error)
    return best if error(best) < 0.15 else None
