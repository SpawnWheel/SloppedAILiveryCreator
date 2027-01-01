"""
AI liveries in two layers: the PAINT (which gets the chrome / metallic / matte finish) and the STICKERS on top
(logos, names, numbers - always normal gloss). Nano Banana 3 returns both from one request.

Checked live 31 Dec 2026 (MCR2000, 1K, thinking high): the two sheets line up, no logo is left in the paint, and the
logos keep the template's rotations. Gemini knows nothing about AMS2 finishes: it only paints flat colour, the app
puts the finish on the paint layer. Pure numpy / PIL - no Qt.
"""

import colorsys
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

AUTO = "Auto"
GLOSS = "Gloss"
LAYERED_FINISHES = ("Metallic", "Chrome", "Matte")
ALPHA_NOISE = 16          # the model leaves faint specks (alpha 1-15) all over a "transparent" sheet
PART_SIDE = 0.2           # a connected shape this long (share of the sheet) is a painted part, not a logo
MAX_PIECES = 100          # more separate logos than this: keep them on one layer
_CLEAR_SHARE = 0.3        # an image that is at least this see-through is a sticker sheet, not the paint


@dataclass
class LiveryLayers:
    """paint: opaque RGBA. stickers: transparent RGBA of the same size, None when the model returned one flat image."""
    paint: Image.Image
    stickers: Optional[Image.Image]
    finish: str = ""

    def composite(self) -> Image.Image:
        out = self.paint.convert("RGBA")
        if self.stickers is not None:
            out = Image.alpha_composite(out, self.stickers)
        out.putalpha(255)
        return out


# ----------------------------------------------------------------------------------------------
# The finish the user asks for
# ----------------------------------------------------------------------------------------------

_FINISH_WORDS = re.compile(r"\b(chrome|chromed|metallic|matte?|matt)\b", re.I)
_NEGATED = re.compile(r"\b(no|not|non|without|never|avoid|isn't|don't)\b[\s\w-]{0,14}$", re.I)
# "chrome wheels", "matte black stripes": a finish for one part, not for the car
_PART = re.compile(
    r"^[\s-]*(?:(?!with\b|and\b|livery\b|car\b|body\b|base\b|paint\b|finish\b|look\b)\w+[\s-]+){0,2}?(wheels?|rims?|helmet|visor|suit|mirrors?|logos?|numbers?|text|lettering|letters|stickers?|"
    r"decals?|stripes?|accents?|details?|trim|outlines?|pinstripes?|lines?|splitter|sills?|wing|spoiler|roof|bonnet|hood)\b",
    re.I)


def detect_finish(text: str) -> str:
    """The car's finish as written in the design prompt ("a chrome livery with ..."), else "Gloss"."""
    for m in _FINISH_WORDS.finditer(text or ""):
        clause = re.split(r"[.,;:\n]", text[:m.start()])[-1]
        if _NEGATED.search(clause) or _PART.match(re.split(r"[.,;:\n]", text[m.end():])[0]):
            continue
        word = m.group(1).lower()
        return "Chrome" if word.startswith("chrome") else "Metallic" if word == "metallic" else "Matte"
    return GLOSS


# ----------------------------------------------------------------------------------------------
# What the model is told
# ----------------------------------------------------------------------------------------------

_COLOUR_HINT = {
    "Chrome": "Where the brief asks for plain chrome or silver, paint flat light grey #E6E6E6; coloured chrome is that "
              "flat colour. Never paint mirror reflections, a horizon line or a chrome gradient.",
    "Metallic": "Paint the flat body colour only. Never paint flakes, sparkle or sheen.",
    "Matte": "Paint the flat body colour only. Never paint a dull or textured surface.",
}


def layer_rules(finish: str) -> str:
    """Added to the end of a livery request: return the paint and the stickers as two images."""
    low = finish.lower()
    return (
        "OUTPUT FORMAT - TWO SEPARATE LAYERS (this replaces any instruction above to return a single image):\n"
        "Design the livery as one design, but return it as exactly 2 separate full-canvas registered images of the "
        "same sheet, in this order:\n"
        "(1) PAINT: the complete painted sheet, fully opaque - base colours, stripes, fades and graphic shapes only. It "
        "has NO logo, sponsor name, driver name, race number, text or badge anywhere, and no blank patches or outlines "
        f"where they will go. The game turns this whole layer {low} by itself, so paint flat, even colour: no shine, "
        f"reflections, highlights or shadows, and no lighter or darker areas that follow the bodywork. {_COLOUR_HINT[finish]}\n"
        "(2) STICKERS: only the logos, sponsor names, driver name and race numbers, on a fully transparent background, "
        "each at the exact place, size and rotation where it belongs on the sheet of image (1). Every one must stand out "
        "clearly from the paint under it: white or light versions only on dark paint, black or dark versions on white, "
        "silver, chrome or other light paint. No panel outlines or "
        f"background colour. Only if the brief says that a part must NOT be {low} (for example gloss black sills), that "
        "part goes in this layer too, in the same place.\n"
        "Both images use the same canvas as Image 1: do not re-center, enlarge, rotate or crop. Placing (2) on top of "
        "(1) must give the finished livery.")


# ----------------------------------------------------------------------------------------------
# What comes back
# ----------------------------------------------------------------------------------------------

def _clear_share(img: Image.Image) -> float:
    if "A" not in img.getbands():
        return 0.0
    return float((np.asarray(img.getchannel("A").resize((256, 256), Image.Resampling.BOX)) < ALPHA_NOISE).mean())


def drop_alpha_noise(img: Image.Image) -> Image.Image:
    a = np.asarray(img.convert("RGBA")).copy()
    a[a[..., 3] < ALPHA_NOISE] = 0
    return Image.fromarray(a, "RGBA")


def sort_layers(images: List[Image.Image], finish: str = "") -> LiveryLayers:
    """
    Tells paint and stickers apart by transparency, not by order. More than one sticker sheet is merged. One flat
    image (the model ignored the layer request) becomes the paint with stickers None: a paid result is never lost.
    """
    if not images:
        raise ValueError("no images")
    shares = [_clear_share(i) for i in images]
    solid = [i for i, s in enumerate(shares) if s < _CLEAR_SHARE]
    base = solid[0] if solid else int(np.argmin(shares))     # no solid one: the paint came with a clear background
    paint = images[base].convert("RGBA")
    flat = Image.new("RGBA", paint.size, (18, 20, 24, 255))
    flat.alpha_composite(paint)
    stickers = None
    for i, img in enumerate(images):
        if i == base or i in solid:
            continue
        sheet = drop_alpha_noise(img)
        if sheet.size != flat.size:
            sheet = sheet.resize(flat.size, Image.Resampling.LANCZOS)
        stickers = sheet if stickers is None else Image.alpha_composite(stickers, sheet)
    if stickers is not None and stickers.getchannel("A").getbbox() is None:
        stickers = None
    return LiveryLayers(flat, stickers, finish)


def warp_stickers(stickers: Image.Image, warp: Optional[np.ndarray]) -> Image.Image:
    """The same move template_fit.align() made to the paint, on the transparent sheet (premultiplied: no dark rims)."""
    if warp is None:
        return stickers
    import cv2

    a = np.asarray(stickers.convert("RGBA")).astype(np.float32)
    a[..., :3] *= a[..., 3:] / 255.0
    a = cv2.warpAffine(a, warp, stickers.size, flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    alpha = a[..., 3:]
    a[..., :3] = np.where(alpha > 0, a[..., :3] * 255.0 / np.maximum(alpha, 1e-3), 0)
    return Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8), "RGBA")


def merge_area_edit(old: LiveryLayers, edited: Image.Image, area: Image.Image) -> LiveryLayers:
    """
    An area edit comes back as one flat picture. Outside the changed pixels both layers stay as they were. Per marked
    area: when most of it changed, it was repainted -> paint; otherwise the change is a logo / number / text -> stickers.
    """
    import cv2

    W, H = old.paint.size
    before = np.asarray(old.composite().convert("RGB")).astype(np.int16)
    new = np.asarray(edited.convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
                     if edited.size != (W, H) else edited.convert("RGB")).astype(np.int16)
    paint = np.asarray(old.paint.convert("RGBA")).copy()
    stick = (np.asarray(old.stickers).copy() if old.stickers is not None else np.zeros((H, W, 4), np.uint8))
    changed = np.abs(new - before).max(2) > 12
    zone = (np.asarray(area.convert("L").resize((W, H), Image.Resampling.NEAREST)) > 127).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(zone, np.ones((9, 9), np.uint8)))
    for i in range(1, n):
        x, y, w, h = stats[i][:4]
        box = (slice(y, y + h), slice(x, x + w))
        ch = changed[box] & (lab[box] == i)
        if not ch.any():
            continue
        off_paint = np.abs(new[box] - paint[box][..., :3].astype(np.int16)).max(2) > 40
        p, s = paint[box], stick[box]
        s[ch] = 0
        if float((ch & off_paint).sum()) > 0.5 * float((lab[box] == i).sum()):
            p[ch, :3] = new[box][ch]
        else:
            logo = ch & off_paint
            s[logo, :3] = new[box][logo]
            s[logo, 3] = 255
    return LiveryLayers(Image.fromarray(paint, "RGBA"), Image.fromarray(stick, "RGBA"), old.finish)


# ----------------------------------------------------------------------------------------------
# The AMS2 base livery that shows the finish
# ----------------------------------------------------------------------------------------------

def main_hue(paint: Image.Image) -> Optional[float]:
    """Hue (0-360) most of the coloured paint has, None for a black / grey / white car."""
    a = np.asarray(paint.convert("RGB").resize((256, 256), Image.Resampling.BOX)).reshape(-1, 3).astype(np.float32)
    hi, lo = a.max(1), a.min(1)
    col = a[(hi > 45) & ((hi - lo) > 0.35 * hi)]
    if len(col) < 0.08 * len(a):
        return None
    hist = np.zeros(36)
    for r, g, b in col:
        h, _, _ = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
        hist[int(h * 36) % 36] += 1
    smooth = hist + np.roll(hist, 1) + np.roll(hist, -1)
    return float(np.argmax(smooth) * 10 + 5)


def pick_base_livery(finish: str, bases: List[str], paint: Optional[Image.Image] = None) -> Optional[str]:
    """
    The car's base livery that shows `finish`, None when it has no fitting one. Metallic bases have a fixed sheen
    colour, so the one nearest the paint is taken (silver is neutral: for grey cars, and before a wrong colour).
    """
    from src.core.finish_maps import is_chrome_base

    def find(*names) -> Optional[str]:
        return next((b for n in names for b in bases if b.lower() == n.lower()), None)

    if finish == "Chrome":
        return find("Chrome") or next((b for b in bases if is_chrome_base(b)), None)
    if finish == "Matte":
        return find("Matte")
    if finish != "Metallic":
        return None
    hue = main_hue(paint) if paint is not None else None
    if hue is None:
        return find("SilverMetallic")
    if hue < 20 or hue >= 325:
        return find("RedMetallic", "SilverMetallic")
    if hue < 65:
        return find("OrangeMetallic", "BronzeMetallic", "SilverMetallic")
    if hue < 175:
        return find("GreenMetallic", "SilverMetallic")
    if hue < 280:
        return find("BlueMetallic", "SilverMetallic")
    return find("SilverMetallic")


def painted_parts(stickers: Image.Image) -> np.ndarray:
    """Mask of the long connected shapes on the sticker sheet: painted parts (gloss sills), not logos or lettering."""
    import cv2

    a = np.asarray(stickers.getchannel("A"))
    n, lab, stats, _ = cv2.connectedComponentsWithStats((a >= ALPHA_NOISE).astype(np.uint8))
    long_side = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    big = (long_side >= PART_SIDE * max(stickers.size)) & (np.arange(n) > 0)
    return big[lab]


def separate(stickers: Image.Image) -> Tuple[Optional[Image.Image], list]:
    """(painted parts as one sheet or None, every logo / name / number as its own src.core.stickers.Sticker)."""
    from src.core.stickers import split

    a = np.asarray(stickers.convert("RGBA"))
    part = painted_parts(stickers)
    logos = a.copy()
    logos[part] = 0
    pieces = split(Image.fromarray(logos, "RGBA"), np.full(a.shape[:2], 255, np.uint8), max_stickers=MAX_PIECES)
    # reading order (top to bottom, left to right), so the layer numbers are easy to follow
    row = max(1, stickers.height // 12)
    pieces.sort(key=lambda s: (int(s.y // row), s.x))
    if not part.any():
        return None, pieces
    sheet = a.copy()
    sheet[~part] = 0
    return Image.fromarray(sheet, "RGBA"), pieces


def zone_warning(stickers: Optional[Image.Image], zones: List[Image.Image]) -> str:
    """Note when a sticker lies in a Template Notes out-of-bounds zone (free check, no AI request)."""
    if stickers is None or not zones:
        return ""
    # A long painted part (e.g. gloss black sills) may run through a zone: only logos, text and numbers may not
    solid = (np.asarray(stickers.getchannel("A")) > 127) & ~painted_parts(stickers)
    hit = 0
    for z in zones:
        m = np.asarray(z.convert("L").resize(stickers.size, Image.Resampling.NEAREST)) > 127
        hit += int((solid & m).sum() > 0.002 * max(1, int(m.sum())))
    if not hit:
        return ""
    return (f"a sticker lies in {hit} out-of-bounds zone{'s' if hit > 1 else ''} - move it in the Paint Editor "
            "(press V and drag it)")


def split_note(layers: LiveryLayers) -> Tuple[bool, str]:
    """(ok, text for the status bar) after a layered request."""
    if layers.stickers is None:
        return False, (f"WARNING: the AI returned one flat picture, so the logos are part of the {layers.finish.lower()} "
                       "paint - Generate again to get them as a separate layer")
    return True, f"{layers.finish} paint + stickers as separate layers"
