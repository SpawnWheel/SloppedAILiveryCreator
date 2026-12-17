"""
In-game finish maps for an AMS2 body livery: BODY alpha ("paint fx"), SPEC and FRESNEL.

How AMS2 uses them (Reiza forum "User Livery Overrides" thread - community tests, 2022-2024):
  FRESNEL  (DXT1, no alpha)  BLACK = full chrome, WHITE = regular paint, grey in between. Brightness only.
  SPEC     (DXT5)            RGB = colour / strength of the shine. A coloured SPEC tints chrome (red chrome);
                             the BODY colour does NOT - black fresnel washes the body colour out.
  BODY alpha                 On Matte / *Metallic base liveries: BLACK = full matte / metallic effect,
                             WHITE = regular gloss. SPEC and FRESNEL do nothing on those bases.
  Plain chrome recipe        FRESNEL black, BODY grey ~100-150, SPEC grey ~180-220 (gives DARK chrome, see below).

Verified in game (mcr2000, 2026-11-21, six-band test livery):
  * The maps only work with BASELIVERY="Chrome". On "Default" AMS2 ignored SPEC / FRESNEL completely.
  * Chrome base: FRESNEL black = mirror chrome, white = normal paint (stickers on chrome work).
  * Chrome base: BODY alpha must stay 255. Black alpha gave a broken, noisy dark finish.
Verified in game (mcr2000, 2026-11-22, chrome brightness bands, all FRESNEL black):
  * SPEC sets the chrome's brightness: SPEC 255 was clearly brighter than SPEC 206 (same BODY 140).
  * BODY colour does not brighten it: BODY 255 + SPEC 206 still looked dark; BODY 200 vs 255 (SPEC 255) looked
    the same. So bright mirror chrome = SPEC 255, and the chrome colour goes straight into SPEC.

Each pixel gets one finish label (from the Paint Editor's layer finishes). This module turns the colour texture +
label map into the files the installer writes. Pure numpy / PIL - no Qt.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
from PIL import Image

PAINT, CHROME, STICKER, MATTE, METALLIC = range(5)
FINISH_NAMES = ["Paint", "Chrome", "Sticker", "Matte", "Metallic"]
FINISH_INDEX = {n.lower(): i for i, n in enumerate(FINISH_NAMES)}

FINISH_HELP = {
    "Paint": "Normal car paint. Uses the Gloss Level and Base Livery from the Install & Export tab.",
    "Chrome": "Mirror chrome in game (installs with the car's 'Chrome' base livery). The colour you paint tints "
              "the chrome: white / light grey = plain chrome, red = red chrome, dark = dark chrome.",
    "Sticker": "Vinyl decal: normal glossy sticker, never chrome / matte / metallic - even on a chrome or "
               "metallic car.",
    "Matte": "Flat, no shine. Needs the car's 'Matte' base livery to show fully.",
    "Metallic": "Metallic flake. Needs a Metallic base livery (e.g. GreenMetallic) - the metallic colour comes "
                "from that base.",
}

# SPEC values (grey levels). The F1 2024 skin pack in the user's install uses ~115 for paint and white for logos.
SPEC_PAINT = 115
SPEC_STICKER = 160
SPEC_MATTE = 55
SPEC_MATTE_ALPHA = 20


def finish_index(name: str) -> int:
    return FINISH_INDEX.get((name or "").strip().lower(), PAINT)


def is_chrome_base(base_livery: str) -> bool:
    return "chrome" in (base_livery or "").lower() and "metallic" not in (base_livery or "").lower()


def is_special_base(base_livery: str) -> bool:
    """Matte / metallic base liveries: their effect is placed with BODY alpha (black = full effect)."""
    b = (base_livery or "").lower()
    return "matte" in b or "metallic" in b


@dataclass
class FinishResult:
    body: Image.Image                                   # RGBA - colour + paint-fx alpha
    maps: Dict[str, Image.Image] = field(default_factory=dict)  # {"SPEC": RGBA, "FRESNEL": RGB} when needed
    counts: Dict[str, float] = field(default_factory=dict)      # share of the sheet per finish (0..1)

    def summary(self) -> str:
        parts = [f"{n} {v * 100:.0f}%" for n, v in self.counts.items() if v >= 0.005 and n != "Paint"]
        return ", ".join(parts)


CHROME_SILVER = 230   # the editor's "plain silver chrome" colour -> full-brightness SPEC


def chrome_spec_rgb(rgb: np.ndarray) -> np.ndarray:
    """SPEC under chrome = the chrome's brightness and colour (verified in game: SPEC 255 = bright mirror chrome).
    Silver (230) and white -> 255; red -> bright red chrome; dark grey -> dark / black chrome."""
    return np.clip(rgb * (255.0 / CHROME_SILVER), 0, 255)


def chrome_body_rgb(rgb: np.ndarray) -> np.ndarray:
    """BODY colour under chrome. It barely shows (black fresnel washes it out) and does not brighten the chrome;
    kept light and in the same colour inside the area. The rim takes the neighbouring paint colour instead
    (bleed_edge_colours), or the filtered edge shows as a light line next to dark paint."""
    return np.clip(rgb * 0.85, 0, 255)


CHROME_EDGE_BLEED = 8   # px at a 4096 sheet: chrome rim whose BODY colour copies the paint next to it


def bleed_edge_colours(body_rgb: np.ndarray, chrome: np.ndarray, band: int) -> None:
    """
    In place: chrome pixels within `band` px of a non-chrome pixel take that nearest pixel's colour.
    Why: the game filters FRESNEL across texels and mip levels, so the chrome edge is drawn partly as normal paint.
    With the light chrome BODY colour under it, that rim showed as a thin white line next to dark paint
    (mcr2000, 2026-12-13). With the neighbour's colour there, the half-paint rim matches the paint beside it.
    """
    if band <= 0 or not chrome.any() or chrome.all():
        return
    try:
        import cv2  # type: ignore
    except Exception:  # pragma: no cover - cv2 is in requirements
        cv2 = None
    if cv2 is not None:
        # distance / index of the nearest non-chrome pixel (zero pixels are labelled 1..N in raster order)
        dist, lab = cv2.distanceTransformWithLabels(chrome.astype(np.uint8), cv2.DIST_L2, 5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
        rim = chrome & (dist <= band)
        if not rim.any():
            return
        outside = np.flatnonzero(~chrome.ravel())
        src = outside[lab[rim] - 1]
        flat = body_rgb.reshape(-1, body_rgb.shape[-1])
        flat[np.flatnonzero(rim.ravel())] = flat[src]
        return
    known = ~chrome
    for _ in range(band):   # grow the outside colours inwards one pixel per step (4-neighbour average)
        acc = np.zeros_like(body_rgb, dtype=np.float32)
        cnt = np.zeros(chrome.shape, np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            k = np.roll(known, (dy, dx), (0, 1))
            acc += np.roll(body_rgb, (dy, dx), (0, 1)) * k[..., None]
            cnt += k
        new = ~known & (cnt > 0)
        if not new.any():
            break
        body_rgb[new] = acc[new] / cnt[new][:, None]
        known = known | new


def build_finish_textures(texture: Image.Image, labels: Optional[np.ndarray], paint_alpha: int = 255,
                          special_base: bool = False, chrome_base: bool = False,
                          base_alpha: Optional[Image.Image] = None) -> FinishResult:
    """
    texture      colour livery (any mode); its own alpha is ignored
    labels       uint8 finish label per pixel (PAINT/CHROME/...), any size - resized to the texture. None = all Paint.
    paint_alpha  BODY alpha for Paint pixels on a normal base (the Gloss Level: 255 gloss ... 80 matte-ish)
    special_base Matte / Metallic base: Paint pixels get alpha 0 so the base's effect shows (white alpha = off)
    chrome_base  'Chrome' base livery (the only one where the maps work): alpha stays 255 everywhere, and the maps
                 are written whenever there is a label map, so non-chrome layers come out as normal paint.
    base_alpha   the paint-fx mask of a livery opened from AMS2 (its BODY alpha, any mode/size). Paint pixels
                 keep it instead of one flat value, so adding a decal to an opened matte livery doesn't turn
                 the stickers baked into it matte too.
    """
    rgb_img = texture.convert("RGB")
    W, H = rgb_img.size
    rgb = np.asarray(rgb_img).astype(np.float32)

    if labels is None:
        lab = np.zeros((H, W), np.uint8)
    else:
        lab = np.asarray(labels, np.uint8)
        if lab.shape != (H, W):
            lab = np.asarray(Image.fromarray(lab, "L").resize((W, H), Image.Resampling.NEAREST))

    chrome = lab == CHROME
    if chrome_base:
        alpha = np.full((H, W), 255, np.uint8)   # anything lower breaks the chrome shader (noisy dark finish)
    else:
        alpha = np.full((H, W), 0 if special_base else int(paint_alpha), np.uint8)
        if base_alpha is not None:
            src = base_alpha.getchannel("A") if base_alpha.mode in ("RGBA", "LA") else base_alpha.convert("L")
            if src.size != (W, H):
                src = src.resize((W, H), Image.Resampling.BILINEAR)
            paint = lab == PAINT
            alpha[paint] = np.asarray(src, np.uint8)[paint]
        alpha[(lab == STICKER) | chrome] = 255
        alpha[(lab == MATTE) | (lab == METALLIC)] = 0

    body_rgb = rgb.copy()
    if chrome.any():
        body_rgb[chrome] = chrome_body_rgb(rgb[chrome])
        bleed_edge_colours(body_rgb, chrome, max(2, round(CHROME_EDGE_BLEED * max(W, H) / 4096)))
    body = Image.fromarray(np.dstack([body_rgb.astype(np.uint8), alpha]), "RGBA")

    total = float(lab.size)
    counts = {n: float((lab == i).sum()) / total for i, n in enumerate(FINISH_NAMES)}
    result = FinishResult(body=body, counts=counts)

    if chrome.any() or (chrome_base and labels is not None):
        fres = np.full((H, W), 255, np.uint8)
        fres[chrome] = 0
        spec = np.empty((H, W, 4), np.uint8)
        spec[..., :3] = SPEC_PAINT
        spec[..., 3] = 255
        spec[lab == STICKER, :3] = SPEC_STICKER
        matte = lab == MATTE
        spec[matte, :3] = SPEC_MATTE
        spec[matte, 3] = SPEC_MATTE_ALPHA
        spec[chrome, :3] = chrome_spec_rgb(rgb[chrome]).astype(np.uint8)
        result.maps["SPEC"] = Image.fromarray(spec, "RGBA")
        result.maps["FRESNEL"] = Image.fromarray(np.dstack([fres] * 3), "RGB")
    return result
