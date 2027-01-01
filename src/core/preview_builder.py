"""
Builds the AMS2 in-game menu preview (PREVIEWIMAGE) from a screenshot of the livery in the game.

Pipeline
  1. Find the car       - Gemini vision (segmentation mask + bounding box + wheel contact points + facing),
                          optional local `rembg` matte, OpenCV GrabCut refinement. Falls back to a
                          purely local cut-out when no API key is set.
  2. Level it           - rotation from the two tyre contact points (AI points snapped to the mask's
                          lowest pixels, or found from the mask alone), so the car sits flat.
  3. Cut it out         - soft alpha (guided-filter edges), background colour removed from the edges.
  4. Place it           - rotated, optionally mirrored, cropped, scaled to fill a consistent frame and
                          bottom-anchored on a transparent PREVIEW_WIDTH x PREVIEW_HEIGHT canvas.

Everything except the Gemini calls is pure numpy / OpenCV / Pillow so it can be unit-tested offline.
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
from dataclasses import dataclass, field, replace
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from src.core.ai_costs import costs
from src.utils.constants import PREVIEW_HEIGHT, PREVIEW_WIDTH

# Where the car sits on the canvas (fractions of the canvas). Matches the framing of the side-profile
# previews in community skin packs: car fills ~84 % of the width, wheels rest just above the bottom edge.
FRAME_MAX_WIDTH = 0.84
FRAME_MAX_HEIGHT = 0.78
FRAME_BOTTOM = 0.93

MAX_AUTO_LEVEL_DEG = 12.0   # bigger tilts are perspective (3/4 views), not a crooked camera
ANALYSIS_LONG_SIDE = 1024   # GrabCut work resolution (edges are refined at full res afterwards)
AI_LONG_SIDE = 1536         # image size sent to Gemini


DEFAULT_VISION_MODELS = ["gemini-2.5-flash", "gemini-3-flash-preview", "gemini-2.5-pro"]

ProgressFn = Optional[Callable[[str], None]]


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------

@dataclass
class CarAnalysis:
    """What we learned about the car in the screenshot (all coordinates in source pixels)."""
    alpha: np.ndarray                      # (H, W) float32 0..1 - the car's matte
    level_angle: float = 0.0               # degrees, PIL convention (positive = rotate counter-clockwise)
    facing: str = "unknown"                # "left" / "right" / "toward" / "away" / "unknown"
    view: str = "unknown"                  # "side" / "three_quarter" / "front" / "rear" / ...
    box: Optional[Tuple[int, int, int, int]] = None   # x0, y0, x1, y1
    contacts: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None  # ((x, y), (x, y)) left, right
    method: str = ""
    notes: List[str] = field(default_factory=list)
    ai: Optional["AIHints"] = None
    closed_cockpit: Optional[bool] = None   # True = roof + windows (fill window holes), False = open car / cage


@dataclass
class PreviewParams:
    """User fine-tuning on top of the automatic placement."""
    rotation: float = 0.0     # extra degrees (counter-clockwise) on top of the auto level
    scale: float = 1.0        # 1.0 = auto fit
    offset_x: float = 0.0     # fraction of canvas width
    offset_y: float = 0.0     # fraction of canvas height
    mirror: bool = False      # flip horizontally (mirrors lettering too!)
    edge_softness: float = 1.0  # px of extra feathering on the matte
    fill_gaps: bool = True      # fill holes enclosed by the car (windows, rims) with the screenshot's pixels
    # Reference framing: the car is fitted into this box (canvas px: x0, y0, x1, y1 - the car's box in a reference
    # preview, see reference_box) instead of the default frame - centred across it, wheels on its bottom edge.
    fit_box: Optional[Tuple[int, int, int, int]] = None
    width: int = PREVIEW_WIDTH
    height: int = PREVIEW_HEIGHT


# ---------------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------------

@dataclass
class AIHints:
    """Raw Gemini answer, kept so the cut-out can be redone (e.g. with a user box) without another request."""
    box: Optional[Tuple[int, int, int, int]] = None     # source px
    prob: Optional[np.ndarray] = None                   # probability map, any resolution (resized as needed)
    geometry: dict = field(default_factory=dict)
    matte: Optional[np.ndarray] = None                  # green-screen matte at source resolution (0..1)
    matte_box: Optional[Tuple[int, int, int, int]] = None  # user box the matte was made for (None = AI box)
    mask_source: str = ""


def analyse_screenshot(
    image: Image.Image,
    api_key: Optional[str] = None,
    models: Optional[List[str]] = None,
    use_ai: bool = True,
    use_rembg: bool = True,
    progress: ProgressFn = None,
    box_hint: Optional[Tuple[int, int, int, int]] = None,
    ai_hints: Optional[AIHints] = None,
    image_models: Optional[List[str]] = None,
    auto_level: bool = False,
    locate: bool = False,
) -> CarAnalysis:
    """
    Finds, cuts out and levels the car in an AMS2 screenshot.
    box_hint: a rectangle around the car drawn by the user (source px) - overrides the AI box.
    ai_hints: reuse an earlier Gemini answer instead of asking again.
    """
    say = progress or (lambda _m: None)
    src = image.convert("RGB")
    W, H = src.size
    notes: List[str] = []
    methods: List[str] = []

    # GrabCut work resolution
    k = min(1.0, ANALYSIS_LONG_SIDE / max(W, H))
    work = src.resize((max(1, round(W * k)), max(1, round(H * k))), Image.Resampling.LANCZOS) if k < 1 else src
    w_rgb = np.asarray(work)
    wh, ww = w_rgb.shape[:2]

    hints = ai_hints
    ai_on = bool(use_ai and api_key)
    if ai_on and hints is None and locate:
        try:
            say("Asking Gemini where the car is...")
            kai = min(1.0, AI_LONG_SIDE / max(W, H))
            ai_img = src.resize((max(1, round(W * kai)), max(1, round(H * kai))), Image.Resampling.LANCZOS) \
                if kai < 1 else src
            box, prob, geometry = gemini_locate_car(ai_img, api_key, models)
            if box is not None:
                box = tuple(int(round(v / kai)) for v in box)
            hints = AIHints(box=box, prob=prob, geometry=geometry)
        except Exception as e:  # network, quota, model missing... the green-screen may still work
            notes.append(f"AI car location failed ({str(e)[:120]})")
            hints = AIHints()
    if ai_on and (hints is None or hints.matte is None):
        # The outline: the image model repaints the background green; every green pixel = background.
        # Always the FULL screenshot: cropped requests made the model green only a halo around the car.
        # The user's box then removes anything the model left outside the car (doors, walls...).
        hints = hints or AIHints()
        try:
            say("Asking Gemini to green-screen the background (10-40 s)...")
            matte, info = gemini_green_screen_matte(src, api_key, image_models, progress=say,
                                                    region=None, car_box=box_hint)
            hints.matte = matte
            hints.mask_source = "Gemini green-screen" + (f" ({info})" if info else "")
            if "looked incomplete" in info:
                notes.append("The AI only partly green-screened the background (see cache/preview_debug/runs/). "
                             "Try '↻ Redo AI cut-out', or drag a box close around the car.")
            if hints.box is None:
                hints.box = _bbox(matte > 0.5)
        except Exception as e:
            notes.append(f"AI green-screen cut-out failed ({str(e)[:160]})")
    if hints is not None and hints.matte is None and hints.prob is None and hints.box is None and not hints.geometry:
        hints = None
    if ai_on and (hints is None or hints.matte is None):
        notes.append("Used the local cut-out - drag a box around the car to help it.")
    elif not ai_on and use_ai and hints is None:
        notes.append("No Gemini API key - draw a box around the car for a better local cut-out.")
    if hints is not None and (hints.mask_source or hints.box):
        methods.append(hints.mask_source or "Gemini box")
    hints = hints or AIHints()
    geometry = hints.geometry or {}

    rembg_alpha = None
    if use_rembg:
        say("Running local background removal...")
        rembg_alpha = _rembg_matte(work)
        if rembg_alpha is not None:
            methods.append("rembg")

    box_src = box_hint or hints.box
    work_box = None
    if box_src is not None:
        work_box = tuple(int(round(v * k)) for v in box_src)
    prob = None
    if hints.prob is not None and box_hint is None:
        prob = cv2.resize(hints.prob.astype(np.float32), (ww, wh), interpolation=cv2.INTER_LINEAR)
    elif hints.prob is not None and box_hint is not None:
        # user box wins, but the AI mask still helps inside it
        prob = cv2.resize(hints.prob.astype(np.float32), (ww, wh), interpolation=cv2.INTER_LINEAR)
        x0, y0, x1, y1 = work_box
        keep = np.zeros_like(prob)
        keep[max(0, y0):y1, max(0, x0):x1] = 1
        prob = prob * keep
        if prob.max() < 0.5:
            prob = None
    if box_hint is not None:
        methods.append("your box")

    say("Cutting out the car...")
    use_matte = hints.matte is not None
    if use_matte:
        # the green-screen matte is already a full-resolution outline - just tidy it up
        m = hints.matte
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
        if box_hint is not None:
            # "the car is inside this box": drop anything the AI left outside it
            x0, y0, x1, y1 = box_hint
            pad = 4
            keep = np.zeros_like(m)
            keep[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad] = 1
            m = m * keep
            m = drop_box_edge_leftovers(m, box_hint)
        hard_full = _clean_matte(m > 0.5)
        if hard_full.sum() < 50:
            raise RuntimeError("Could not find a car in this screenshot.")
        soft = np.where(hard_full | ((m > 0.15) & (cv2.dilate(hard_full.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)),
                        m, 0).astype(np.float32)
        say("Refining edges...")
        alpha = _refine_matte(np.asarray(src), soft)
        hard = cv2.resize(hard_full.astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST) > 0
    else:
        if hints.matte is not None and prob is None:  # AI off: old matte as a hint inside the new box
            prob = cv2.resize(hints.matte, (ww, wh), interpolation=cv2.INTER_LINEAR)
            if box_hint is not None:
                x0, y0, x1, y1 = work_box
                keep = np.zeros_like(prob)
                keep[max(0, y0):y1, max(0, x0):x1] = 1
                prob = prob * keep
        seed = _build_seed((wh, ww), work_box, prob, rembg_alpha)
        hard = _grabcut(w_rgb, seed)
        methods.append("GrabCut")
        hard = _clean_mask(hard, work_box)
        if hard.sum() < 50:
            raise RuntimeError("Could not find a car in this screenshot.")

        # Back to full resolution with soft, edge-aware alpha
        say("Refining edges...")
        soft = cv2.resize(hard.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        alpha = _guided_alpha(np.asarray(src), soft, radius=max(2, round(2 / max(k, 1e-6))))

    box = _bbox(alpha > 0.5)

    # Levelling
    say("Levelling the car...")
    view = str(geometry.get("view", "unknown") or "unknown").lower()
    facing = str(geometry.get("facing", "unknown") or "unknown").lower()
    contacts = None
    angle = 0.0
    if view in ("side", "unknown", ""):
        # tyres touch a flat road: the line through both contact points must be horizontal
        ai_pts = _ai_contacts(geometry, W, H)
        if ai_pts is not None and hints.prob is not None:
            # AI mask excludes the ground shadow, so the mask's lowest pixels near the AI points are the tyres
            contacts = find_wheel_contacts(alpha > 0.5, hint=ai_pts)
        if contacts is None and hints.matte is not None:
            contacts = find_wheel_contacts(alpha > 0.5, hint=ai_pts)  # green-screen drops the shadow too
        if contacts is None:
            # wheels found as circles - not fooled by a dark ground shadow stuck to the cut-out
            found = find_wheels_hough(np.asarray(src), alpha > 0.5, return_circles=True)
            if found is not None:
                contacts, wheels = found
                if hints.prob is None:
                    # no AI mask -> the cut-out probably caught the ground shadow: redo it knowing where
                    # the road is (below the tyres = background) and where the wheels are (car)
                    say("Removing the ground shadow...")
                    alpha = _recut_with_ground(src, w_rgb, k, hard, contacts, wheels, alpha)
                alpha = _cut_below_ground(alpha, contacts)
        if contacts is None:
            contacts = find_wheel_contacts(alpha > 0.5, hint=ai_pts)
        if contacts is not None:
            (xl, yl), (xr, yr) = contacts
            angle = math.degrees(math.atan2(yr - yl, xr - xl))
    else:
        # 3/4, front, rear views: the contact line is sloped by perspective - only undo camera roll
        roll = geometry.get("camera_roll_degrees")
        if isinstance(roll, (int, float)):
            angle = float(roll)
    if not auto_level:
        # default: keep the car exactly as framed in the screenshot (use the Rotation slider to tilt it)
        angle = 0.0
    if abs(angle) > MAX_AUTO_LEVEL_DEG:
        notes.append(f"Ignored a {angle:.1f}° tilt (looks like camera perspective, not a crooked car).")
        angle = 0.0

    if facing == "left":
        notes.append("Car faces left. Tick 'Mirror' to face right - note this also mirrors any lettering.")

    return CarAnalysis(
        alpha=alpha.astype(np.float32),
        level_angle=float(angle),
        facing=facing,
        view=view,
        box=box,
        contacts=contacts,
        method=" + ".join(methods),
        notes=notes,
        ai=hints,
        closed_cockpit=geometry.get("closed_cockpit") if isinstance(geometry.get("closed_cockpit"), bool) else None,
    )


def compose_preview(image: Image.Image, analysis: CarAnalysis, params: Optional[PreviewParams] = None) -> Image.Image:
    """Places the cut-out car on a transparent canvas of the AMS2 preview size."""
    p = params or PreviewParams()
    src = image.convert("RGB")
    alpha_full = analysis.alpha
    if alpha_full.shape != (src.height, src.width):
        alpha_full = cv2.resize(alpha_full, (src.width, src.height), interpolation=cv2.INTER_LINEAR)

    # crop around the car first (everything below is then cheap enough for live slider updates)
    bx = _bbox(alpha_full > 0.02)
    if bx is None:
        return Image.new("RGBA", (p.width, p.height), (0, 0, 0, 0))
    pad = 16
    x0, y0 = max(0, bx[0] - pad), max(0, bx[1] - pad)
    x1, y1 = min(src.width, bx[2] + pad), min(src.height, bx[3] + pad)
    rgb = np.asarray(src.crop((x0, y0, x1, y1))).astype(np.float32)
    alpha = alpha_full[y0:y1, x0:x1].astype(np.float32)
    if p.fill_gaps:
        alpha = fill_enclosed_gaps(alpha)

    if p.edge_softness > 0.05:
        s = float(p.edge_softness)
        alpha = cv2.GaussianBlur(alpha, (0, 0), s)
        # keep the core solid, only soften the rim
        alpha = np.clip((alpha - 0.5) * (1.0 + 1.0 / (1.0 + s)) + 0.5, 0, 1)

    rgb = _decontaminate(rgb, alpha)
    rgba = np.dstack([rgb, alpha * 255.0]).clip(0, 255).astype(np.uint8)
    car = Image.fromarray(rgba, "RGBA").convert("RGBa")  # premultiplied: no dark fringes when resampling

    angle = analysis.level_angle + p.rotation
    if abs(angle) > 0.01:
        car = car.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    if p.mirror:
        car = car.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    a = np.asarray(car)[:, :, 3]
    bb = _bbox(a > 8)
    if bb is None:
        return Image.new("RGBA", (p.width, p.height), (0, 0, 0, 0))
    car = car.crop((bb[0], bb[1], bb[2], bb[3]))

    cw, ch = car.size
    if p.fit_box is not None:
        fx0, fy0, fx1, fy1 = p.fit_box
        fit = min(max(1, fx1 - fx0) / cw, max(1, fy1 - fy0) / ch)
    else:
        fit = min(FRAME_MAX_WIDTH * p.width / cw, FRAME_MAX_HEIGHT * p.height / ch)
    scale = fit * max(0.05, p.scale)
    nw, nh = max(1, round(cw * scale)), max(1, round(ch * scale))
    car = car.resize((nw, nh), Image.Resampling.LANCZOS).convert("RGBA")

    if p.fit_box is not None:
        x = round((fx0 + fx1 - nw) / 2 + p.offset_x * p.width)
        y = round(fy1 - nh + p.offset_y * p.height)
    else:
        x = round((p.width - nw) / 2 + p.offset_x * p.width)
        y = round(FRAME_BOTTOM * p.height - nh + p.offset_y * p.height)
    if p.scale <= 1.0 and p.offset_y == 0:
        y = min(y, p.height - nh)  # never cut the wheels off at default settings
        y = max(y, 0)

    canvas = Image.new("RGBA", (p.width, p.height), (0, 0, 0, 0))
    _paste_clipped(canvas, car, x, y)
    return canvas


def build_preview_from_screenshot(
    image: Image.Image, api_key: Optional[str] = None, params: Optional[PreviewParams] = None, **kw
) -> Tuple[Image.Image, CarAnalysis]:
    analysis = analyse_screenshot(image, api_key=api_key, **kw)
    return compose_preview(image, analysis, params), analysis


# ---------------------------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------------------------

def find_wheel_contacts(mask: np.ndarray, hint=None) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """
    Returns the ground-contact points of the left-most and right-most wheel ((x, y), (x, y)).
    From the mask's bottom profile: the lowest pixel in the left and the right part of the car.
    `hint` (AI contact points) narrows the search to a window around each wheel.
    """
    bb = _bbox(mask)
    if bb is None:
        return None
    x0, y0, x1, y1 = bb
    w = x1 - x0
    if w < 20:
        return None
    m = mask[y0:y1, x0:x1]
    has = m.any(axis=0)
    rows = np.arange(m.shape[0])[:, None]
    bottom = np.where(m, rows, -1).max(axis=0).astype(np.float32)  # lowest pixel per column
    bottom[~has] = -1

    def lowest(lo: int, hi: int):
        lo, hi = max(0, lo), min(w, hi)
        if hi - lo < 2:
            return None
        seg = bottom[lo:hi]
        if (seg < 0).all():
            return None
        ymax = seg.max()
        # centre of the flat bit at the bottom of the tyre (within 1.5 px of the lowest point)
        xs = np.where(seg >= ymax - 1.5)[0]
        return float(x0 + lo + np.median(xs)), float(y0 + ymax)

    if hint is not None:
        (hxl, _), (hxr, _) = hint
        win = max(6, int(0.06 * w))
        left = lowest(int(hxl - x0) - win, int(hxl - x0) + win)
        right = lowest(int(hxr - x0) - win, int(hxr - x0) + win)
        if left and right and right[0] - left[0] > 0.25 * w:
            return left, right

    left = lowest(0, int(0.42 * w))
    right = lowest(int(0.58 * w), w)
    if not left or not right:
        return None
    return left, right


def find_wheels_hough(rgb: np.ndarray, mask: np.ndarray, return_circles: bool = False):
    """
    Finds the two wheels of a side-on car as circles and returns their ground-contact points
    ((x, y) left, (x, y) right) = bottom of each tyre circle, or None.
    """
    bb = _bbox(mask)
    if bb is None:
        return None
    x0, y0, x1, y1 = bb
    bw, bh = x1 - x0, y1 - y0
    if bw < 60 or bh < 20:
        return None
    s = 800.0 / bw
    crop = rgb[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (800, max(8, round(bh * s))), interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask[y0:y1, x0:x1].astype(np.uint8), (gray.shape[1], gray.shape[0]),
                   interpolation=cv2.INTER_NEAREST)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.5)
    gh = gray.shape[0]
    rmin, rmax = 30, min(170, gh // 2 + 10)
    if rmax <= rmin:
        return None
    circles = None
    for method, p1, p2 in ((getattr(cv2, "HOUGH_GRADIENT_ALT", None), 250, 0.75), (cv2.HOUGH_GRADIENT, 120, 28)):
        if method is None:
            continue
        try:
            c = cv2.HoughCircles(gray, method, dp=1.5 if method == cv2.HOUGH_GRADIENT else 1.0, minDist=150,
                                 param1=p1, param2=p2, minRadius=rmin, maxRadius=rmax)
        except cv2.error:
            c = None
        if c is not None and len(c[0]) >= 2:
            circles = c[0]
            break
    if circles is None:
        return None

    cands = []
    yy, xx = np.mgrid[0:gh, 0:800]
    for cx, cy, r in circles:
        if cy < 0.3 * gh:  # wheels sit in the lower part of the car
            continue
        disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= (0.85 * r) ** 2
        if disk.sum() == 0 or m[disk].mean() < 0.8:  # must be (mostly) car, not background
            continue
        cands.append((float(cx), float(cy), float(r)))
    best = None
    for i in range(len(cands)):
        for j in range(len(cands)):
            a, b = cands[i], cands[j]
            if b[0] <= a[0]:
                continue
            dx = b[0] - a[0]
            ratio = max(a[2], b[2]) / min(a[2], b[2])
            dy = abs((b[1] + b[2]) - (a[1] + a[2]))
            if dx < 0.4 * 800 or ratio > 1.45 or dy > 0.25 * dx:
                continue
            score = dx - 3 * dy - 80 * (ratio - 1)
            if best is None or score > best[0]:
                best = (score, a, b)
    if best is None:
        return None
    _, a, b = best
    to_src = lambda cx, cy, r: (x0 + cx / s, y0 + (cy + r) / s)
    contacts = (to_src(*a), to_src(*b))
    if return_circles:
        circles = [(x0 + c[0] / s, y0 + c[1] / s, c[2] / s) for c in (a, b)]
        return contacts, circles
    return contacts


def _recut_with_ground(src: Image.Image, w_rgb: np.ndarray, k: float, hard: np.ndarray, contacts, wheels,
                       fallback: np.ndarray) -> np.ndarray:
    """Second GrabCut pass: road below the contact line = background, tyres + upper body = car."""
    wh, ww = hard.shape
    (xl, yl), (xr, yr) = [(x * k, y * k) for x, y in contacts]
    slope = (yr - yl) / max(1e-6, xr - xl)
    ys, xs = np.mgrid[0:wh, 0:ww].astype(np.float32)
    ground = yl + (xs - xl) * slope
    seed = np.full((wh, ww), cv2.GC_BGD, np.uint8)
    near = cv2.dilate(hard.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    seed[near] = cv2.GC_PR_BGD
    seed[hard] = cv2.GC_PR_FGD
    bb = _bbox(hard)
    top_band = ys < bb[1] + 0.45 * (bb[3] - bb[1])
    seed[hard & top_band & (cv2.erode(hard.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)] = cv2.GC_FGD
    for cx, cy, r in wheels:
        cx, cy, r = cx * k, cy * k, r * k
        seed[(xs - cx) ** 2 + (ys - cy) ** 2 <= (0.9 * r) ** 2] = cv2.GC_FGD
    seed[(ys > ground + 2) & near] = cv2.GC_BGD
    m = _clean_mask(_grabcut(w_rgb, seed), bb)
    if m.sum() < 0.6 * hard.sum():
        return fallback
    W, H = src.size
    soft = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    return _guided_alpha(np.asarray(src), soft, radius=max(2, round(2 / max(k, 1e-6))))


def _cut_below_ground(alpha: np.ndarray, contacts) -> np.ndarray:
    """Removes whatever the cut-out caught below the road line through both tyre contact points (shadow)."""
    (xl, yl), (xr, yr) = contacts
    h, w = alpha.shape
    slope = (yr - yl) / max(1e-6, xr - xl)
    bb = _bbox(alpha > 0.5)
    tol = 0.01 * (bb[3] - bb[1]) if bb else 2
    xs = np.arange(w, dtype=np.float32)
    ground = yl + (xs - xl) * slope + tol                      # (w,)
    ys = np.arange(h, dtype=np.float32)[:, None]
    fade = np.clip(1.0 - (ys - ground[None, :]), 0, 1)        # 1 px soft edge
    out = alpha * fade
    if out.sum() < 0.5 * alpha.sum():  # something went wrong - keep the original
        return alpha
    return out.astype(np.float32)


def _ai_contacts(geometry: dict, W: int, H: int):
    pts = []
    for key in ("front_wheel_contact", "rear_wheel_contact"):
        v = geometry.get(key)
        if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(t, (int, float)) for t in v):
            pts.append((v[1] / 1000.0 * W, v[0] / 1000.0 * H))  # Gemini uses [y, x] in 0..1000
    if len(pts) != 2:
        return None
    pts.sort()
    if pts[1][0] - pts[0][0] < 0.05 * W:
        return None  # same wheel / front view - not usable for levelling
    return pts[0], pts[1]


def _bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _paste_clipped(canvas: Image.Image, img: Image.Image, x: int, y: int) -> None:
    cx0, cy0 = max(0, x), max(0, y)
    cx1, cy1 = min(canvas.width, x + img.width), min(canvas.height, y + img.height)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    part = img.crop((cx0 - x, cy0 - y, cx1 - x, cy1 - y))
    canvas.alpha_composite(part, dest=(cx0, cy0))


# ---------------------------------------------------------------------------------------------
# Matting
# ---------------------------------------------------------------------------------------------

def _build_seed(shape, ai_box, ai_prob, rembg_alpha) -> np.ndarray:
    """GrabCut trimap from whatever hints we have."""
    h, w = shape
    GC_BGD, GC_FGD, GC_PR_BGD, GC_PR_FGD = cv2.GC_BGD, cv2.GC_FGD, cv2.GC_PR_BGD, cv2.GC_PR_FGD
    seed = np.full((h, w), GC_BGD, np.uint8)

    prob = None
    if ai_prob is not None:
        prob = ai_prob.astype(np.float32)
    if rembg_alpha is not None:
        r = rembg_alpha.astype(np.float32)
        if prob is None:
            prob = r
        else:
            # rembg has crisp edges but may grab other objects; AI knows which object is the car
            near = cv2.dilate((prob > 0.5).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            prob = np.where(near, np.maximum(r, prob * 0.6), 0)

    if prob is None and ai_box is not None:
        x0, y0, x1, y1 = ai_box
        seed[:] = GC_BGD
        seed[max(0, y0):y1, max(0, x0):x1] = GC_PR_FGD
        return seed

    if prob is None:
        # no hints at all: car assumed to be in the middle of the frame
        mx, my = int(0.06 * w), int(0.10 * h)
        seed[my:h - my, mx:w - mx] = GC_PR_FGD
        return seed

    fg = (prob > 0.5).astype(np.uint8)
    if ai_box is not None:
        x0, y0, x1, y1 = ai_box
        box_m = np.zeros_like(fg)
        box_m[max(0, y0):y1, max(0, x0):x1] = 1
        box_m = cv2.dilate(box_m, np.ones((9, 9), np.uint8))
        fg &= box_m
    k = max(3, int(0.008 * max(h, w)) | 1)
    sure_fg = cv2.erode(fg, np.ones((k, k), np.uint8), iterations=2)
    maybe = cv2.dilate(fg, np.ones((k, k), np.uint8), iterations=3)
    seed[maybe > 0] = GC_PR_BGD
    seed[fg > 0] = GC_PR_FGD
    seed[sure_fg > 0] = GC_FGD
    return seed


def _grabcut(rgb: np.ndarray, seed: np.ndarray, iters: int = 5) -> np.ndarray:
    mask = seed.copy()
    if not (np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).any() and np.isin(mask, (cv2.GC_BGD, cv2.GC_PR_BGD)).any()):
        return np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    try:
        cv2.grabCut(bgr, mask, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.isin(seed, (cv2.GC_FGD, cv2.GC_PR_FGD))
    return np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))


def _clean_mask(mask: np.ndarray, box=None) -> np.ndarray:
    """Keeps the car (largest blob + big pieces near it), fills pin-holes, drops specks."""
    m = mask.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    biggest = 1 + int(np.argmax(areas))
    bx, by, bw, bh = stats[biggest, :4]
    keep = np.zeros(n, bool)
    keep[biggest] = True
    for i in range(1, n):
        if i == biggest or stats[i, cv2.CC_STAT_AREA] < 0.02 * areas.max():
            continue
        x, y, w, h = stats[i, :4]
        # separate parts (wing, mirror) overlapping the main body's extent
        if x < bx + bw * 1.1 and x + w > bx - bw * 0.1 and y < by + bh * 1.2 and y + h > by - bh * 0.3:
            keep[i] = True
    out = keep[labels].astype(np.uint8)
    # fill tiny holes (JPEG noise / specular highlights), keep real gaps (wing vs body)
    inv = 1 - out
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv, 4)
    limit = 0.0015 * out.sum()
    for i in range(1, n2):
        x, y, w, h, area = st2[i]
        touches = x == 0 or y == 0 or x + w >= out.shape[1] or y + h >= out.shape[0]
        if not touches and area < limit:
            out[lab2 == i] = 1
    return out.astype(bool)


def _guided_alpha(rgb: np.ndarray, soft: np.ndarray, radius: int = 4, eps: float = 1e-3) -> np.ndarray:
    """Guided filter (He et al.) on the grey image: alpha edges follow the real car outline."""
    I = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    p = soft.astype(np.float32)
    r = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.boxFilter(I, -1, r)
    mean_p = cv2.boxFilter(p, -1, r)
    cov_Ip = cv2.boxFilter(I * p, -1, r) - mean_I * mean_p
    var_I = cv2.boxFilter(I * I, -1, r) - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    q = cv2.boxFilter(a, -1, r) * I + cv2.boxFilter(b, -1, r)
    q = np.clip(q, 0, 1)
    # only allow the filter to act near the boundary
    band = cv2.dilate((soft > 0.5).astype(np.uint8), np.ones((2 * radius + 3,) * 2, np.uint8)) - \
        cv2.erode((soft > 0.5).astype(np.uint8), np.ones((2 * radius + 3,) * 2, np.uint8))
    out = np.where(band > 0, q, (soft > 0.5).astype(np.float32))
    # sharpen the transition a little so the edge isn't mushy
    return np.clip((out - 0.5) * 1.6 + 0.5, 0, 1).astype(np.float32)


def config_get(key: str, default=None):
    try:
        from src.core.config import config
        return config.get(key, default)
    except Exception:
        return default


def drop_box_edge_leftovers(matte: np.ndarray, box) -> np.ndarray:
    """
    Removes separate pieces the AI forgot to green that run into the user's box edge (a cut-off pillar, a strip
    of wall). Only whole pieces that are NOT the car itself (the biggest piece) are removed - nothing that is
    joined to the car is re-decided, so dark parts like a roof against a dark garage can't be cut away.
    (Replaces the old GrabCut "box leak repair", which removed the Mini's roof.)
    """
    x0, y0, x1, y1 = [int(v) for v in box]
    H, W = matte.shape
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return matte
    sub = matte[y0:y1, x0:x1]
    hard = (sub > 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(hard, 8)
    if n <= 2:
        return matte
    car_id = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    b = 3
    edge_ids = np.unique(np.concatenate([lab[:b].ravel(), lab[-b:].ravel(), lab[:, :b].ravel(), lab[:, -b:].ravel()]))
    drop_ids = [i for i in edge_ids if i not in (0, car_id)]
    if not drop_ids:
        return matte
    drop = np.isin(lab, drop_ids)
    drop |= (cv2.dilate(drop.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (sub <= 0.5)  # their soft edges
    out = matte.copy()
    out[y0:y1, x0:x1] = np.where(drop, 0.0, sub)
    return out


def fill_enclosed_gaps(alpha: np.ndarray) -> np.ndarray:
    """
    Makes every hole that is completely surrounded by the car opaque (windows, gaps between rim spokes, the
    space inside a roll cage). Gaps open to the outside - e.g. under the car between the wheels - stay clear.
    """
    hard = (alpha > 0.5).astype(np.uint8)
    holes = 1 - hard
    n, lab, st, _ = cv2.connectedComponentsWithStats(holes, 4)
    if n <= 2:
        return alpha
    h, w = hard.shape
    fill = np.zeros_like(hard)
    for i in range(1, n):
        x, y, bw, bh, _ = st[i]
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h:
            continue  # touches the crop border = the outside background
        fill[lab == i] = 1
    if not fill.any():
        return alpha
    fill = cv2.dilate(fill, np.ones((7, 7), np.uint8))  # covers the hole's soft rim too
    return np.maximum(alpha, fill.astype(np.float32))


def _clean_matte(mask: np.ndarray) -> np.ndarray:
    """Like _clean_mask but gentle: keeps 1-2 px thin parts (antennae, cage bars) and doesn't fill holes."""
    m = mask.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return mask.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    biggest = 1 + int(np.argmax(areas))
    bx, by, bw, bh = stats[biggest, :4]
    keep = np.zeros(n, bool)
    keep[biggest] = True
    for i in range(1, n):
        if i == biggest or stats[i, cv2.CC_STAT_AREA] < 0.002 * areas.max():
            continue
        x, y, w, h = stats[i, :4]
        if x < bx + bw and x + w > bx and y < by + bh and y + h > by:  # inside the car's extent
            keep[i] = True
    return keep[labels]


def _decontaminate(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Replaces edge colours (which still contain track / sky) with the nearby solid car colour."""
    solid = (alpha > 0.95).astype(np.float32)
    if solid.sum() < 10:
        return rgb
    sigma = 3.0
    num = cv2.GaussianBlur(rgb * solid[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(solid, (0, 0), sigma)[..., None]
    fg = np.where(den > 1e-3, num / np.maximum(den, 1e-3), rgb)
    edge = ((alpha > 0.01) & (alpha <= 0.95))[..., None]
    return np.where(edge, fg, rgb)


def _rembg_matte(img: Image.Image) -> Optional[np.ndarray]:
    """Optional: `pip install rembg` gives a crisper local matte. Silently skipped when not installed."""
    try:
        from rembg import remove  # type: ignore
    except Exception:
        return None
    try:
        out = remove(img.convert("RGB"), only_mask=True)
        return np.asarray(out.convert("L")).astype(np.float32) / 255.0
    except Exception as e:
        print(f"[preview_builder] rembg failed: {e}")
        return None


# ---------------------------------------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------------------------------------

SEGMENT_PROMPT = (
    "This is a screenshot from the racing game Automobilista 2. Segment the single main race car "
    "(the largest, most in-focus car). Include the whole car body, wings, mirrors, antennae, wheels and tyres. "
    "Exclude the ground, the car's shadow on the ground, other cars, people, HUD and text overlays. "
    'Output a JSON list with one entry containing the 2D bounding box in "box_2d", '
    'the segmentation mask in key "mask", and the text label in the key "label".'
)

GEOMETRY_PROMPT = (
    "This is a screenshot from the racing game Automobilista 2 showing a race car. Look at the single main car "
    "and answer with ONLY a JSON object with these keys:\n"
    '  "box_2d": [ymin, xmin, ymax, xmax] of the whole car, normalised 0-1000,\n'
    '  "view": one of "side", "three_quarter", "front", "rear", "top",\n'
    '  "facing": which way the NOSE of the car points in the image: "left", "right", "toward" (camera) or "away",\n'
    '  "front_wheel_contact": [y, x] (0-1000) of the point where the front tyre touches the ground,\n'
    '  "rear_wheel_contact": [y, x] (0-1000) of the point where the rear tyre touches the ground '
    "(use the tyres on the side nearest the camera; null if not visible),\n"
    '  "camera_roll_degrees": how much the camera is tilted, positive = horizon slopes down to the right, '
    "0 if level,\n"
    '  "closed_cockpit": true if the car has a roof and side windows (saloon, hatchback, GT, prototype with '
    "a canopy), false for open-wheelers, roadsters and open cars with only a roll cage.\n"
    "Be precise with the tyre contact points: they are the lowest points of the two visible tyres."
)


def gemini_locate_car(img: Image.Image, api_key: str, models: Optional[List[str]] = None):
    """
    Returns (box_xyxy in img px, probability map (H, W) 0..1 or None, geometry dict).
    Raises when every model fails.
    """
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    W, H = img.size
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=92)
    part = types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")

    models = list(models or DEFAULT_VISION_MODELS)
    errors: List[str] = []

    def ask(prompt: str, json_mode: bool) -> str:
        for model in models:
            for thinking_off in (True, False):
                try:
                    kwargs = {"temperature": 0.2}
                    if json_mode:
                        kwargs["response_mime_type"] = "application/json"
                    if thinking_off:
                        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                    resp = client.models.generate_content(
                        model=model, contents=[part, prompt], config=types.GenerateContentConfig(**kwargs)
                    )
                    costs.doing("screenshot: find the car")
                    costs.content(model, resp)
                    text = getattr(resp, "text", None) or ""
                    if text.strip():
                        return text
                    errors.append(f"{model}: empty answer")
                    break
                except Exception as e:
                    msg = str(e)
                    if "API_KEY" in msg or "PERMISSION_DENIED" in msg:
                        raise RuntimeError(f"Gemini rejected the API key: {msg[:160]}") from e
                    errors.append(f"{model}: {msg[:120]}")
                    if "NOT_FOUND" in msg or "404" in msg:
                        break
        raise RuntimeError("; ".join(errors[-3:]) or "no answer")

    geometry = {}
    try:
        geometry = parse_json_answer(ask(GEOMETRY_PROMPT, json_mode=True)) or {}
        if isinstance(geometry, list):
            geometry = geometry[0] if geometry else {}
    except Exception as e:
        errors.append(f"geometry: {e}")

    # (Gemini's segmentation-mask output came back as <seg_..> tokens, not a PNG, so it's no longer requested:
    #  the outline comes from the green-screen pass instead.)
    box = None
    prob = None
    if box is None:
        box = _box_from_2d(geometry.get("box_2d"), W, H)
    if box is None and prob is None:
        raise RuntimeError("; ".join(errors[-3:]) or "car not found")
    if box is not None:
        # car fully inside AI box + small margin; AI boxes are often a little tight
        x0, y0, x1, y1 = box
        mx, my = int(0.03 * (x1 - x0)) + 2, int(0.05 * (y1 - y0)) + 2
        box = (max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my))
    return box, prob, geometry


GREEN_SCREEN_PROMPT = (
    "Green-screen this screenshot so the race car can be cut out.\n"
    "Repaint EVERY pixel that is not part of the race car with flat, pure chroma-key green (#00FF00): the floor "
    "and its markings, walls, doors, pillars, ceiling, lights, windows of the building, sky, other objects, and "
    "the car's shadow and reflections on the ground. Fill all the way to all four edges and corners of the image, "
    "so the only thing that is not green is the car.\n"
    "Fully replace the background - do not just tint it, outline the car or add a green glow.\n"
    "The car keeps its exact position, size, angle and shape. Its windows and the interior seen through them, "
    "the wheels, rims and wings belong to the car."
)

# The green-screen is ONE request to the app's image model (`ai_model`, Nano Banana 2.1 by default; override with config
# `green_screen_model`). Never retried automatically - "↻ Redo AI cut-out" asks again.
# Thinking level for that request (config: green_screen_thinking - "HIGH", "MINIMAL", or "" for the API default).
# The API's default for the Flash image model is fast/minimal; chat tools let it think, which matters for
# "replace the whole background" - a spatial job. Thinking makes the one request slower, not a second request.
DEFAULT_GREEN_SCREEN_THINKING = "HIGH"
# A result is flagged (warning only) when too little of the background was actually greened:
MIN_GREEN_OUTSIDE_BOX = 0.60   # with a user box: share of the area outside the box that turned green
MIN_GREEN_FRAME = 0.45         # without a box: share of the whole frame that turned green ...
MIN_GREEN_BORDER = 0.70        # ... and of a strip along the image edges (the car rarely touches every edge)


def green_screen_prompt() -> str:
    """The prompt sent with the screenshot; override with config key `green_screen_prompt`."""
    custom = config_get("green_screen_prompt")
    return custom.strip() if isinstance(custom, str) and custom.strip() else GREEN_SCREEN_PROMPT


def _image_models(models: Optional[List[str]]) -> List[str]:
    if models:
        return list(models)
    from src.utils.constants import AVAILABLE_AI_MODELS, DEFAULT_AI_MODEL, FALLBACK_AI_MODEL
    preferred = config_get("ai_model", DEFAULT_AI_MODEL) or DEFAULT_AI_MODEL
    seen = set()
    return [m for m in [preferred] + list(AVAILABLE_AI_MODELS) + [FALLBACK_AI_MODEL]
            if not (m in seen or seen.add(m))]


def _green_screen_models(models: Optional[List[str]]) -> List[str]:
    """The model for the green-screen: config `green_screen_model`, else the app's image model (`ai_model`,
    Nano Banana 2.1 by default). Only the first entry is used - one request per cut-out."""
    if models:
        return list(models)
    chosen = config_get("green_screen_model")
    if isinstance(chosen, str) and chosen.strip():
        return [chosen.strip()]
    return _image_models(None)[:1]


def green_coverage(matte: np.ndarray, car_box=None) -> Tuple[float, bool, str]:
    """
    How much of the background did the model really green? Returns (coverage 0..1, good enough?, description).
    A half-done edit (glow round the car, tinted floor) keys to a matte where most of the garage is still "car".
    Only used to warn - the request is never repeated automatically.
    """
    bg = matte < 0.5
    H, W = bg.shape
    if car_box is not None:
        x0, y0, x1, y1 = [int(v) for v in car_box]
        px, py = int(0.02 * W), int(0.02 * H)
        outside = np.ones_like(bg)
        outside[max(0, y0 - py):min(H, y1 + py), max(0, x0 - px):min(W, x1 + px)] = False
        if outside.sum() > 0.05 * H * W:
            cov = float(bg[outside].mean())
            return cov, cov >= MIN_GREEN_OUTSIDE_BOX, f"{cov:.0%} green outside your box"
    frame = float(bg.mean())
    b, s = max(4, int(0.04 * min(H, W))), min(6, max(1, int(0.004 * min(H, W))))  # skip the last few px (alignment)
    border = float(np.concatenate([bg[s:b, :].ravel(), bg[H - b:H - s, :].ravel(),
                                   bg[:, s:b].ravel(), bg[:, W - b:W - s].ravel()]).mean())
    return frame, (frame >= MIN_GREEN_FRAME and border >= MIN_GREEN_BORDER), \
        f"{frame:.0%} of the frame green, {border:.0%} of the edges"


def _green_region(W: int, H: int, region, tight: bool):
    """Area sent to the image model: the car's box plus some context (more for an AI box than a user box)."""
    if region is None:
        return 0, 0, W, H
    x0, y0, x1, y1 = region
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    mx, my = (0.10, 0.15) if tight else (0.25, 0.35)
    x0, x1 = max(0, int(x0 - mx * bw)), min(W, int(x1 + mx * bw))
    y0, y1 = max(0, int(y0 - my * bh)), min(H, int(y1 + my * bh))
    if (x1 - x0) * (y1 - y0) > 0.8 * W * H:  # nearly everything anyway
        return 0, 0, W, H
    return x0, y0, x1, y1


def _response_parts(resp):
    """(thought texts, answer texts, {"thought": [image bytes], "final": [image bytes]}) of the first candidate.
    Gemini 3 image models can send draft images while thinking - only non-thought images are the answer."""
    thoughts, texts, images = [], [], {"thought": [], "final": []}
    for c in (getattr(resp, "candidates", None) or [])[:1]:
        for part in (getattr(getattr(c, "content", None), "parts", None) or []):
            is_thought = bool(getattr(part, "thought", False))
            t = getattr(part, "text", None)
            if isinstance(t, str) and t.strip():
                (thoughts if is_thought else texts).append(t.strip())
            inline = getattr(part, "inline_data", None)
            data = getattr(inline, "data", None) if inline is not None else None
            if isinstance(data, (bytes, bytearray)) and data:
                images["thought" if is_thought else "final"].append(bytes(data))
    return thoughts, texts, images


def gemini_green_screen_matte(src: Image.Image, api_key: str, models: Optional[List[str]] = None,
                              progress: ProgressFn = None, region=None, passes: Optional[int] = None,
                              tight: bool = False, car_box=None, max_tries: Optional[int] = None):
    """
    ONE request: the screenshot + the prompt go to the image model (Flash by default), sent the way a chat tool
    sends them - prompt then image, text+image answer allowed, thinking on (config green_screen_thinking), no
    forced output size or aspect ratio. Draft images made while thinking are logged, not used. The model
    repaints the background green; that is keyed against the original screenshot.
    The exact image sent and the exact image returned are saved to cache/preview_debug/runs/<time>/ with a log.
    Returns ((H, W) float32 matte at source resolution, short info string). Raises when no image came back.
    (`passes` / `max_tries` are ignored - kept so older callers still work.)
    """
    import time

    from google import genai
    from google.genai import types
    from src.core.ai_engine import AIEngine

    say = progress or (lambda _m: None)
    W, H = src.size
    rx0, ry0, rx1, ry1 = _green_region(W, H, region, tight)
    crop = src.convert("RGB").crop((rx0, ry0, rx1, ry1))
    cw, ch = crop.size
    send = crop.copy()
    if max(cw, ch) > 2048:
        send.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    send.save(buf, format="PNG")
    png = buf.getvalue()
    orig = np.asarray(crop)
    box_c = None
    if car_box is not None:
        bx0, by0, bx1, by1 = car_box
        box_c = (bx0 - rx0, by0 - ry0, bx1 - rx0, by1 - ry0)
    model = _green_screen_models(models)[0]
    prompt = green_screen_prompt()
    client = genai.Client(api_key=api_key)

    log = DebugRun()
    log.save_bytes("sent_to_gemini.png", png)   # byte-for-byte the image in the request
    log.line(f"screenshot {W}x{H}, sent {send.size[0]}x{send.size[1]} PNG, region {(rx0, ry0, rx1, ry1)}, "
             f"user box {car_box}")
    thinking = str(config_get("green_screen_thinking", DEFAULT_GREEN_SCREEN_THINKING) or "").strip().upper()
    contents = [prompt, types.Part.from_bytes(data=png, mime_type="image/png")]

    def make_config(with_thinking: bool):
        if with_thinking and thinking:
            try:
                return types.GenerateContentConfig(
                    response_modalities=["TEXT", "IMAGE"],
                    thinking_config=types.ThinkingConfig(thinking_level=thinking, include_thoughts=True))
            except Exception as e:  # older google-genai without thinking_level
                log.line(f"thinking level not supported by this google-genai version ({e!r}) - sent without")
        return types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"])

    log.line(f"model: {model} (one request); contents = [prompt, image]; response_modalities = TEXT+IMAGE; "
             f"thinking level = {thinking or 'model default'}; no image_config")
    log.line("prompt:\n" + prompt + "\n")

    say(f"Asking {model} to green-screen the background (10-40 s)...")
    t0 = time.time()
    try:
        try:
            resp = client.models.generate_content(model=model, contents=contents, config=make_config(True))
        except Exception as e:
            msg = str(e)
            if thinking and "INVALID_ARGUMENT" in msg and "think" in msg.lower():
                # the request was refused before any image was made: send it once more without the setting
                log.line(f"model refused the thinking setting ({msg[:200]}) - sending without it")
                resp = client.models.generate_content(model=model, contents=contents, config=make_config(False))
            else:
                raise
    except Exception as e:
        msg = str(e)
        log.line(f"ERROR after {time.time() - t0:.0f}s: {msg[:500]}")
        log.finish(None, None)
        if any(m in msg for m in AIEngine._FATAL_ERROR_MARKERS):
            raise RuntimeError(f"Gemini rejected the API key: {msg[:160]}") from e
        raise RuntimeError(f"{model}: {msg[:160]}") from e
    costs.doing("screenshot: cut out the car")
    costs.content(model, resp)
    thoughts, texts, images = _response_parts(resp)
    if thoughts:
        log.line("model's thinking:\n" + "\n".join(thoughts)[:6000] + "\n")
    if texts:
        log.line("model's text answer:\n" + "\n".join(texts)[:4000] + "\n")
    for i, data in enumerate(images["thought"]):  # draft images the model made while thinking
        log.save_bytes(f"thinking_draft_{i + 1}{_image_ext(data)}", data)
    raw_bytes = images["final"][-1] if images["final"] else None
    img = None
    if raw_bytes is not None:
        log.save_bytes("returned_by_gemini" + _image_ext(raw_bytes), raw_bytes)  # untouched, as received
        try:
            img = Image.open(io.BytesIO(raw_bytes))
            img.load()
        except Exception as e:
            log.line(f"could not decode the returned image: {e!r}")
            img = None
    if img is None:
        img, info = AIEngine._extract_image(resp)  # other SDK response shapes
    else:
        info = ""
    if img is None:
        finish = getattr((getattr(resp, "candidates", None) or [None])[0], "finish_reason", None)
        log.line(f"NO IMAGE after {time.time() - t0:.0f}s ({info or finish or 'empty response'})")
        log.finish(None, None)
        raise RuntimeError(f"{model}: {info or 'no image returned'}")
    log.line(f"got {img.size[0]}x{img.size[1]} in {time.time() - t0:.0f}s")

    # --- from here on it's local processing only (the AI image above is not modified) ---
    gen = np.asarray(img.convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS))
    gen = _align_to(orig, gen, key_green_matte(orig, gen))  # line up, then key pixel-for-pixel
    matte_c = key_green_matte(orig, gen)
    cov, good, desc = green_coverage(matte_c, box_c)
    log.save("aligned_to_screenshot.png", Image.fromarray(gen))
    log.save("matte.png", Image.fromarray((matte_c * 255).astype(np.uint8)))
    log.line(f"{desc} -> {'OK' if good else 'INCOMPLETE (the model did not replace the background)'}")
    log.finish(Image.fromarray(gen), Image.fromarray((matte_c * 255).astype(np.uint8)))

    matte = np.zeros((H, W), np.float32)
    matte[ry0:ry1, rx0:rx1] = matte_c
    info = f"{model}, {desc}"
    if not good:
        info += ", looked incomplete"
    return matte, info


def _image_ext(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".bin"


def _matte_score(orig: np.ndarray, gen: np.ndarray, matte: np.ndarray) -> float:
    """
    Lower = better. How much the AI changed the car itself (it should only have touched the background),
    plus penalties for implausible results (almost nothing / almost everything kept, car in many pieces).
    """
    car = matte > 0.5
    frac = car.mean()
    if frac < 0.02 or frac > 0.95:
        return 1e9
    inner = cv2.erode(car.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if inner.sum() < 100:
        return 1e9
    fidelity = float(np.abs(gen.astype(np.float32) - orig.astype(np.float32)).mean(axis=2)[inner].mean())
    n, _, st, _ = cv2.connectedComponentsWithStats(car.astype(np.uint8), 8)
    big = (st[1:, cv2.CC_STAT_AREA] > 0.01 * car.sum()).sum() if n > 1 else 0
    return fidelity + 4.0 * max(0, big - 1)


def _greenness(img: np.ndarray) -> np.ndarray:
    """0..1 how much a pixel is chroma green - also catches the darker / shaded greens image models paint
    on floors (e.g. 30,120,25), not only pure #00FF00."""
    mx = np.maximum(img[..., 0], img[..., 2])
    lead = np.clip((img[..., 1] - mx - 25.0) / 50.0, 0, 1)          # green clearly above red and blue
    ratio = np.clip((img[..., 1] / (mx + 1.0) - 1.4) / 0.6, 0, 1)   # and by a big factor
    return lead * ratio


def key_green_matte(orig: np.ndarray, gen: np.ndarray) -> np.ndarray:
    """
    Soft matte from the AI's green-screened copy, using the ORIGINAL screenshot as the car's colour:
        gen = alpha * original + (1 - alpha) * local_green   ->   solve for alpha per pixel.
    local_green = the green the model actually painted nearby (it is rarely pure #00FF00 - shaded floors come
    back like 40,164,16). This makes shaded greens fully transparent while half-covered edge pixels (thin
    bars, mirrors) keep their real coverage. Where the car's own colour is close to that green (a green flag),
    a pixel counts as car when the model left it unchanged.
    """
    g = gen.astype(np.float32)
    o = orig.astype(np.float32)
    mx = np.maximum(g[..., 0], g[..., 2])
    sure_bg = ((g[..., 1] - mx) > 80) & (g[..., 1] > 1.8 * mx + 10)
    if sure_bg.sum() < 50:
        return np.ones(g.shape[:2], np.float32)  # nothing was greened
    # local key colour (what green did the model paint around here?)
    sigma = max(8.0, 0.012 * max(g.shape[:2]))
    w = sure_bg.astype(np.float32)
    den = cv2.GaussianBlur(w, (0, 0), sigma)[..., None]
    num = cv2.GaussianBlur(g * w[..., None], (0, 0), sigma)
    global_key = np.median(g[sure_bg], axis=0)
    key = np.where(den > 1e-3, num / np.maximum(den, 1e-3), global_key)
    # project gen onto the line key -> original
    d = o - key
    dd = (d * d).sum(axis=2)
    proj = ((g - key) * d).sum(axis=2) / np.maximum(dd, 1.0)
    alpha = np.clip(proj, 0, 1)
    # model left the pixel as it was -> car (covers car colours close to the key, e.g. green decals)
    same = np.clip(1.0 - (np.abs(g - o).mean(axis=2) - 18.0) / 30.0, 0, 1)
    close = dd < 45.0 ** 2
    alpha = np.where(close, same, alpha)
    alpha = np.where(sure_bg & (same < 0.5), 0.0, alpha)
    return cv2.GaussianBlur(alpha, (0, 0), 0.6).astype(np.float32)


def _align_to(orig: np.ndarray, gen: np.ndarray, matte: np.ndarray) -> np.ndarray:
    """Image models can nudge/scale the picture slightly: register the AI image onto the screenshot (ECC)."""
    H, W = matte.shape
    k = min(1.0, 1024 / max(W, H))
    size = (max(8, round(W * k)), max(8, round(H * k)))
    a = cv2.resize(cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY), size).astype(np.float32) / 255
    b = cv2.resize(cv2.cvtColor(gen, cv2.COLOR_RGB2GRAY), size).astype(np.float32) / 255
    car = cv2.resize((matte > 0.5).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    car = cv2.erode(car, np.ones((5, 5), np.uint8))
    if car.sum() < 200:
        return gen
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        cc, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_AFFINE,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), car, 5)
    except cv2.error:
        return gen
    shift = np.hypot(warp[0, 2], warp[1, 2]) / k
    zoom = abs(np.linalg.det(warp[:, :2]) - 1)
    if cc < 0.6 or shift > 0.08 * max(W, H) or zoom > 0.1 or (shift < 0.5 and zoom < 0.002):
        return gen  # unreliable, or already aligned
    warp[:, 2] /= k
    # edges uncovered by the shift copy the nearest AI pixels (a constant green strip would cut the edge away)
    return cv2.warpAffine(gen, warp, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def _refine_matte(rgb: np.ndarray, soft: np.ndarray) -> np.ndarray:
    """Edge-aware clean-up of an already good matte (keeps thin parts like roll-cage bars)."""
    I = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    p = soft.astype(np.float32)
    r = (5, 5)
    mean_I = cv2.boxFilter(I, -1, r)
    mean_p = cv2.boxFilter(p, -1, r)
    a = (cv2.boxFilter(I * p, -1, r) - mean_I * mean_p) / (cv2.boxFilter(I * I, -1, r) - mean_I ** 2 + 1e-3)
    b = mean_p - a * mean_I
    q = np.clip(cv2.boxFilter(a, -1, r) * I + cv2.boxFilter(b, -1, r), 0, 1)
    edge = (p > 0.02) & (p < 0.98)
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out = np.where(edge, 0.5 * q + 0.5 * p, p)
    return np.clip((out - 0.5) * 1.4 + 0.5, 0, 1).astype(np.float32)


DEBUG_KEEP_RUNS = 15   # cache/preview_debug/runs/ keeps the newest N AI cut-out requests


def _debug_dir():
    from pathlib import Path
    return Path(__file__).resolve().parents[2] / "cache" / "preview_debug"


def _debug_save(name: str, img: Image.Image) -> None:
    """Saves a debug image in cache/preview_debug/ (failures are printed, never raised)."""
    try:
        d = _debug_dir()
        d.mkdir(parents=True, exist_ok=True)
        img.save(d / name)
    except Exception as e:
        print(f"[preview_debug] could not save {name}: {e!r}")


def _debug_text(name: str, text: str) -> None:
    try:
        d = _debug_dir()
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(text[:200000], encoding="utf-8")
    except Exception as e:
        print(f"[preview_debug] could not write {name}: {e!r}")


class DebugRun:
    """
    One folder per AI cut-out: cache/preview_debug/runs/<date-time>/ with sent_to_gemini.png (the exact bytes
    in the request), returned_by_gemini.* (the exact bytes Gemini sent back, saved before any processing),
    aligned_to_screenshot.png + matte.png (local processing), and log.txt (model, prompt, request settings,
    the model's text answer, timing, errors, how much was greened). log.txt is written
    line by line, so it is there even when a request fails or the app crashes mid-way.
    The chosen result is also copied to cache/preview_debug/green_screen.png / green_screen_matte.png and
    latest_run.txt names the newest folder. Older runs beyond DEBUG_KEEP_RUNS are deleted.
    """

    def __init__(self, title: str = "AI green-screen run"):
        import shutil
        import time
        self.dir = None
        try:
            base = _debug_dir()
            runs = base / "runs"
            runs.mkdir(parents=True, exist_ok=True)
            old = sorted(p for p in runs.iterdir() if p.is_dir())
            for p in old[:max(0, len(old) - (DEBUG_KEEP_RUNS - 1))]:
                shutil.rmtree(p, ignore_errors=True)
            # files from the old naming scheme / the previous run would look current - remove them
            for p in list(base.glob("green_screen*.png")) + list(base.glob("green_screen_scores.txt")):
                try:
                    p.unlink()
                except OSError:
                    pass
            stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
            d, n = runs / stamp, 1
            while d.exists():
                n += 1
                d = runs / f"{stamp}_{n}"
            d.mkdir(parents=True)
            self.dir = d
            (base / "latest_run.txt").write_text(str(d) + "\n", encoding="utf-8")
            self.line(f"{title} {time.strftime('%Y-%m-%d %H:%M:%S')}")
        except Exception as e:
            print(f"[preview_debug] could not create the debug folder: {e!r}")

    def line(self, text: str) -> None:
        print(f"[preview_debug] {text.splitlines()[0] if text else ''}")
        if self.dir is None:
            return
        try:
            with open(self.dir / "log.txt", "a", encoding="utf-8") as f:
                f.write(text + "\n")
        except Exception as e:
            print(f"[preview_debug] could not write log.txt: {e!r}")

    def save(self, name: str, img: Image.Image, **kwargs) -> None:
        if self.dir is None:
            return
        try:
            if name.lower().endswith((".jpg", ".jpeg")) and img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            img.save(self.dir / name, **kwargs)
        except Exception as e:
            self.line(f"could not save {name}: {e!r}")

    def save_bytes(self, name: str, data: bytes) -> None:
        """Writes bytes exactly as they are (the image sent / the image Gemini returned)."""
        if self.dir is None:
            return
        try:
            (self.dir / name).write_bytes(data)
        except Exception as e:
            self.line(f"could not save {name}: {e!r}")

    def finish(self, gen: Optional[Image.Image], matte: Optional[Image.Image]) -> None:
        """Copies the chosen result to the top-level green_screen.png / green_screen_matte.png."""
        if gen is not None:
            _debug_save("green_screen.png", gen)
        if matte is not None:
            _debug_save("green_screen_matte.png", matte)


def parse_json_answer(text: str):
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        # first {...} or [...] block
        m = re.search(r"(\[.*\]|\{.*\})", t, re.S)
        if not m:
            raise
        return json.loads(m.group(1))


def _box_from_2d(b, W, H):
    if not (isinstance(b, (list, tuple)) and len(b) == 4):
        return None
    try:
        y0, x0, y1, x1 = [float(v) for v in b]
    except (TypeError, ValueError):
        return None
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    bx = (int(x0 / 1000 * W), int(y0 / 1000 * H), int(math.ceil(x1 / 1000 * W)), int(math.ceil(y1 / 1000 * H)))
    if bx[2] - bx[0] < 4 or bx[3] - bx[1] < 4:
        return None
    return bx


def decode_gemini_mask(mask_str, box, size) -> Optional[np.ndarray]:
    """Gemini returns a PNG probability map for the box region as a data URI."""
    if not isinstance(mask_str, str) or not mask_str:
        return None
    data = mask_str.split(",", 1)[1] if mask_str.startswith("data:") else mask_str
    try:
        m = Image.open(io.BytesIO(base64.b64decode(data))).convert("L")
    except Exception:
        return None
    W, H = size
    x0, y0, x1, y1 = box
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    m = m.resize((bw, bh), Image.Resampling.BILINEAR)
    full = np.zeros((H, W), np.float32)
    full[y0:y0 + bh, x0:x0 + bw] = (np.asarray(m).astype(np.float32) / 255.0)[: H - y0, : W - x0]
    return full if full.max() > 0.5 else None


def with_params(p: PreviewParams, **changes) -> PreviewParams:
    return replace(p, **changes)


# ---------------------------------------------------------------------------------------------
# Re-render like a reference preview (Nano Banana 3)
# ---------------------------------------------------------------------------------------------
# A screenshot is only as good as its camera angle. Here the image model gets a reference preview of the same car
# (e.g. a 3D-rendered one from a skin pack) as a POSE GUIDE, the screenshot of the new livery and the livery's flat
# texture sheet, and draws the new livery in the reference's pose on a transparent background. The result is then
# placed into the reference's own car box (PreviewParams.fit_box), so every preview of that car lines up.
# The guide is sent grey and slightly blurred so the reference's own livery doesn't leak into the result.

RESTAGE_ASPECT = "21:9"          # closest Gemini ratio to the 8:3 preview; the guide is padded to it
RESTAGE_SEND_LONG_SIDE = 2048    # screenshot / sheet are scaled down to this before sending
REFERENCE_MIN_TRANSPARENT = 0.15  # a reference needs this much transparent background to give a car box

RESTAGE_PROMPT = (
    "Make the in-game menu preview picture for a car livery in the racing game Automobilista 2.\n\n"
    "POSE GUIDE (first image): a grey picture of this same car model, taken from the preview pictures of this car. "
    "It shows ONLY the camera: viewing angle, camera height, perspective, which way the car faces, how big the car is "
    "in the frame and where it sits. Its markings are not the livery - ignore them completely.\n"
    "SCREENSHOT (second image): the real car with the livery to show, captured in the game.\n"
    "LIVERY SHEET (third image, when given): the flat texture sheet the livery is painted from. Use it only to see "
    "the paint on parts of the car the screenshot does not show.\n\n"
    "Draw the car from the screenshot, with its livery, exactly in the pose of the pose guide: same camera angle, "
    "height and perspective, facing the same way, same size and position in the frame.\n"
    "The livery must stay exactly as it is: same colours, same sponsor logos, same text and numbers, same fonts, "
    "same positions and sizes on the bodywork. Do not redraw, restyle, simplify, translate, swap, add or remove any "
    "logo or lettering. Where a part is visible in neither the screenshot nor the livery sheet, keep it plain in "
    "the surrounding colour instead of inventing a design.\n"
    "Keep the car model exactly as in the screenshot: body shape, wheels, rims, tyres, wings, mirrors, roll hoop. "
    "Clean, even studio lighting like the pose guide, no motion blur, no lens flare.\n"
    "Background: fully transparent. No floor, no shadow, no ground reflection, no text, no border - only the car."
)


def restage_prompt() -> str:
    """The re-render prompt; override with config key `restage_prompt`."""
    custom = config_get("restage_prompt")
    return custom.strip() if isinstance(custom, str) and custom.strip() else RESTAGE_PROMPT


def load_reference(path) -> Image.Image:
    """A reference preview (PNG / DDS / ...) as RGBA at the preview size (centre-cropped, never stretched)."""
    from src.core.image_io import load_any_image
    from src.core.image_processor import ImageProcessor
    return ImageProcessor.generate_preview_thumbnail(load_any_image(path).convert("RGBA"))


def reference_box(reference: Image.Image) -> Optional[Tuple[int, int, int, int]]:
    """The car's box in a reference preview (canvas px, x1/y1 exclusive), or None when the reference has no
    transparent background to tell the car from (then it can't be used for framing)."""
    ref = reference.convert("RGBA")
    if ref.size != (PREVIEW_WIDTH, PREVIEW_HEIGHT):
        from src.core.image_processor import ImageProcessor
        ref = ImageProcessor.generate_preview_thumbnail(ref)
    a = np.asarray(ref)[:, :, 3]
    if (a < 16).mean() < REFERENCE_MIN_TRANSPARENT:
        return None
    return _bbox(a > 8)


def pose_guide(reference: Image.Image) -> Image.Image:
    """The reference as a grey, slightly blurred 'clay' picture padded to RESTAGE_ASPECT: keeps the car's shape
    and shading (the pose) but not its colours, logos or numbers."""
    from PIL import ImageFilter
    ref = reference.convert("RGBA")
    if ref.size != (PREVIEW_WIDTH, PREVIEW_HEIGHT):
        from src.core.image_processor import ImageProcessor
        ref = ImageProcessor.generate_preview_thumbnail(ref)
    # Heavily blurred brightness, squeezed into a narrow mid-grey range, on a crisp outline: the 3D form and
    # the wheels' shading stay, the reference's checkers, logos and numbers wash out (they leaked into redraws).
    k = ref.width / 2048
    lum = np.asarray(ref.convert("L").filter(ImageFilter.GaussianBlur(9 * k))).astype(np.float32)
    grey = Image.fromarray(np.clip(118 + 0.30 * (lum - 128), 0, 255).astype(np.uint8), "L")
    W = ref.width
    H = round(W * 9 / 21)
    canvas = Image.new("RGB", (W, H), (232, 232, 232))
    clay = Image.merge("RGB", (grey, grey, grey))
    canvas.paste(clay, (0, (H - ref.height) // 2), ref.getchannel("A"))
    return canvas


def _send_size(img: Image.Image) -> Image.Image:
    out = img.copy()
    if max(out.size) > RESTAGE_SEND_LONG_SIDE:
        out.thumbnail((RESTAGE_SEND_LONG_SIDE, RESTAGE_SEND_LONG_SIDE), Image.Resampling.LANCZOS)
    return out


def alpha_from_plain_background(rgb: np.ndarray) -> np.ndarray:
    """Matte for a car drawn on a flat background (when the model ignored 'transparent'): the colour along the
    image border is the key, and only key-coloured areas connected to the border become transparent, so car parts
    that happen to share the background colour stay."""
    H, W = rgb.shape[:2]
    b = max(2, int(0.01 * min(H, W)))
    border = np.concatenate([rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3),
                             rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)]).astype(np.float32)
    key = np.median(border, axis=0)
    dist = np.sqrt(((rgb.astype(np.float32) - key) ** 2).sum(axis=2))
    low = (dist < 40).astype(np.uint8)
    n, labels = cv2.connectedComponents(low, connectivity=4)
    edge_labels = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))) - {0}
    bg = np.isin(labels, list(edge_labels)) & (low > 0)
    bg = cv2.dilate(bg.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    alpha = np.ones((H, W), np.float32)
    alpha[bg] = np.clip((dist[bg] - 14.0) / 26.0, 0, 1)
    return alpha


def _keep_car_pieces(alpha: np.ndarray) -> np.ndarray:
    """Drops specks the model left around the car (keeps pieces at least 2 % of the biggest one)."""
    solid = (alpha > 0.5).astype(np.uint8)
    n, labels, st, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if n <= 2:
        return alpha
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(n, bool)
    keep[1:] = areas >= 0.02 * areas.max()
    near = cv2.dilate(keep[labels].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # soft edges of kept pieces
    return np.where(near, alpha, 0.0).astype(np.float32)


def restage_like_reference(screenshot: Image.Image, reference: Image.Image, api_key: str,
                           livery_sheet: Optional[Image.Image] = None, model: Optional[str] = None,
                           progress: ProgressFn = None) -> Tuple[Image.Image, str]:
    """
    ONE image request (Nano Banana 3 by default - config `restage_model`, else the app's `ai_model`): pose guide
    made from `reference` + screenshot (+ livery sheet) -> the car in the reference's pose with a transparent
    background. Returns (RGBA image of the car, cropped to it, info). Sent / returned images and the prompt are
    saved to cache/preview_debug/runs/<time>/.
    """
    import time

    from src.core.ai_engine import AIEngine

    say = progress or (lambda _m: None)
    chosen = config_get("restage_model") or config_get("ai_model") or None
    model = model or (chosen.strip() if isinstance(chosen, str) and chosen.strip() else None)
    guide = pose_guide(reference)
    shot = _send_size(screenshot.convert("RGB"))
    prompt = restage_prompt()
    contents: list = [prompt, "POSE GUIDE:", guide, "SCREENSHOT:", shot]
    sheet = None
    if livery_sheet is not None:
        sheet = _send_size(livery_sheet.convert("RGB"))  # body alpha is the gloss mask, not transparency
        contents += ["LIVERY SHEET:", sheet]

    log = DebugRun("AI preview re-render run")
    log.save("sent_pose_guide.png", guide)
    log.save("sent_screenshot.png", shot)
    if sheet is not None:
        log.save("sent_livery_sheet.jpg", sheet, quality=90)
    log.line(f"model: {model or 'app default'}; aspect {RESTAGE_ASPECT}; background transparent; "
             f"images: guide {guide.size}, screenshot {shot.size}, sheet {sheet.size if sheet else 'none'}")
    log.line("prompt:\n" + prompt + "\n")

    engine = AIEngine(api_key)
    say(f"Asking {model or 'Nano Banana 3'} to redraw the car like the reference (30-90 s)...")
    t0 = time.time()
    try:
        img = engine._run_image_request(
            contents, system_instruction="", target_resolution=0, model_name=model, sizes=("2K", None),
            label="preview re-render", aspect_ratio=RESTAGE_ASPECT, postprocess=lambda im: im,
            background="transparent", use_search=False)
    except Exception as e:
        log.line(f"ERROR after {time.time() - t0:.0f}s: {str(e)[:500]}")
        raise
    log.line(f"got {img.size[0]}x{img.size[1]} {img.mode} in {time.time() - t0:.0f}s")
    log.save("returned_by_gemini.png", img)

    rgba = np.asarray(img.convert("RGBA"))
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    if (alpha < 0.06).mean() >= 0.05:
        how = "transparent background from the model"
    else:
        alpha = alpha_from_plain_background(rgb)
        how = "background keyed out locally (the model sent no transparency)"
    alpha = _keep_car_pieces(alpha)
    log.line(how)
    log.save("matte.png", Image.fromarray((alpha * 255).astype(np.uint8)))
    bb = _bbox(alpha > 0.03)
    if bb is None:
        raise RuntimeError("The AI picture came back without a car in it - try again.")
    out = np.dstack([rgb, (alpha * 255).astype(np.uint8)])[bb[1]:bb[3], bb[0]:bb[2]]
    car = Image.fromarray(np.ascontiguousarray(out), "RGBA")
    log.save("car.png", car)
    return car, f"{model or 'app image model'}, {how}, {time.time() - t0:.0f} s"


def analysis_from_render(car: Image.Image) -> Tuple[Image.Image, CarAnalysis]:
    """(source RGB, CarAnalysis) for compose_preview from a re-rendered car (already level and cut out)."""
    arr = np.asarray(car.convert("RGBA"))
    alpha = arr[:, :, 3].astype(np.float32) / 255.0
    src = Image.fromarray(np.ascontiguousarray(arr[:, :, :3]), "RGB")
    analysis = CarAnalysis(alpha=alpha, method="AI re-render like the reference", box=_bbox(alpha > 0.5),
                           closed_cockpit=False)  # windows are drawn by the model - never fill from the source
    return src, analysis
