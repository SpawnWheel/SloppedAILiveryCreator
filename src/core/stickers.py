"""
AI stickers: turns the transparent sheet Nano Banana 3 returns into separate, placeable stickers.

Why stickers and not paint: in game a logo needs its own finish (glossy vinyl on a matte / chrome car - see
finish_maps.py). Painted into the livery it can only take the paint's finish. The Paint Editor therefore puts each
sticker on its own layer in STICKERS & DECALS, and only the logo's own pixels count as sticker.

What goes wrong with the raw answer (live tests, 18 Dec 2026, Ginetta G40 sheet) and is fixed here:
  * the model can copy parts of the livery it was shown (stripes, existing numbers) into the transparent sheet.
    Invisible on top of the same livery, but those stripes would turn into glossy vinyl -> drop_copied()
  * a sticker can stick out of a narrow selected area -> fit_to_area()
Pure numpy / cv2 / PIL - no Qt.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

WORK_DIM = 1024           # masks are analysed at this size
ALPHA_MIN = 10            # fainter than this = nothing there
COPY_TOLERANCE = 30       # max channel difference that still counts as "the same paint as underneath"
COPY_SHARE = 0.80         # a connected shape matching the livery at least this much may be copied from it...
COPY_EDGE_SHARE = 0.8     # ...and is, when this much of its open outline follows an edge in the paint (measured on
                          # live answers: copied stripes 0.9+, lettering that happens to lie on its own colour < 0.65)
COPY_OPEN_SHARE = 0.3     # a copied stripe borders on transparency at least this much (else it is part of a sticker)
COPY_MIN_AREA = 0.00004   # smaller patches (fraction of the sheet) inside a sticker are left alone
FIT_OUTSIDE = 0.01        # share of a sticker that may stick out of its area (soft edges)
GROUP_GAP = 0.010         # parts closer than this (fraction of the sheet) belong to the same sticker
MAX_STICKERS = 40         # more separate pieces than this: keep them together as one layer


@dataclass
class Sticker:
    image: Image.Image    # RGBA, cropped to the sticker
    x: float              # centre on the sheet, px
    y: float
    scale: float = 1.0    # size it should be placed at (< 1 when it had to shrink to fit its area)
    area: int = 1         # 1-based selected area it belongs to


def _step(size: Tuple[int, int]) -> int:
    return max(1, max(size) // WORK_DIM)


def _small(mask: np.ndarray, k: int) -> np.ndarray:
    """Downscales a mask by k, keeping thin strokes (any pixel set in a cell sets it)."""
    m = mask.astype(np.uint8)
    return cv2.dilate(m, np.ones((k, k), np.uint8), anchor=(0, 0))[::k, ::k] if k > 1 else m


def _ellipse(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def clear_share(img: Image.Image) -> float:
    """Share of the picture that is (nearly) fully transparent."""
    return float((np.asarray(img.convert("RGBA"))[..., 3] < ALPHA_MIN).mean())


def _follows_paint(shapes: np.ndarray, labels: np.ndarray, n: int, solid: np.ndarray, under: np.ndarray,
                   reach: int) -> np.ndarray:
    """
    Per label, bool: does this shape's outline follow the edges of the paint below? True for a stripe or logo copied
    from the livery, False for a new sticker, even one in the paint's own colour.
    """
    inner = cv2.erode(shapes.astype(np.uint8), np.ones((3, 3), np.uint8))
    if not inner.any():
        inner = shapes.astype(np.uint8)
    dist, idx = cv2.distanceTransformWithLabels(1 - inner, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ring = (dist > reach / 2) & (dist <= reach)
    src = np.flatnonzero(inner.ravel())[idx[ring] - 1]          # nearest pixel of the shape
    is_open = ~solid[ring]
    differs = np.abs(under[ring] - under.reshape(-1, 3)[src]).max(axis=1) > COPY_TOLERANCE
    owner = labels.ravel()[src]
    outline = np.bincount(owner, minlength=n)
    open_px = np.bincount(owner, weights=is_open, minlength=n)
    on_edge = np.bincount(owner, weights=is_open & differs, minlength=n)
    out = (open_px > 0) & (open_px >= COPY_OPEN_SHARE * outline) & (on_edge >= COPY_EDGE_SHARE * open_px)
    out[0] = False
    return out


def drop_copied(sheet: Image.Image, livery: Image.Image) -> Tuple[Image.Image, float]:
    """
    Clears what the model copied from the livery instead of designing: shapes in the colour of the paint right under
    them whose outline also follows the paint's. New stickers stay, also where they cross a stripe of their own
    colour or lie on paint of the same colour (a white number plate on a white door).
    Returns (sheet, share of the drawn pixels that was cleared).
    """
    a = np.asarray(sheet.convert("RGBA")).copy()
    paint = livery.convert("RGB")
    if paint.size != sheet.size:
        paint = paint.resize(sheet.size, Image.Resampling.LANCZOS)
    solid = a[..., 3] >= 128
    total = int(solid.sum())
    if not total:
        return Image.fromarray(a, "RGBA"), 0.0
    long_side = max(sheet.size)
    under = np.asarray(paint).astype(np.int16)
    rgb = a[..., :3].astype(np.int16)
    r = max(1, round(long_side / 2048))                # copies can sit a few px off
    same = np.zeros(solid.shape, bool)
    for dy in (-r, 0, r):
        for dx in (-r, 0, r):
            same |= np.abs(rgb - np.roll(under, (dy, dx), (0, 1))).max(axis=2) <= COPY_TOLERANCE
    same &= solid
    reach = max(6, round(long_side * 0.004))
    copied = np.zeros(solid.shape, bool)

    # stripes, also when a real sticker lies on them. Split at the paint's own edges, so a copied stripe isn't taken
    # together with a sticker's backing that happens to match the paint next to it.
    box = np.ones((3, 3), np.uint8)
    paint8 = np.asarray(paint)
    edges = cv2.morphologyEx(paint8, cv2.MORPH_GRADIENT, box).max(axis=2) > COPY_TOLERANCE
    kernel = np.ones((max(3, round(long_side * 0.002)),) * 2, np.uint8)
    patches = cv2.morphologyEx((same & ~edges).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    if patches.any():
        n, lab, stats, _ = cv2.connectedComponentsWithStats(patches, connectivity=8)
        gone = _follows_paint(patches > 0, lab, n, solid, under, reach)
        gone &= stats[:, cv2.CC_STAT_AREA] >= COPY_MIN_AREA * solid.size
        grown = cv2.dilate(gone[lab].astype(np.uint8), np.ones((4 * r + 1,) * 2, np.uint8)) > 0
        copied |= grown & same

    # whole shapes that look like the paint under them (an existing logo, a leftover bit of stripe)
    n, lab = cv2.connectedComponents((solid & ~copied).astype(np.uint8), connectivity=8)
    match = np.bincount(lab.ravel(), weights=same.ravel(), minlength=n)
    alike = match >= COPY_SHARE * np.maximum(np.bincount(lab.ravel(), minlength=n), 1)
    alike[0] = False
    if alike.any():
        copied |= (alike & _follows_paint(alike[lab], lab, n, solid, under, reach))[lab]
    if not copied.any():
        return Image.fromarray(a, "RGBA"), 0.0

    # soft edges and slivers left along a cleared shape go with it
    kept = (solid & ~copied).astype(np.uint8)
    body = cv2.dilate(cv2.morphologyEx(kept, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), np.ones((7, 7), np.uint8)) > 0
    beside = cv2.dilate(copied.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    a[copied | (beside & ~body)] = 0
    return Image.fromarray(a, "RGBA"), float(copied.sum()) / total


def _groups(solid_small: np.ndarray, gap: int) -> Tuple[int, np.ndarray]:
    """Labels parts closer than `gap` px together (letters of a word, a logo and its tag line)."""
    r = max(1, gap // 2)
    n, lab = cv2.connectedComponents(cv2.dilate(solid_small, _ellipse(r)), connectivity=8)
    return n - 1, lab


def fit_to_area(solid: np.ndarray, area: np.ndarray) -> Tuple[float, float, float]:
    """
    (scale, dx, dy) that brings the drawn pixels `solid` inside `area` (masks of the same size): the largest scale
    that fits anywhere, at the spot closest to where it was drawn. (1, 0, 0) = fits already.
    The scale is about the centre of solid's bounding box, dx / dy are the shift of that centre.
    """
    solid, area = np.asarray(solid) > 0, np.asarray(area) > 0
    if not solid.any() or not area.any() or (solid & ~area).sum() <= FIT_OUTSIDE * solid.sum():
        return 1.0, 0.0, 0.0
    ys, xs = np.nonzero(solid)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    shape = solid[y0:y1, x0:x1].astype(np.float32)
    ay, ax = np.nonzero(area)
    al, at, ar, ab = ax.min(), ay.min(), ax.max() + 1, ay.max() + 1
    room = np.pad(area[at:ab, al:ar].astype(np.uint8), 1)
    margin = max(1, round(0.04 * min(ar - al, ab - at)))          # don't glue a moved sticker to the outline
    inner = cv2.erode(room, _ellipse(margin))
    room = inner if inner.any() else room
    blocked = 1.0 - room.astype(np.float32)
    H, W = blocked.shape
    for step in range(20, 1, -1):
        s = step / 20.0
        w, h = max(1, round(shape.shape[1] * s)), max(1, round(shape.shape[0] * s))
        if w > W or h > H:
            continue
        piece = cv2.resize(shape, (w, h), interpolation=cv2.INTER_AREA)
        outside = cv2.matchTemplate(blocked, piece, cv2.TM_CCORR)  # drawn pixels outside, for every position
        py, px = np.nonzero(outside <= FIT_OUTSIDE * piece.sum())
        if len(px):
            tx, ty = px + w / 2.0 + al - 1, py + h / 2.0 + at - 1
            k = int(((tx - cx) ** 2 + (ty - cy) ** 2).argmin())
            return s, float(tx[k] - cx), float(ty[k] - cy)
    return 1.0, 0.0, 0.0


def split(sheet: Image.Image, mask: np.ndarray, max_stickers: int = MAX_STICKERS) -> List[Sticker]:
    """
    Cuts a transparent sheet into separate stickers. mask: the selected areas (sheet size, > 0 = selected) - each
    sticker goes to the area it lies on and is moved / shrunk to fit it; anything not touching an area is dropped.
    """
    a = np.asarray(sheet.convert("RGBA"))
    H, W = a.shape[:2]
    solid = a[..., 3] >= ALPHA_MIN
    if not solid.any():
        return []
    from src.core.ai_engine import AIEngine

    k = _step((W, H))
    small = _small(solid, k)
    sh, sw = small.shape
    gap = max(2, round(max(sh, sw) * GROUP_GAP))
    out: List[Sticker] = []

    def cut(group_small: np.ndarray, area_no: int, fit: Tuple[float, ...]) -> None:
        """One sticker from the pixels under `group_small`; fit = (scale, dx, dy, pivot x, pivot y) in sheet px."""
        ys, xs = np.nonzero(group_small)
        x0, y0 = max(0, (xs.min() - 1) * k), max(0, (ys.min() - 1) * k)
        x1, y1 = min(W, (xs.max() + 2) * k), min(H, (ys.max() + 2) * k)
        m = cv2.resize(group_small[y0 // k:-(-y1 // k), x0 // k:-(-x1 // k)].astype(np.uint8), None, fx=k, fy=k,
                       interpolation=cv2.INTER_NEAREST)[: y1 - y0, : x1 - x0]
        piece = a[y0:y1, x0:x1].copy()
        piece[(m == 0) | (piece[..., 3] < ALPHA_MIN)] = 0
        py, px = np.nonzero(piece[..., 3])
        if not len(px):
            return
        piece = piece[py.min():py.max() + 1, px.min():px.max() + 1]
        cx = x0 + px.min() + piece.shape[1] / 2.0
        cy = y0 + py.min() + piece.shape[0] / 2.0
        s, dx, dy, ox, oy = fit
        out.append(Sticker(Image.fromarray(piece, "RGBA"), ox + (cx - ox) * s + dx, oy + (cy - oy) * s + dy, s,
                           area_no))

    min_px = max(4, int(0.00002 * small.size))      # specks
    sel = np.asarray(mask) > 0
    if sel.shape != (H, W):
        sel = np.asarray(Image.fromarray(sel.astype(np.uint8) * 255, "L").resize((W, H), Image.Resampling.NEAREST)) > 0
    sel_small = sel[::k, ::k].astype(np.uint8)
    _, parts = cv2.connectedComponents(sel_small, connectivity=8)
    areas = []                                       # in the numbering shown on the canvas
    for x0, y0, x1, y1 in AIEngine.mask_areas(sel.astype(np.uint8)):
        ids = parts[y0 // k:-(-y1 // k), x0 // k:-(-x1 // k)]
        ids = np.bincount(ids[ids > 0], minlength=1)
        if ids.sum():
            areas.append(parts == int(ids.argmax()))
    if not areas:
        areas = [sel_small > 0]

    # Each connected shape belongs to the area it overlaps most, so stickers on neighbouring areas never merge
    reach = [cv2.dilate(m.astype(np.uint8), _ellipse(gap)) > 0 for m in areas]
    n_fine, fine = cv2.connectedComponents(small, connectivity=8)
    owner = np.zeros(n_fine, int)
    flat = fine.ravel()
    best = np.zeros(n_fine)
    for i, m in enumerate(reach):
        hit = np.bincount(flat, weights=m.ravel(), minlength=n_fine)
        better = hit > best
        owner[better], best[better] = i + 1, hit[better]
    owner[0] = 0
    # a letter or tag line that landed just outside goes with the sticker it belongs to
    _, near = _groups(small, gap)
    first = np.zeros(n_fine, int)
    first[flat[::-1]] = near.ravel()[::-1]           # the group each shape is in
    for g in np.unique(first[(owner == 0) & (np.arange(n_fine) > 0)]):
        members = (first == g) & (np.arange(n_fine) > 0)
        owned = members & (owner > 0)
        if owned.any():
            owner[members & (owner == 0)] = owner[int(np.where(owned, best, -1).argmax())]
    if not owner.any():                              # everything landed beside the areas: bring it into the biggest
        owner[1:] = int(np.argmax([m.sum() for m in areas])) + 1
    for i, m in enumerate(areas):
        mine = (owner == i + 1)[fine]
        if int((small[mine] > 0).sum()) < min_px:
            continue
        mine = mine & (small > 0)
        s, dx, dy = fit_to_area(mine, m)
        ys, xs = np.nonzero(mine)
        pivot = ((xs.min() + xs.max() + 1) / 2.0 * k, (ys.min() + ys.max() + 1) / 2.0 * k)
        fit = (s, dx * k, dy * k, *pivot)
        c, g = _groups(mine.astype(np.uint8), gap)
        ids = [j for j in range(1, c + 1) if int((mine & (g == j)).sum()) >= min_px]
        if len(ids) > max_stickers:
            cut(np.isin(g, ids) & mine, i + 1, fit)
        else:
            for j in ids:
                cut((g == j) & mine, i + 1, fit)
    return out


def up_hints(template: Optional[Image.Image], mask: np.ndarray) -> List[str]:
    """
    Which way is up on the car for each selected area ("Area 1: up on the car is down on the sheet"), from the
    template's up arrows (Template Notes) or its rotated placeholder numbers. Areas nothing is known about are left
    out.
    """
    if template is None:
        return []
    from src.core import template_fit, template_notes
    from src.core.ai_engine import AIEngine

    try:
        analysis = template_fit.analyse_template(template)
        if analysis is None or analysis.labels is None:
            return []
        notes = template_notes.load_notes(template)
        marks = []                                   # (panel, x, y, clockwise angle)
        for arrow in (notes.arrows if notes is not None else []):
            marks.append((template_notes.panel_index_at(analysis, arrow.pos), *arrow.pos, float(arrow.angle)))
        with_arrow = {m[0] for m in marks}
        for m in analysis.markers:
            if m.panel >= 0 and m.rotation is not None and m.panel not in with_arrow:
                l, t, r, b = m.box
                marks.append((m.panel, (l + r) / 2, (t + b) / 2, float(m.rotation)))
        H, W = np.asarray(mask).shape[:2]
        out = []
        for i, (x0, y0, x1, y1) in enumerate(AIEngine.mask_areas(mask)):
            cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
            panel = template_notes.panel_index_at(analysis, (cx, cy))
            near = [m for m in marks if m[0] == panel and panel >= 0]
            if near:
                m = min(near, key=lambda q: (q[1] - cx) ** 2 + (q[2] - cy) ** 2)
                out.append(f"Area {i + 1}: up on the car is {template_notes._direction(m[3])} on the sheet.")
        return out
    except Exception as e:     # a hint is a bonus - never block a generation over it
        print(f"[Stickers] up directions skipped: {e}")
        return []
