"""
Template notes: guide marks the user puts on a car's UV template, saved once per template.

  * Up arrows - "this way up": dragged onto a panel, pointing to where the top of the car part is. They are
                drawn onto Image 1 (the layout map sent to the AI) and drive the upright repaint pass.
  * Notes     - short pieces of text placed anywhere on the sheet ("this is the roof", "keep plain", ...),
                drawn onto Image 1 as numbered yellow boxes and repeated in the prompt so the model reads them
                reliably.
  * Areas     - lasso outlines (A1, A2, ...), drawn onto Image 1 and explained in the prompt like the arrows:
                  note          (cyan) - the area's note applies inside the outline
                  out of bounds (red)  - the livery's paint carries on through it, but no logos, numbers, text or
                                         other important elements go there (e.g. a hooked flap that wraps away).
                                         Optionally (setting `out_of_bounds_cleanup`) a masked edit after each
                                         generation removes anything the model still put there.

The prompt tells the model the marks are guidance only: it must not paint them, or their text, into the livery.
Anything the model still copies into the dark background is cut away by the template clip afterwards.

Everything is stored in fractions of the template (0..1), so notes work at any resolution.
Files: Documents/AMS2 Livery Studio/Template Notes/<fingerprint>.json (config key `template_notes_dir`).
"""

from __future__ import annotations

import hashlib
import json
import math
import textwrap
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.core.config import config

Point = Tuple[float, float]

# Colours used on Image 1 and in the editor, chosen to stand out from the guide's greys and from livery paint.
ARROW_COLOUR = (255, 0, 200)        # magenta
ARROW_EDGE = (0, 0, 0)
NOTE_FILL = (255, 221, 0)           # yellow
NOTE_TEXT = (0, 0, 0)
NOTE_EDGE = (0, 0, 0)

ARROW_LENGTH = 0.07                 # arrow length as a fraction of the sheet's long side (scale 1.0)
NOTE_FONT = 0.0125                  # note text height as a fraction of the sheet's long side
NOTE_WRAP = 28                      # characters per line before a note wraps
MAX_NOTE_CHARS = 140
AREA_LABEL_MIN = 0.0034             # smallest area label text; below this only "A1" is shown

# Lasso areas: kind -> (outline colour, label shown on Image 1 / in the editor)
AREA_KINDS = {
    "note": ((0, 200, 255), "NOTE"),
    "out": ((255, 40, 40), "OUT OF BOUNDS"),
}


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------

@dataclass
class UpArrow:
    pos: Point                # arrow centre (fractions)
    angle: float = 0.0        # clockwise degrees from "up on the sheet" to "up on the car"
    scale: float = 1.0        # size multiplier

    def rotation90(self) -> int:
        """Angle snapped to 0 / 90 / 180 / 270."""
        return int(round(self.angle / 90.0)) * 90 % 360


@dataclass
class Note:
    pos: Point                # top-left corner of the note box (fractions)
    text: str = ""


@dataclass
class NoteArea:
    """A lasso area: polygons applied in order ("add" fills, "sub" cuts out), in fractions of the template."""
    parts: List[Tuple[str, List[Point]]] = field(default_factory=list)
    kind: str = "note"        # note | out
    text: str = ""

    def bbox(self) -> Tuple[float, float, float, float]:
        pts = [pt for op, poly in self.parts if op == "add" for pt in poly]
        if not pts:
            return (0.0, 0.0, 0.0, 0.0)
        xs, ys = [x for x, _ in pts], [y for _, y in pts]
        return (min(xs), min(ys), max(xs), max(ys))

    def moved(self, dx: float, dy: float) -> "NoteArea":
        return NoteArea([(op, [(x + dx, y + dy) for x, y in poly]) for op, poly in self.parts], self.kind, self.text)


@dataclass
class TemplateNotes:
    fingerprint: str = ""
    name: str = ""
    arrows: List[UpArrow] = field(default_factory=list)
    notes: List[Note] = field(default_factory=list)
    areas: List[NoteArea] = field(default_factory=list)
    legacy: dict = field(default_factory=dict)   # keys from older versions of this file, kept untouched

    def is_empty(self) -> bool:
        return not (self.arrows or self.text_notes() or self.areas)

    def areas_of(self, kind: str) -> List[NoteArea]:
        return [a for a in self.areas if a.kind == kind]

    def text_notes(self) -> List[Note]:
        """Notes that actually say something."""
        return [n for n in self.notes if n.text.strip()]

    def summary(self) -> str:
        parts = []
        if self.arrows:
            parts.append(f"{len(self.arrows)} up arrow{'s' if len(self.arrows) != 1 else ''}")
        tn = self.text_notes()
        if tn:
            parts.append(f"{len(tn)} note{'s' if len(tn) != 1 else ''}")
        if self.areas:
            parts.append(f"{len(self.areas)} area{'s' if len(self.areas) != 1 else ''}")
        return " · ".join(parts)

    # ------------------------------------------------------------------ (de)serialisation
    def to_json(self) -> dict:
        d = dict(self.legacy)
        d.update({
            "version": 3,
            "fingerprint": self.fingerprint,
            "name": self.name,
            "arrows": [{"pos": list(a.pos), "angle": round(float(a.angle), 2), "scale": round(float(a.scale), 3)}
                       for a in self.arrows],
            "notes": [{"pos": list(n.pos), "text": n.text} for n in self.notes],
            "areas": [{"kind": a.kind, "text": a.text,
                       "parts": [{"op": op, "pts": [[round(x, 5), round(y, 5)] for x, y in poly]}
                                 for op, poly in a.parts]} for a in self.areas],
        })
        return d

    @classmethod
    def from_json(cls, d: dict) -> "TemplateNotes":
        def pt(p):
            return (float(p[0]), float(p[1]))

        n = cls(fingerprint=str(d.get("fingerprint", "")), name=str(d.get("name", "")))
        for a in d.get("arrows", []) or []:
            try:
                n.arrows.append(UpArrow(pt(a["pos"]), float(a.get("angle", 0.0)) % 360,
                                        float(np.clip(float(a.get("scale", 1.0)), 0.3, 4.0))))
            except Exception:
                pass
        for t in d.get("notes", []) or []:
            try:
                n.notes.append(Note(pt(t["pos"]), str(t.get("text", ""))[:MAX_NOTE_CHARS]))
            except Exception:
                pass
        for a in d.get("areas", []) or []:
            try:
                parts = [("sub" if part.get("op") == "sub" else "add", [pt(q) for q in part["pts"]])
                         for part in a.get("parts", [])]
                kind = a.get("kind")
                kind = "out" if kind == "keep_clear" else kind if kind in AREA_KINDS else "note"
                if any(op == "add" and len(poly) >= 3 for op, poly in parts):
                    n.areas.append(NoteArea(parts, kind, str(a.get("text", ""))[:MAX_NOTE_CHARS]))
            except Exception:
                pass
        known = {"version", "fingerprint", "name", "arrows", "notes", "areas"}
        n.legacy = {k: v for k, v in d.items() if k not in known}
        return n


# ----------------------------------------------------------------------------------------------
# Fingerprint + storage
# ----------------------------------------------------------------------------------------------

def fingerprint(img: Image.Image) -> str:
    """Stable id for a template image (same file -> same id across sessions; Python's hash() is salted)."""
    thumb = img.convert("RGBA").resize((64, 64), Image.Resampling.BILINEAR)
    h = hashlib.sha1()
    h.update(f"{img.size[0]}x{img.size[1]}".encode())
    # quantise a little so re-encoding (PNG <-> PSD composite) doesn't change the id
    h.update((np.asarray(thumb) // 8).astype(np.uint8).tobytes())
    return h.hexdigest()[:20]


def notes_dir() -> Path:
    custom = config.get("template_notes_dir", "")
    return Path(custom) if custom else Path.home() / "Documents" / "AMS2 Livery Studio" / "Template Notes"


_cache: Dict[str, Optional[TemplateNotes]] = {}


def load_notes(img: Optional[Image.Image]) -> Optional[TemplateNotes]:
    """Saved notes for this template, or None."""
    if img is None:
        return None
    fp = fingerprint(img)
    if fp in _cache:
        return _cache[fp]
    path = notes_dir() / f"{fp}.json"
    notes = None
    if path.is_file():
        try:
            notes = TemplateNotes.from_json(json.loads(path.read_text(encoding="utf-8")))
            notes.fingerprint = fp
        except Exception as e:
            print(f"[TemplateNotes] could not read {path}: {e}")
    _cache[fp] = notes
    return notes


def notes_for(img: Image.Image, name: str = "") -> TemplateNotes:
    """Saved notes for this template, or a new empty set (not saved until save_notes)."""
    n = load_notes(img)
    if n is None:
        n = TemplateNotes(fingerprint=fingerprint(img), name=name)
    elif name and not n.name:
        n.name = name
    return n


def save_notes(img: Image.Image, notes: TemplateNotes) -> Path:
    fp = fingerprint(img)
    notes.fingerprint = fp
    d = notes_dir()
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{fp}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(notes.to_json(), indent=1), encoding="utf-8")
    tmp.replace(path)
    _cache[fp] = notes
    return path


def forget_cache() -> None:
    _cache.clear()


# ----------------------------------------------------------------------------------------------
# Geometry shared by the editor and the renderer
# ----------------------------------------------------------------------------------------------

def arrow_shape(arrow: UpArrow, size: Tuple[int, int]) -> List[Tuple[float, float]]:
    """Outline of the arrow (block arrow, head at the 'up' end) in pixels of an image of `size`."""
    W, H = size
    L = ARROW_LENGTH * max(W, H) * arrow.scale
    shaft, head_w, head_l = 0.13 * L, 0.42 * L, 0.42 * L
    # pointing up, centred on the origin
    pts = [(-shaft, L / 2), (-shaft, -L / 2 + head_l), (-head_w, -L / 2 + head_l), (0, -L / 2),
           (head_w, -L / 2 + head_l), (shaft, -L / 2 + head_l), (shaft, L / 2)]
    a = math.radians(arrow.angle)
    ca, sa = math.cos(a), math.sin(a)
    cx, cy = arrow.pos[0] * W, arrow.pos[1] * H
    return [(cx + x * ca - y * sa, cy + x * sa + y * ca) for x, y in pts]


def arrow_tip(arrow: UpArrow, size: Tuple[int, int]) -> Tuple[float, float]:
    return arrow_shape(arrow, size)[3]


def area_mask(area: NoteArea, size: Tuple[int, int]) -> Image.Image:
    """The area as an L mask (255 inside) of an image of `size`."""
    W, H = size
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    for op, poly in area.parts:
        if len(poly) >= 3:
            d.polygon([(x * W, y * H) for x, y in poly], fill=255 if op == "add" else 0)
    return m


def areas_mask(notes: Optional[TemplateNotes], size: Tuple[int, int], kind: Optional[str] = None
               ) -> Optional[Image.Image]:
    """Union of the areas (of one kind, or all) as an L mask, or None when there are none."""
    areas = [] if notes is None else [a for a in notes.areas if kind is None or a.kind == kind]
    if not areas:
        return None
    out = Image.new("L", size, 0)
    for a in areas:
        out.paste(255, (0, 0), area_mask(a, size))
    return out if out.getbbox() else None


def area_label(index: int, area: NoteArea) -> str:
    """'A1', 'A2 OUT OF BOUNDS' (note areas carry their text in the prompt line)."""
    tag = AREA_KINDS.get(area.kind, AREA_KINDS["note"])[1]
    return f"A{index + 1}" if area.kind == "note" else f"A{index + 1} {tag}"


@dataclass(frozen=True)
class AreaLabel:
    """Where an area's label goes, in pixels of the sheet: text lines in a box that fits inside the outline."""
    lines: Tuple[str, ...]
    px: int                                     # font size
    box: Tuple[float, float, float, float]      # l, t, r, b
    baselines: Tuple[float, ...]                # y of each line; every line is centred on the box
    scale: float                                # 1.0 = full size, smaller in a small area (for the border width)


_LABEL_PAD, _LABEL_GAP, _LABEL_MARGIN = 0.28, 0.32, 0.12     # box padding, line gap, gap to the outline (x font size)


@lru_cache(maxsize=256)
def _text_extent(text: str) -> Tuple[float, float]:
    """(width, capital height) of bold label text at font size 1."""
    f = _font(200)
    cap = f.getbbox("A", anchor="ls")
    return f.getlength(text) / 200.0, -cap[1] / 200.0


def _label_box(lines: Tuple[str, ...]) -> Tuple[float, float]:
    """Width and height of the label box at font size 1."""
    cap = _text_extent("A")[1]
    return (max(_text_extent(s)[0] for s in lines) + 2 * _LABEL_PAD,
            len(lines) * cap + (len(lines) - 1) * _LABEL_GAP + 2 * _LABEL_PAD)


def area_label_layout(index: int, area: NoteArea, size: Tuple[int, int]) -> Optional[AreaLabel]:
    """
    The label sized and wrapped to sit inside the area: normal note size where there is room, smaller (on up to four
    lines) in a small area, and only "A1" when the full text would be too small to read. None for an empty area.
    """
    parts = tuple((op, tuple((float(x), float(y)) for x, y in poly)) for op, poly in area.parts)
    return _area_label_layout(area_label(index, area), parts, (int(size[0]), int(size[1])))


@lru_cache(maxsize=256)         # the editor asks on every repaint
def _area_label_layout(label: str, parts: tuple, size: Tuple[int, int]) -> Optional[AreaLabel]:
    W, H = size
    l, t, r, b = NoteArea(list(parts)).bbox()
    l, t, r, b = max(0.0, l) * W, max(0.0, t) * H, min(1.0, r) * W, min(1.0, b) * H     # the part on the sheet
    if r <= l or b <= t:
        return None
    # the area on a small grid of its own, as a running sum: "is this rectangle all inside?" is then one lookup
    k = 256.0 / max(r - l, b - t)
    m = Image.new("L", (max(1, round((r - l) * k)), max(1, round((b - t) * k))), 0)
    d = ImageDraw.Draw(m)
    for op, poly in parts:
        if len(poly) >= 3:
            d.polygon([((x * W - l) * k, (y * H - t) * k) for x, y in poly], fill=1 if op == "add" else 0)
    grid = np.asarray(m, dtype=np.int64)
    if not grid.any():
        return None
    gh, gw = grid.shape
    total = np.zeros((gh + 1, gw + 1), np.int64)
    total[1:, 1:] = grid.cumsum(0).cumsum(1)

    def spots(lines, px):
        """Top-left grid cells (ys, xs) where the label plus its margin is completely inside the area."""
        bw, bh = _label_box(lines)
        cw = max(1, math.ceil((bw + 2 * _LABEL_MARGIN) * px * k))
        ch = max(1, math.ceil((bh + 2 * _LABEL_MARGIN) * px * k))
        if cw > gw or ch > gh:
            return np.empty(0, int), np.empty(0, int)
        inside = total[ch:, cw:] - total[:-ch, cw:] - total[ch:, :-cw] + total[:-ch, :-cw]
        return np.nonzero(inside == cw * ch)

    full = max(12, int(round(NOTE_FONT * max(W, H))))
    least = min(full, max(6, int(round(AREA_LABEL_MIN * max(W, H)))))

    def largest(lines):
        """Biggest font size that fits, 0 if none does."""
        lo, hi = least - 1, full
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if len(spots(lines, mid)[0]) else (lo, mid - 1)
        return lo if lo >= least else 0

    words = label.split()
    short = (words[0],)
    wraps = [(label,)]
    if len(words) == 4:         # A1 OUT OF BOUNDS
        a, w1, w2, w3 = words
        wraps += [(f"{a} {w1} {w2}", w3), (a, f"{w1} {w2}", w3), (a, w1, w2, w3)]
    lines = max(wraps, key=largest)     # the first (fewest lines) wins a tie
    px = largest(lines)
    if not px:
        lines = short
        px = largest(lines)

    bw, bh = (v * (px or least) for v in _label_box(lines))
    if px:
        ys, xs = spots(lines, px)
        if px == full:          # room to spare: out of the way, at the top left
            i = 0
        else:
            i = int(np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2))
        x, y = l + xs[i] / k + _LABEL_MARGIN * px, t + ys[i] / k + _LABEL_MARGIN * px
    else:                       # a sliver: the smallest readable "A1", centred on it
        px = least
        ys, xs = np.nonzero(grid)
        i = int(np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2))
        x = min(max(0.0, l + (xs[i] + 0.5) / k - bw / 2), max(0.0, W - bw))
        y = min(max(0.0, t + (ys[i] + 0.5) / k - bh / 2), max(0.0, H - bh))
    cap = _text_extent("A")[1]
    baselines = tuple(y + (_LABEL_PAD + cap + n * (cap + _LABEL_GAP)) * px for n in range(len(lines)))
    return AreaLabel(tuple(lines), px, (x, y, x + bw, y + bh), baselines, px / full)


def wrap_note(text: str) -> List[str]:
    lines: List[str] = []
    for para in (text or "").strip().splitlines():
        lines += textwrap.wrap(para, NOTE_WRAP) or [""]
    return lines or [""]


def note_label(index: int, text: str) -> List[str]:
    """Lines drawn in a note box: '1. first line', then the wrapped rest."""
    lines = wrap_note(text)
    lines[0] = f"{index + 1}. {lines[0]}"
    return lines


# ----------------------------------------------------------------------------------------------
# Drawing the marks onto Image 1
# ----------------------------------------------------------------------------------------------

_FONT_FILES = ("arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "arial.ttf")


def _font(px: int) -> ImageFont.ImageFont:
    for name in _FONT_FILES:
        try:
            return ImageFont.truetype(name, px)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=px)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def draw_marks(guide: Image.Image, notes: Optional[TemplateNotes]) -> Image.Image:
    """Draws the up arrows and notes onto the layout map (same size as the template)."""
    if notes is None or notes.is_empty():
        return guide
    out = guide.convert("RGB").copy()
    W, H = out.size
    edge = max(2, int(round(0.0016 * max(W, H))))
    if notes.areas:
        out = _draw_areas(out, notes, edge)
    d = ImageDraw.Draw(out)

    for a in notes.arrows:
        shape = arrow_shape(a, (W, H))
        d.polygon(shape, fill=ARROW_COLOUR, outline=ARROW_EDGE, width=edge)
        # "UP" just beyond the arrowhead, always upright on the sheet so the model can read it
        tip = shape[3]
        ang = math.radians(a.angle)
        L = ARROW_LENGTH * max(W, H) * a.scale
        f = _font(max(10, int(0.28 * L)))
        tx, ty = tip[0] + math.sin(ang) * 0.28 * L, tip[1] - math.cos(ang) * 0.28 * L
        d.text((tx, ty), "UP", font=f, fill=ARROW_COLOUR, anchor="mm", stroke_width=edge, stroke_fill=ARROW_EDGE)

    px = max(12, int(round(NOTE_FONT * max(W, H))))
    f = _font(px)
    pad = max(4, px // 3)
    for i, n in enumerate(notes.text_notes()):
        lines = note_label(i, n.text)
        text = "\n".join(lines)
        l, t, r, b = d.multiline_textbbox((0, 0), text, font=f, spacing=px // 4)
        bw, bh = (r - l) + 2 * pad, (b - t) + 2 * pad
        x = min(max(0, n.pos[0] * W), max(0, W - bw))
        y = min(max(0, n.pos[1] * H), max(0, H - bh))
        d.rectangle([x, y, x + bw, y + bh], fill=NOTE_FILL, outline=NOTE_EDGE, width=edge)
        d.multiline_text((x + pad - l, y + pad - t), text, font=f, fill=NOTE_TEXT, spacing=px // 4)
    return out


def _outline_ring(m: Image.Image, edge: int) -> Tuple[Image.Image, Tuple[int, int]]:
    """
    A band `edge` px either side of the outline of mask `m`, and where it goes on the sheet. Only the area's own box
    is worked on: filtering the whole 4096 x 6144 sheet took about 30 s per area and froze the app.
    """
    l, t, r, b = m.getbbox()
    pad = 2 * edge
    box = (max(0, l - pad), max(0, t - pad), min(m.width, r + pad), min(m.height, b + pad))
    part, k = m.crop(box), 2 * edge + 1
    try:
        import cv2

        a, kernel = np.asarray(part), np.ones((k, k), np.uint8)
        ring = Image.fromarray(cv2.subtract(cv2.dilate(a, kernel), cv2.erode(a, kernel)))
    except ImportError:
        from PIL import ImageChops, ImageFilter

        ring = ImageChops.subtract(part.filter(ImageFilter.MaxFilter(k)), part.filter(ImageFilter.MinFilter(k)))
    return ring, box[:2]


def _draw_areas(out: Image.Image, notes: TemplateNotes, edge: int) -> Image.Image:
    """Every area outlined in its colour (out of bounds also lightly hatched) and labelled A1, A2, ... inside it."""
    from PIL import ImageChops

    W, H = out.size
    for a in notes.areas:
        m = area_mask(a, (W, H))
        if not m.getbbox():
            continue
        colour = AREA_KINDS.get(a.kind, AREA_KINDS["note"])[0]
        if a.kind == "out":
            hatch = Image.new("L", (W, H), 0)
            hd = ImageDraw.Draw(hatch)
            step = max(12, int(0.012 * max(W, H)))
            for x0 in range(-H, W, step):
                hd.line([(x0, H), (x0 + H, 0)], fill=110, width=max(1, edge // 2))
            out.paste(colour, (0, 0), ImageChops.multiply(hatch, m))
        ring, at = _outline_ring(m, edge)
        out.paste(colour, at, ring)
    d = ImageDraw.Draw(out)
    for i, a in enumerate(notes.areas):
        lab = area_label_layout(i, a, (W, H))
        if lab is None:
            continue
        colour = AREA_KINDS.get(a.kind, AREA_KINDS["note"])[0]
        l, t, r, b = lab.box
        d.rectangle([round(l), round(t), round(r), round(b)], fill=colour, outline=(0, 0, 0),
                    width=max(1, round(edge * lab.scale)))
        f = _font(lab.px)
        for line, y in zip(lab.lines, lab.baselines):
            d.text(((l + r) / 2, y), line, font=f, fill=(0, 0, 0), anchor="ms")
    return out


# ----------------------------------------------------------------------------------------------
# Prompt text
# ----------------------------------------------------------------------------------------------

NOTES_HEADER = "USER GUIDE MARKS ON IMAGE 1"


def _where(cx: float, cy: float) -> str:
    v = "top" if cy < 0.34 else "bottom" if cy > 0.66 else "middle"
    hz = "left" if cx < 0.34 else "right" if cx > 0.66 else "centre"
    return "centre" if (v, hz) == ("middle", "centre") else f"{v}-{hz}"


def _direction(angle: float) -> str:
    """Where 'up on the car' points on the sheet, in words."""
    names = ["up", "up and to the right", "to the right", "down and to the right", "down", "down and to the left",
             "to the left", "up and to the left"]
    return names[int(round((angle % 360) / 45.0)) % 8]


def describe_for_prompt(notes: Optional[TemplateNotes], content_box=(0.0, 0.0, 1.0, 1.0),
                        image_no: int = 1) -> str:
    """
    Explains the marks drawn on Image 1 (draw_marks) and repeats the note texts, as guidance only: the model must
    not reproduce the marks, or their text, in the livery.
    """
    if notes is None or notes.is_empty():
        return ""
    l0, t0, r0, b0 = content_box
    sx, sy = r0 - l0, b0 - t0

    def at(p: Point) -> str:
        x, y = l0 + p[0] * sx, t0 + p[1] * sy
        return f"{_where(x, y)} of the sheet, x {100 * x:.0f}%, y {100 * y:.0f}%"

    img = f"Image {image_no}"
    lines = [
        f"{NOTES_HEADER} (guidance for you - NOT part of the design):",
        f"The user drew the marks below on {img} to explain the template. They are instructions, not artwork. Use "
        f"them to understand the car, then paint every panel as if the marks were not there: the returned image must "
        f"not contain any arrow, note box, area outline, hatching, A1/A2 label, the word UP, or any of the note text, "
        f"anywhere. Paint the panel's design "
        f"straight through the area the marks cover.",
    ]
    if notes.arrows:
        lines.append(
            "- Magenta arrows labelled UP show which way is up on the real car for the panel each one sits on. On "
            "that panel, paint numbers, text and logos upright in the arrow's direction (their tops towards the "
            "arrowhead) so they read correctly on the car, and lay the design out the same way:")
        for a in notes.arrows:
            lines.append(f"  - arrow at the {at(a.pos)}: up on the car is {_direction(a.angle)} on the sheet.")
    tn = notes.text_notes()
    if tn:
        lines.append(
            "- Yellow numbered boxes are the user's notes about the area where they sit. Follow them. The same notes, "
            "word for word, so you can read them reliably:")
        for i, n in enumerate(tn):
            text = " ".join(n.text.split())
            lines.append(f"  {i + 1}. (box at the {at(n.pos)}) \"{text}\"")
    if notes.areas:
        lines.append(
            "- Coloured outlines labelled A1, A2, ... mark areas of the sheet; the outline shows exactly where each "
            "area starts and stops. Cyan = the area's note applies inside the outline. Red, hatched, OUT OF BOUNDS = "
            "keep painting the livery's base colours, stripes and pattern straight through it, but place NO "
            "important elements there: no logos, sponsor names, race numbers, text, badges or feature graphics, "
            "not even partly overlapping the outline. Put those elsewhere on the panel.")
        for i, a in enumerate(notes.areas):
            l, t, r, b = a.bbox()
            kind = "OUT OF BOUNDS" if a.kind == "out" else "note area"
            text = " ".join(a.text.split())
            lines.append(f"  A{i + 1}. {kind}, centred at the {at(((l + r) / 2, (t + b) / 2))}, about "
                         f"{100 * (r - l) * sx:.0f}% x {100 * (b - t) * sy:.0f}% of the sheet"
                         + (f": \"{text}\"" if text else ""))
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
# Orientation pass
# ----------------------------------------------------------------------------------------------

def arrow_panel_rotations(notes: Optional[TemplateNotes], analysis) -> Dict[int, int]:
    """{panel_index: clockwise rotation 0/90/180/270} for every panel with an up arrow on it (the first arrow on a
    panel wins). 0 = the user says the panel is upright on the sheet."""
    out: Dict[int, int] = {}
    if notes is None or analysis is None or analysis.labels is None:
        return out
    for a in notes.arrows:
        idx = panel_index_at(analysis, a.pos)
        if idx >= 0 and idx not in out:
            out[idx] = a.rotation90()
    return out


def panel_index_at(analysis, point: Point) -> int:
    """Index into analysis.panels at a fractional point, -1 if none (searches a few px around the point)."""
    if analysis is None or analysis.labels is None:
        return -1
    h, w = analysis.labels.shape
    x = int(np.clip(point[0] * w, 0, w - 1))
    y = int(np.clip(point[1] * h, 0, h - 1))
    pid = int(analysis.labels[y, x])
    if not pid:
        r = max(2, w // 200)
        win = analysis.labels[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
        nz = win[win > 0]
        pid = int(np.bincount(nz).argmax()) if nz.size else 0
    return analysis.panel_ids.index(pid) if pid and pid in analysis.panel_ids else -1
