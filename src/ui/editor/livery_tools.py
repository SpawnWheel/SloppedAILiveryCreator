"""
Livery-specific tools for the Paint Editor:
  * pattern / stripe fills  - carbon fibre, twin racing stripes, centre stripe, repeating stripes, chequered,
                              hexagons, dots (generated in numpy, filled into the selection on a new layer)
  * logo clean-up           - remove a logo's background colour, recolour it to one colour, add an outline,
                              mirrored duplicate for the other side of the car
  * colour -> chrome        - split a livery: one colour (e.g. the white an AI painted) becomes a chrome layer
                              underneath, everything else a sticker on top
  * Guides panel            - step-by-step walkthroughs with "Do it" buttons that run the matching tool

The numpy functions work on (H, W, 4) uint8 RGBA arrays with straight (not premultiplied) alpha.
"""

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

RGB = Tuple[int, int, int]

# ----------------------------------------------------------------------------------------------
# Patterns
# ----------------------------------------------------------------------------------------------

PATTERNS = ["Twin racing stripes", "Centre stripe", "Stripes (repeating)", "Carbon fibre", "Chequered",
            "Hexagons", "Dots"]

PATTERN_HELP = {
    "Carbon fibre": "2x2 twill weave. Dark colour + a slightly lighter one (e.g. #1a1a1a / #3a3a3a).",
    "Twin racing stripes": "Two parallel stripes either side of the centre of the selection - classic bonnet / "
                           "roof stripes. Width = each stripe, Gap = space between them.",
    "Centre stripe": "One stripe through the centre of the selection. Width = stripe width.",
    "Stripes (repeating)": "Repeating bands. Width = band, Gap = space between bands.",
    "Chequered": "Chequered flag squares. Scale = square size.",
    "Hexagons": "Honeycomb lines. Scale = hexagon size, Width = line thickness.",
    "Dots": "Polka dots. Scale = spacing, Width = dot diameter.",
}

# which settings each pattern uses: (scale, width, gap)
PATTERN_FIELDS = {
    "Carbon fibre": (True, False, False),
    "Twin racing stripes": (False, True, True),
    "Centre stripe": (False, True, False),
    "Stripes (repeating)": (False, True, True),
    "Chequered": (True, False, False),
    "Hexagons": (True, True, False),
    "Dots": (True, True, False),
}

# starting values per pattern (px on a 4096 sheet)
PATTERN_DEFAULTS = {
    "Carbon fibre": {"scale": 12},
    "Twin racing stripes": {"width": 160, "gap": 60},
    "Centre stripe": {"width": 260},
    "Stripes (repeating)": {"width": 60, "gap": 60},
    "Chequered": {"scale": 64},
    "Hexagons": {"scale": 48, "width": 6},
    "Dots": {"scale": 48, "width": 24},
}

# second colour transparent by default (overlays on the paint underneath)
PATTERN_OVERLAY_DEFAULT = {"Twin racing stripes", "Centre stripe", "Stripes (repeating)", "Hexagons", "Dots"}


def make_pattern(kind: str, w: int, h: int, c1: RGB, c2: RGB, *, scale: float = 24.0, angle: float = 0.0,
                 width: float = 60.0, gap: float = 40.0, transparent_bg: bool = False,
                 centre: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """(h, w, 4) uint8 RGBA. c1 = pattern colour, c2 = background colour (transparent when transparent_bg)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = centre if centre is not None else (w / 2.0, h / 2.0)
    a = np.deg2rad(angle)
    ca, sa = np.float32(np.cos(a)), np.float32(np.sin(a))
    dx, dy = xx - cx, yy - cy
    u = dx * ca + dy * sa          # across the stripes
    v = -dx * sa + dy * ca         # along the stripes
    s = max(2.0, float(scale))

    t = np.zeros((h, w), np.float32)          # 0 = background colour, 1 = pattern colour
    if kind == "Carbon fibre":
        i = np.floor(u / s)
        j = np.floor(v / s)
        fu = (u / s) - i
        fv = (v / s) - j
        horizontal = ((i + j) % 4) < 2                      # 2x2 twill: tows alternate along the diagonal
        across = np.where(horizontal, fv, fu)               # position across the tow
        sheen = 0.5 + 0.5 * np.cos((across - 0.5) * np.pi * 2)   # bright in the middle of each tow
        t = np.where(horizontal, 0.35 + 0.65 * sheen, 0.15 + 0.45 * sheen)
        transparent_bg = False
    elif kind == "Twin racing stripes":
        d = np.abs(u)
        g = max(0.0, gap) / 2.0
        t = ((d >= g) & (d <= g + max(1.0, width))).astype(np.float32)
    elif kind == "Centre stripe":
        t = (np.abs(u) <= max(1.0, width) / 2.0).astype(np.float32)
    elif kind == "Stripes (repeating)":
        period = max(2.0, width + gap)
        t = (np.mod(u, period) < max(1.0, width)).astype(np.float32)
    elif kind == "Chequered":
        t = ((np.floor(u / s) + np.floor(v / s)) % 2 == 0).astype(np.float32)
    elif kind == "Hexagons":
        sq3 = np.float32(np.sqrt(3.0))
        sx, sy = sq3 * s, 3.0 * s

        def offset(ox, oy):
            px = np.mod(u - ox + sx / 2, sx) - sx / 2
            py = np.mod(v - oy + sy / 2, sy) - sy / 2
            return px, py

        ax, ay = offset(0.0, 0.0)
        bx, by = offset(sx / 2, sy / 2)
        use_a = (ax * ax + ay * ay) <= (bx * bx + by * by)
        px, py = np.where(use_a, ax, bx), np.where(use_a, ay, by)
        hd = np.maximum(np.abs(py), np.abs(px) * sq3 / 2 + np.abs(py) / 2)   # pointy-top hexagon "radius"
        lw = min(max(1.0, width), s * 0.6)              # a line wider than the cell would fill it solid
        t = (hd >= s - lw / 2).astype(np.float32)
    elif kind == "Dots":
        px = np.mod(u + s / 2, s) - s / 2
        py = np.mod(v + s / 2, s) - s / 2
        r = min(max(1.0, width), s * 0.95) / 2.0
        t = np.clip(r + 0.5 - np.sqrt(px * px + py * py), 0, 1)      # 1 px soft edge

    c1a = np.array(c1, np.float32)
    c2a = np.array(c2, np.float32)
    out = np.empty((h, w, 4), np.uint8)
    if transparent_bg:
        out[..., :3] = c1a.astype(np.uint8)
        out[..., 3] = np.clip(t * 255.0, 0, 255).astype(np.uint8)
    else:
        out[..., :3] = np.clip(c2a + (c1a - c2a) * t[..., None], 0, 255).astype(np.uint8)
        out[..., 3] = 255
    return out


# ----------------------------------------------------------------------------------------------
# Logo clean-up
# ----------------------------------------------------------------------------------------------

def border_colour(rgba: np.ndarray) -> RGB:
    """Median colour of the opaque border pixels - a logo's background (usually white)."""
    b = np.concatenate([rgba[0], rgba[-1], rgba[:, 0], rgba[:, -1]])
    b = b[b[:, 3] > 128] if (b[:, 3] > 128).any() else b
    return tuple(int(c) for c in np.median(b[:, :3], axis=0))


def remove_background(rgba: np.ndarray, colour: Optional[RGB] = None, tolerance: int = 40, softness: int = 24,
                      connected_only: bool = True) -> np.ndarray:
    """
    Makes the background colour transparent (soft edge). colour None = the border colour.
    connected_only: only background touching the image edge goes - white letters inside the logo stay.
    """
    out = rgba.copy()
    col = np.array(colour if colour is not None else border_colour(rgba), np.int16)
    dist = np.abs(out[..., :3].astype(np.int16) - col).max(axis=2).astype(np.float32)
    keep = np.clip((dist - tolerance) / max(1.0, float(softness)), 0, 1)     # 0 = background, 1 = logo
    if connected_only and cv2 is not None:
        bg = (dist <= tolerance + softness).astype(np.uint8)
        n, labels = cv2.connectedComponents(bg, connectivity=4)
        edge = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]).tolist()))
        edge.discard(0)
        if edge:
            touching = np.isin(labels, list(edge))
            keep = np.where(touching, keep, 1.0)
        else:
            keep = np.ones_like(keep)
    out[..., 3] = (out[..., 3].astype(np.float32) * keep).astype(np.uint8)
    return out


def recolour(rgba: np.ndarray, colour: RGB) -> np.ndarray:
    """One flat colour, transparency kept - e.g. an all-white sponsor logo for a dark car."""
    out = rgba.copy()
    out[..., :3] = np.array(colour, np.uint8)
    return out


def add_outline(rgba: np.ndarray, width: int, colour: RGB) -> np.ndarray:
    """Outline / stroke around the opaque shape. The result is `width` px bigger on every side."""
    width = max(1, int(round(width)))
    pad = width + 2
    h, w = rgba.shape[:2]
    big = np.zeros((h + 2 * pad, w + 2 * pad, 4), np.uint8)
    big[pad:pad + h, pad:pad + w] = rgba
    alpha = big[..., 3]
    if cv2 is not None:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
        grown = cv2.dilate(alpha, k)
    else:  # pragma: no cover - slow fallback
        from PIL import Image, ImageFilter
        img = Image.fromarray(alpha, "L")
        for _ in range(width):
            img = img.filter(ImageFilter.MaxFilter(3))
        grown = np.asarray(img)
    a_top = big[..., 3:4].astype(np.float32) / 255.0
    out = np.empty_like(big)
    out[..., :3] = (big[..., :3].astype(np.float32) * a_top + np.array(colour, np.float32) * (1 - a_top)).astype(np.uint8)
    out[..., 3] = np.maximum(grown, big[..., 3])
    return out


def split_colour(rgba: np.ndarray, colour: RGB, tolerance: int = 40, softness: int = 30) -> Tuple[np.ndarray, np.ndarray]:
    """
    Separates one colour from a livery. Returns (sticker_rgba, key_mask):
      sticker_rgba  the livery with that colour made transparent (soft edge) - goes on top as a sticker
      key_mask      uint8 0..255, how much each pixel was that colour - where the chrome shows through
    Unlike remove_background this takes the colour everywhere (white letters inside a logo included).
    """
    col = np.array(colour, np.int16)
    dist = np.abs(rgba[..., :3].astype(np.int16) - col).max(axis=2).astype(np.float32)
    keep = np.clip((dist - tolerance) / max(1.0, float(softness)), 0, 1)       # 1 = stays a sticker
    a = rgba[..., 3].astype(np.float32) / 255.0
    sticker = rgba.copy()
    sticker[..., 3] = np.clip(rgba[..., 3].astype(np.float32) * keep, 0, 255).astype(np.uint8)
    key = np.clip((1.0 - keep) * a * 255.0, 0, 255).astype(np.uint8)
    return sticker, key


# Weathered chrome: pale, greyish marks on the chrome colour (scuffs, chips, wear an AI paints on a white car) are
# within this distance of the key colour and at most this colourful. Rust (orange / brown) and grime (dark) are not.
WEAR_RANGE = 130
WEAR_MAX_SAT = 45
TARNISH = 1.5      # how much darker a scuff's chrome gets, relative to how much darker than the key colour it is
TARNISH_FLOOR = 0.3


def split_colour_weathered(rgba: np.ndarray, colour: RGB, tolerance: int = 40, softness: int = 30,
                           wear_range: int = WEAR_RANGE, tarnish: float = TARNISH
                           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    split_colour for weathered chrome. Returns (sticker_rgba, key_mask, shade):
      pale neutral marks (within `wear_range` of the colour, low saturation) become chrome too instead of staying
      as opaque paint - on mirror chrome, pale paint reads as white plaster flakes, not wear (ginetta_g40_cup,
      2026-12-21). Rust and dark grime stay as sticker paint.
      shade  float32 0..1 per pixel: multiply the chrome tint by it. 1 on the clean colour, lower the darker a
             mark is than the colour - the game makes darker chrome-layer colour darker chrome (SPEC), so the
             scuffs show as tarnished, duller patches in the chrome.
    """
    rgb = rgba[..., :3].astype(np.int16)
    col = np.array(colour, np.int16)
    soft = max(1.0, float(softness))
    dist = np.abs(rgb - col).max(axis=2).astype(np.float32)
    sat = (rgb.max(axis=2) - rgb.min(axis=2)).astype(np.float32)
    keep = np.clip((dist - tolerance) / soft, 0, 1)
    colourful = np.clip((sat - WEAR_MAX_SAT) / 15.0, 0, 1)                  # 1 = rust / paint colour, stays
    keep_wear = np.maximum(np.clip((dist - wear_range) / soft, 0, 1), colourful)
    keep = np.minimum(keep, keep_wear)
    a = rgba[..., 3].astype(np.float32) / 255.0
    sticker = rgba.copy()
    sticker[..., 3] = np.clip(rgba[..., 3].astype(np.float32) * keep, 0, 255).astype(np.uint8)
    key = np.clip((1.0 - keep) * a * 255.0, 0, 255).astype(np.uint8)
    ratio = rgb.mean(axis=2).astype(np.float32) / max(1.0, float(col.mean()))
    shade = np.clip(1.0 - tarnish * (1.0 - np.minimum(ratio, 1.0)), TARNISH_FLOOR, 1.0)
    # only where the chrome shows: under the sticker (letters, logos) the chrome stays clean, so erasing a logo
    # later doesn't uncover a dark "ghost" of it in the chrome
    shade = (1.0 - (1.0 - shade) * (key.astype(np.float32) / 255.0)).astype(np.float32)
    return sticker, key, shade


def pale_marks_share(rgba: np.ndarray, colour: RGB, tolerance: int, softness: int) -> float:
    """Share of the sheet (0..1) that plain split_colour leaves as pale neutral paint - weathering that would show
    as white flakes on the chrome. Used to suggest the Weathered option."""
    rgb = rgba[..., :3].astype(np.int16)
    dist = np.abs(rgb - np.array(colour, np.int16)).max(axis=2)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    pale = (dist > tolerance + softness) & (dist <= WEAR_RANGE) & (sat <= WEAR_MAX_SAT) & (rgba[..., 3] > 127)
    return float(pale.mean())


# ----------------------------------------------------------------------------------------------
# Pattern dialog
# ----------------------------------------------------------------------------------------------

class _ColourButton(QPushButton):
    changed = Signal()

    def __init__(self, colour: QColor, parent=None):
        super().__init__(parent)
        self.colour = QColor(colour)
        self.setFixedWidth(70)
        self.clicked.connect(self._pick)
        self._paint()

    def _paint(self):
        self.setText(self.colour.name().upper())
        fg = "#000" if self.colour.lightness() > 140 else "#fff"
        self.setStyleSheet(f"QPushButton {{ background: {self.colour.name()}; color: {fg}; border: 1px solid #555; }}")

    def _pick(self):
        c = QColorDialog.getColor(self.colour, self, "Pick colour")
        if c.isValid():
            self.colour = c
            self._paint()
            self.changed.emit()


class PatternDialog(QDialog):
    """Pick a pattern / stripe style, colours and size, with a live preview."""

    def __init__(self, c1: QColor, c2: QColor, area_label: str, parent=None, stylesheet: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Pattern & Stripes")
        if stylesheet:
            self.setStyleSheet(stylesheet)
        v = QVBoxLayout(self)
        intro = QLabel(f"Fills <b>{area_label}</b> on a new layer, so you can move, recolour or delete it later.")
        intro.setWordWrap(True)
        v.addWidget(intro)

        f = QFormLayout()
        self.combo = QComboBox()
        self.combo.addItems(PATTERNS)
        f.addRow("Pattern:", self.combo)
        cols = QHBoxLayout()
        self._user_colours = (QColor(c1), QColor(c2))
        self.b1 = _ColourButton(c1)
        self.b2 = _ColourButton(c2)
        cols.addWidget(self.b1)
        cols.addWidget(QLabel("on"))
        cols.addWidget(self.b2)
        self.chk_transparent = QCheckBox("transparent")
        self.chk_transparent.setToolTip("Leave the second colour see-through, so the pattern sits on top of your paint")
        cols.addWidget(self.chk_transparent)
        cols.addStretch()
        f.addRow("Colours:", cols)
        self.sp_scale = QSpinBox()
        self.sp_scale.setRange(4, 1000)
        self.sp_scale.setValue(28)
        self.sp_scale.setSuffix(" px")
        f.addRow("Scale:", self.sp_scale)
        self.sp_width = QSpinBox()
        self.sp_width.setRange(1, 4000)
        self.sp_width.setValue(120)
        self.sp_width.setSuffix(" px")
        f.addRow("Width:", self.sp_width)
        self.sp_gap = QSpinBox()
        self.sp_gap.setRange(0, 4000)
        self.sp_gap.setValue(60)
        self.sp_gap.setSuffix(" px")
        f.addRow("Gap:", self.sp_gap)
        self.sp_angle = QDoubleSpinBox()
        self.sp_angle.setRange(-180, 180)
        self.sp_angle.setDecimals(1)
        self.sp_angle.setSuffix("°")
        self.sp_angle.setToolTip("0° = vertical stripes, 90° = horizontal. Match the direction of the panel on the "
                                 "template (many panels are rotated on the sheet).")
        f.addRow("Angle:", self.sp_angle)
        v.addLayout(f)

        self.lbl_help = QLabel("")
        self.lbl_help.setWordWrap(True)
        self.lbl_help.setStyleSheet("color: #9aa0aa;")
        v.addWidget(self.lbl_help)
        self.preview = QLabel()
        self.preview.setFixedSize(320, 180)
        self.preview.setStyleSheet("border: 1px solid #444;")
        v.addWidget(self.preview, 0, Qt.AlignmentFlag.AlignHCenter)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Fill")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

        for wdg in (self.sp_scale, self.sp_width, self.sp_gap, self.sp_angle):
            wdg.valueChanged.connect(self._update)
        self.chk_transparent.toggled.connect(self._update)
        self.b1.changed.connect(self._update)
        self.b2.changed.connect(self._update)
        self.combo.currentTextChanged.connect(self._kind_changed)
        self._kind_changed(self.combo.currentText())

    def _kind_changed(self, kind: str):
        use_scale, use_width, use_gap = PATTERN_FIELDS[kind]
        self.sp_scale.setEnabled(use_scale)
        self.sp_width.setEnabled(use_width)
        self.sp_gap.setEnabled(use_gap)
        self.chk_transparent.blockSignals(True)
        self.chk_transparent.setChecked(kind in PATTERN_OVERLAY_DEFAULT)
        self.chk_transparent.setEnabled(kind != "Carbon fibre")
        self.chk_transparent.blockSignals(False)
        carbon = (QColor("#3c3c3c"), QColor("#141414"))
        if kind == "Carbon fibre":
            self.b1.colour, self.b2.colour = QColor(carbon[0]), QColor(carbon[1])
        elif (self.b1.colour, self.b2.colour) == carbon:      # leaving carbon: give the user's colours back
            self.b1.colour, self.b2.colour = QColor(self._user_colours[0]), QColor(self._user_colours[1])
        self.b1._paint()
        self.b2._paint()
        defaults = PATTERN_DEFAULTS.get(kind, {})
        for wdg, key in ((self.sp_scale, "scale"), (self.sp_width, "width"), (self.sp_gap, "gap")):
            if key in defaults:
                wdg.blockSignals(True)
                wdg.setValue(defaults[key])
                wdg.blockSignals(False)
        self.lbl_help.setText(PATTERN_HELP[kind])
        self._update()

    def params(self) -> Dict:
        return dict(kind=self.combo.currentText(), c1=self.b1.colour.getRgb()[:3], c2=self.b2.colour.getRgb()[:3],
                    scale=self.sp_scale.value(), width=self.sp_width.value(), gap=self.sp_gap.value(),
                    angle=self.sp_angle.value(), transparent_bg=self.chk_transparent.isChecked())

    def _update(self, *_):
        from src.ui.qt_image import numpy_rgba_to_qimage

        p = self.params()
        k = 0.25  # preview is a quarter-scale crop
        arr = make_pattern(p["kind"], 320, 180, p["c1"], p["c2"], scale=p["scale"] * k * 2, angle=p["angle"],
                           width=p["width"] * k, gap=p["gap"] * k, transparent_bg=p["transparent_bg"])
        if p["transparent_bg"]:  # show transparency over a grey checker
            chk = make_pattern("Chequered", 320, 180, (90, 90, 90), (60, 60, 60), scale=8)
            a = arr[..., 3:4].astype(np.float32) / 255.0
            arr = np.dstack([(arr[..., :3] * a + chk[..., :3] * (1 - a)).astype(np.uint8), np.full((180, 320), 255, np.uint8)])
        self.preview.setPixmap(QPixmap.fromImage(numpy_rgba_to_qimage(arr)))


class ColourChromeDialog(QDialog):
    """Pick the colour that turns chrome (default white), tolerance and the chrome tint, with a live preview."""

    def __init__(self, source: np.ndarray, layer_name: str, foreground: QColor, parent=None, stylesheet: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Make Colour Chrome")
        if stylesheet:
            self.setStyleSheet(stylesheet)
        h, w = source.shape[:2]
        k = max(1, int(max(h, w) / 360))
        self._small = np.ascontiguousarray(source[::k, ::k])
        self._fg = QColor(foreground)

        v = QVBoxLayout(self)
        intro = QLabel(
            f"Splits <b>{layer_name}</b>: every part in the chosen colour becomes <b>chrome</b> (a Chrome layer "
            "underneath, in BASE PAINT), everything else becomes a <b>sticker</b> on top. Tip: ask the AI for "
            "\"white where the chrome goes\" in your description.")
        intro.setWordWrap(True)
        v.addWidget(intro)

        f = QFormLayout()
        row = QHBoxLayout()
        self.b_key = _ColourButton(QColor(255, 255, 255))
        self.b_key.setToolTip("The colour that becomes chrome")
        row.addWidget(self.b_key)
        b_fg = QPushButton("Use foreground")
        b_fg.setToolTip("Use the colour currently picked in the Colour panel (e.g. with the eyedropper)")
        b_fg.clicked.connect(self._use_fg)
        row.addWidget(b_fg)
        row.addStretch()
        f.addRow("Colour to chrome:", row)
        self.sp_tol = QSpinBox()
        self.sp_tol.setRange(0, 200)
        self.sp_tol.setValue(40)
        self.sp_tol.setToolTip("How close to the colour counts. Raise it if off-white bits stay as sticker, lower it "
                               "if light colours (pale grey, cream) wrongly turn chrome.")
        f.addRow("Tolerance:", self.sp_tol)
        self.sp_soft = QSpinBox()
        self.sp_soft.setRange(1, 120)
        self.sp_soft.setValue(30)
        self.sp_soft.setToolTip("Soft blend at the edges between chrome and sticker")
        f.addRow("Edge softness:", self.sp_soft)
        trow = QHBoxLayout()
        self.b_tint = _ColourButton(QColor(230, 230, 230))
        self.b_tint.setToolTip("Colour of the chrome layer: light grey / white = plain mirror chrome, a colour tints "
                               "it (purple, gold...). You can repaint the layer later.")
        trow.addWidget(self.b_tint)
        trow.addStretch()
        f.addRow("Chrome tint:", trow)
        self.chk_weathered = QCheckBox("Weathered chrome")
        self.chk_weathered.setToolTip("Pale scuffs and chips on the chrome become darker, tarnished chrome instead "
                                      "of white paint. Rust and dirt stay as they are.")
        # ticked by itself when the livery has pale scuffs that would otherwise show as white flakes in game
        p = self.params(weathered=False)
        self.chk_weathered.setChecked(pale_marks_share(self._small, p["colour"], p["tolerance"], p["softness"])
                                      > 0.003)
        f.addRow("", self.chk_weathered)
        v.addLayout(f)

        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setStyleSheet("border: 1px solid #444;")
        v.addWidget(self.preview)
        self.lbl_share = QLabel("")
        self.lbl_share.setStyleSheet("color: #9aa0aa;")
        v.addWidget(self.lbl_share)

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Make chrome")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        for wdg in (self.sp_tol, self.sp_soft):
            wdg.valueChanged.connect(self._update)
        self.b_key.changed.connect(self._update)
        self.b_tint.changed.connect(self._update)
        self.chk_weathered.toggled.connect(self._update)
        self._update()

    def _use_fg(self):
        self.b_key.colour = QColor(self._fg)
        self.b_key._paint()
        self._update()

    def params(self, weathered: Optional[bool] = None) -> Dict:
        if weathered is None:
            weathered = self.chk_weathered.isChecked()
        return dict(colour=self.b_key.colour.getRgb()[:3], tolerance=self.sp_tol.value(),
                    softness=self.sp_soft.value(), tint=self.b_tint.colour.getRgb()[:3], weathered=weathered)

    def _update(self, *_):
        from src.ui.qt_image import numpy_rgba_to_qimage

        p = self.params()
        if p["weathered"]:
            sticker, key, shade = split_colour_weathered(self._small, p["colour"], p["tolerance"], p["softness"])
        else:
            sticker, key = split_colour(self._small, p["colour"], p["tolerance"], p["softness"])
            shade = np.ones(key.shape, np.float32)
        h, w = key.shape
        # chrome areas drawn as a bright diagonal sheen in the tint colour, so they read as "chrome" in the preview
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        sheen = 0.55 + 0.45 * np.sin((xx + yy) / 9.0)
        tint = np.array(p["tint"], np.float32)
        chrome = np.clip(tint[None, None, :] * (0.55 + 0.45 * sheen[..., None]) + 40 * sheen[..., None], 0, 255)
        chrome *= shade[..., None]   # tarnished scuffs show darker
        a = sticker[..., 3:4].astype(np.float32) / 255.0
        rgb = sticker[..., :3].astype(np.float32) * a + chrome * (1 - a)
        out = np.dstack([rgb.astype(np.uint8), np.full((h, w), 255, np.uint8)])
        self.preview.setPixmap(QPixmap.fromImage(numpy_rgba_to_qimage(out)))
        share = float((key > 127).mean()) * 100
        self.lbl_share.setText(f"Chrome: about {share:.0f}% of the sheet (shown with a shiny stripe pattern).")


# ----------------------------------------------------------------------------------------------
# Guides
# ----------------------------------------------------------------------------------------------

# Each step: (title, explanation, action key or None). Action keys are run by PaintEditorWidget._guide_action.
GUIDES: List[Dict] = [
    {
        "title": "Paint your first livery",
        "intro": "From a blank canvas to an installed livery. Work top to bottom - tick steps off as you go.",
        "steps": [
            ("Load the car's template",
             "The template (wireframe) shows where every body panel sits on the texture. Without it you're painting "
             "blind. Load the PNG / PSD / DDS from your car's template pack.", "load_template"),
            ("Start a canvas",
             "New Blank Canvas (template shape, 4096 on the short side). Or use the current AI version as a starting point - it opens here "
             "automatically when you switch to this tab.", "new_canvas"),
            ("Base colour",
             "Pick a colour in the Colour panel, then Edit > Fill Selection (or the Paint Bucket, G) on the "
             "Background layer. That's the main body colour.", "tool:fill"),
            ("Select panels",
             "Panel Select (W): click a panel on the template. Shift+click adds more. Everything you paint or "
             "paste now stays inside those panels.", "tool:panel"),
            ("Shapes and stripes",
             "Use Livery > Pattern & Stripes for racing stripes, carbon fibre and chequers, or the Pen (Shift+P) "
             "for swooshes. Each goes on its own layer.", "pattern"),
            ("Race numbers",
             "Text (T): click where the number goes. Pick a bold font and add an outline in Properties. Do both "
             "sides and the bonnet / roof.", "tool:text"),
            ("Sponsor logos",
             "Paint > Place Image. Then Livery > Remove Logo Background for white-background JPGs, and Livery > "
             "Duplicate Mirrored for the other side of the car.", "place"),
            ("Apply and install",
             "Apply as New Version (Ctrl+Enter), then go to Install & Export and press Install. Check it in "
             "game and come back to adjust.", "apply"),
        ],
    },
    {
        "title": "Chrome livery",
        "intro": "In AMS2 chrome comes from a FRESNEL map (black = chrome) that the app writes for you from layer "
                 "finishes. The colour of a chrome layer tints the chrome.",
        "steps": [
            ("Make the body chrome",
             "In the Layers panel, right-click the bottom layer in BASE PAINT > Paint finish > Chrome (a CHR tag "
             "appears on its thumbnail).", "chrome_base"),
            ("Choose the chrome colour",
             "Fill that layer with light grey or white for plain mirror chrome, red for red chrome, gold for gold, "
             "dark grey for black chrome.", "tool:fill"),
            ("Chrome only in some places?",
             "Leave the base as Paint and pick Chrome Fill (C). Click an area of one colour, or set Area to 'Whole "
             "template panel' and click panels. Each click adds to a Chrome layer at the top of BASE PAINT.",
             "tool:chrome"),
            ("AI livery with chrome parts",
             "Ask the AI for white (or any plain colour) where the chrome should go. Open the version here, pick "
             "Chrome Fill (C) and click each part that should be chrome - white numbers or logos you don't click stay "
             "white. To turn ALL of one colour chrome at once, use Livery > Make Colour Chrome instead.",
             "tool:chrome"),
            ("Logos and numbers stay normal",
             "Placed images and text go into STICKERS & DECALS at the top of the Layers panel: normal glossy vinyl, "
             "never chrome. Want a logo to be chrome too? Drag it below the BASE PAINT line.", "props"),
            ("Install on the Chrome base",
             "Install & Export: Base Livery 'Chrome' - AMS2 ignores chrome maps on every other base (the app offers "
             "to switch when you install). Restart AMS2 if it was running, then check it in game.", "apply"),
        ],
    },
    {
        "title": "Sponsor logos & numbers",
        "intro": "Clean, sharp decals that sit on the right panels.",
        "steps": [
            ("Select the panel first",
             "Panel Select (W) the door / bonnet. A logo placed now is clipped to that panel and can't spill "
             "over.", "tool:panel"),
            ("Place the logo",
             "Paint > Place Image (PNG with transparency is best, JPG works too).", "place"),
            ("Or let the AI make them",
             "✨ AI Edit (Ctrl+Shift+A) > Stickers makes transparent logos, numbers or names for the selected areas, "
             "each on its own layer.", None),
            ("Remove a white background",
             "Livery > Remove Logo Background makes the background colour transparent. Letters inside the logo "
             "are kept.", "remove_bg"),
            ("One-colour logo",
             "Livery > Recolour Layer turns the logo into the foreground colour - e.g. all white on a dark car.",
             "recolour"),
            ("Outline",
             "Livery > Add Outline puts a stroke around the logo so it reads on any background.", "outline"),
            ("Other side of the car",
             "Livery > Duplicate Mirrored makes a flipped copy. Drag it onto the matching panel on the other "
             "side (text must read correctly - flip again if needed).", "mirror"),
        ],
    },
    {
        "title": "Metallic or matte finish",
        "intro": "Matte and metallic come from the Base Livery (Install & Export tab), not from colours.",
        "steps": [
            ("Pick the base",
             "Install & Export > Base Livery: 'Matte', or a '...Metallic' one (the metallic colour comes from that "
             "base - e.g. GreenMetallic gives green flake). The whole car gets the effect.", None),
            ("Keep logos glossy",
             "Logos and numbers in STICKERS & DECALS (top of the Layers panel) stay normal glossy vinyl on top of "
             "matte / metallic paint.", "props"),
            ("Only some panels matte / metallic?",
             "Keep the Default base, put those areas on their own layer and set its Finish to Matte or Metallic. "
             "Matte only shows fully on the Matte base.", "new_layer"),
        ],
    },
]


class GuidePanel(QWidget):
    """Step-by-step walkthroughs. Emits actionRequested(key) for the 'Do it' button."""

    actionRequested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)
        self.combo = QComboBox()
        for g in GUIDES:
            self.combo.addItem(g["title"])
        v.addWidget(self.combo)
        self.lbl_intro = QLabel("")
        self.lbl_intro.setWordWrap(True)
        self.lbl_intro.setStyleSheet("color: #9aa0aa; font-size: 11px;")
        v.addWidget(self.lbl_intro)
        self.list = QListWidget()
        self.list.setMinimumHeight(120)
        v.addWidget(self.list, 1)
        self.lbl_step = QLabel("")
        self.lbl_step.setWordWrap(True)
        self.lbl_step.setStyleSheet("background: #232427; border: 1px solid #3a3d42; border-radius: 4px; padding: 6px;")
        self.lbl_step.setMinimumHeight(70)
        v.addWidget(self.lbl_step)
        row = QHBoxLayout()
        self.btn_back = QPushButton("◀ Back")
        self.btn_do = QPushButton("Do it")
        self.btn_do.setStyleSheet("QPushButton { background: #0b6bcb; color: white; font-weight: bold; }"
                                  "QPushButton:disabled { background: #2c2e32; color: #5d6168; }")
        self.btn_next = QPushButton("Next ▶")
        row.addWidget(self.btn_back)
        row.addWidget(self.btn_do, 1)
        row.addWidget(self.btn_next)
        v.addLayout(row)

        self.combo.currentIndexChanged.connect(self._load_guide)
        self.list.currentRowChanged.connect(self._show_step)
        self.btn_back.clicked.connect(lambda: self.list.setCurrentRow(max(0, self.list.currentRow() - 1)))
        self.btn_next.clicked.connect(self._next)
        self.btn_do.clicked.connect(self._do)
        self._load_guide(0)

    def guide(self) -> Dict:
        return GUIDES[self.combo.currentIndex()]

    def show_guide(self, title: str) -> None:
        for i, g in enumerate(GUIDES):
            if g["title"] == title:
                self.combo.setCurrentIndex(i)

    def _load_guide(self, idx: int) -> None:
        g = GUIDES[idx]
        self.lbl_intro.setText(g["intro"])
        self.list.clear()
        for n, (title, _text, _act) in enumerate(g["steps"], 1):
            it = QListWidgetItem(f"{n}. {title}")
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Unchecked)
            self.list.addItem(it)
        self.list.setCurrentRow(0)

    def _show_step(self, row: int) -> None:
        steps = self.guide()["steps"]
        if not 0 <= row < len(steps):
            self.lbl_step.setText("")
            self.btn_do.setEnabled(False)
            return
        title, text, act = steps[row]
        self.lbl_step.setText(f"<b>{title}</b><br>{text}")
        self.btn_do.setEnabled(act is not None)
        self.btn_back.setEnabled(row > 0)
        self.btn_next.setText("Next ▶" if row < len(steps) - 1 else "Done ✓")

    def _next(self) -> None:
        row = self.list.currentRow()
        it = self.list.item(row)
        if it is not None:
            it.setCheckState(Qt.CheckState.Checked)
        if row < self.list.count() - 1:
            self.list.setCurrentRow(row + 1)

    def _do(self) -> None:
        row = self.list.currentRow()
        steps = self.guide()["steps"]
        if 0 <= row < len(steps) and steps[row][2]:
            self.actionRequested.emit(steps[row][2])
