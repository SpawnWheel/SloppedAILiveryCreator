"""
Wheels / Rims tab.

How wheels work in AMS2
-----------------------
A livery override only replaces the textures you list in the car XML. Anything you *don't* list
comes from the BASELIVERY you picked - that's why, until now, your cars always had the stock rims.

Most cars expose these wheel textures in their <car>_dist.xml:
    WHEELDIFF      rim_diff       the rim colour texture            1024 x 1024
    WHEELBLURDIFF  rim_blur_diff  the rim when it spins fast (blur)  1024 x 1024
To repaint rims you need the rim texture from the car's template pack. The AI paints it (or you pick a colour), and
the spinning rim is made from the result by turning it - no AI needed for that. See src/core/rims.py.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from src.core import rims
from src.core.car_profile import CarProfile
from src.core.image_processor import ImageProcessor
from src.utils.constants import IMAGE_OPEN_FILTER, TEXTURE_SPECS, WHEEL_TEXTURE_NAMES
from src.ui.qt_image import pil_to_qpixmap

HOW_IT_WORKS = (
    "<b>Tyre:</b> load the car's tyre texture (e.g. <i>COMMON_TIRE_DIFF</i>), select its card, and let the AI add "
    "sidewall lettering (Nano Banana 3).<br>"
    "<b>Custom rims:</b> load the rim texture from your car's template pack (PSD, DDS or PNG, named like "
    "<i>wheel_diff</i> or <i>rim_diff</i>), then let the AI paint it or pick a colour. The spinning rim is made from it "
    "automatically. Loading the template's blur texture as well is optional: it makes the blur match the car's own.<br>"
    "<b>No custom rims:</b> leave this tab empty. The rims then come from the <b>Base Livery</b> chosen in "
    "<b>Install &amp; Export</b>."
)
RIM, BLUR, TYRE = WHEEL_TEXTURE_NAMES
NOUN = {RIM: "rim", BLUR: "rim", TYRE: "tyre"}


class WheelWorker(QThread):
    finished_ok = Signal(object)  # the painted layer
    failed = Signal(str)

    def __init__(self, job: Callable[[], Image.Image]):
        super().__init__()
        self.job = job

    def run(self):
        try:
            self.finished_ok.emit(self.job())
        except Exception as e:
            self.failed.emit(str(e))


def _on_checker(img: Image.Image, size: int) -> QPixmap:
    """The texture on a checkerboard, so see-through spoke holes show."""
    thumb = img.convert("RGBA")
    thumb.thumbnail((size, size), Image.Resampling.LANCZOS)
    pm = QPixmap(thumb.width, thumb.height)
    p = QPainter(pm)
    for y in range(0, thumb.height, 10):
        for x in range(0, thumb.width, 10):
            p.fillRect(x, y, 10, 10, QColor("#5a6270" if (x + y) // 10 % 2 else "#4a515d"))
    p.drawPixmap(0, 0, pil_to_qpixmap(thumb))
    p.end()
    return pm


class WheelSlotCard(QFrame):
    selected = Signal(str)

    def __init__(self, slot: str, parent=None):
        super().__init__(parent)
        self.slot = slot
        self.template: Optional[Image.Image] = None
        self.result: Optional[Image.Image] = None
        self.note = ""          # shown instead of the standard status line
        self.setStyleSheet(
            "WheelSlotCard { background-color: #1a1c22; border: 1px solid #2e323b; border-radius: 8px; }"
        )
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(6)

        head = QHBoxLayout()
        self.radio = QRadioButton(TEXTURE_SPECS[slot]["label"])
        self.radio.setStyleSheet("color: #e0e4ec; font-weight: bold; font-size: 11px;")
        self.radio.toggled.connect(lambda on: on and self.selected.emit(self.slot))
        head.addWidget(self.radio)
        head.addStretch()
        code = QLabel(slot)
        code.setStyleSheet("color: #64b5f6; font-size: 10px; font-family: Consolas, monospace;")
        head.addWidget(code)
        v.addLayout(head)

        self.preview = QLabel(f"No {NOUN[slot]} texture loaded")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(200, 200)
        self.preview.setStyleSheet(
            "QLabel { background-color: #121418; border: 1px dashed #3c404b; border-radius: 6px;"
            " color: #606674; font-size: 11px; }"
        )
        v.addWidget(self.preview, 1)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #8c96a5; font-size: 10px;")
        v.addWidget(self.status)

        row = QHBoxLayout()
        self.btn_load = QPushButton("📂 Load texture…")
        self.btn_load.setToolTip({
            RIM: "Load the rim texture from your car's template pack (PNG / PSD / DDS).\n"
                 "Look for names like rim_diff / wheel_diff.",
            BLUR: "Optional: the blurred (spinning) rim texture from the template pack, usually named rim_blur_diff.\n"
                  "The spinning rim then gets exactly the car's own see-through pattern.",
            TYRE: "Load the tyre texture from your car's template pack, e.g. COMMON_TIRE_DIFF.psd or tire_diff.",
        }[slot])
        self.btn_reset = QPushButton("↺ Reset")
        self.btn_reset.setToolTip("Throw away edits and go back to the loaded texture")
        self.btn_clear = QPushButton("✕")
        self.btn_clear.setToolTip(f"Don't install this texture (use the base livery's {NOUN[slot]}s)")
        self.btn_clear.setFixedWidth(30)
        row.addWidget(self.btn_load, 1)
        row.addWidget(self.btn_reset)
        row.addWidget(self.btn_clear)
        v.addLayout(row)
        self.refresh()

    def current(self) -> Optional[Image.Image]:
        return self.result if self.result is not None else self.template

    def refresh(self) -> None:
        img = self.current()
        if img is None:
            self.preview.clear()
            self.preview.setText(f"No {NOUN[self.slot]} texture loaded")
            self.status.setText(f"Not installed - the Base Livery's stock {NOUN[self.slot]} is used.")
            self.btn_reset.setEnabled(False)
            self.btn_clear.setEnabled(False)
            return
        self.preview.setPixmap(_on_checker(img, 300))
        w, h = img.size
        if self.result is not None:
            self.status.setText(self.note or f"✅ Custom {NOUN[self.slot]} ready ({w}×{h}) - will be installed as "
                                f"{self.slot}.")
            self.status.setStyleSheet("color: #81c784; font-size: 10px;")
        else:
            self.status.setText(self.note or f"Template loaded ({w}×{h}). Paint it with AI or pick a colour - then it "
                                "gets installed.")
            self.status.setStyleSheet("color: #ffb74d; font-size: 10px;")
        self.btn_reset.setEnabled(self.result is not None and self.template is not None)
        self.btn_clear.setEnabled(True)


class WheelsPanel(QWidget):
    statusMessage = Signal(str)
    busyChanged = Signal(bool, str)
    paintEditorRequested = Signal(str)  # slot

    def __init__(self, ai_engine=None, body_provider: Optional[Callable[[], Optional[Image.Image]]] = None,
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.ai_engine = ai_engine
        self.body_provider = body_provider or (lambda: None)
        self._worker: Optional[WheelWorker] = None
        self._tint_color = QColor(255, 255, 255)
        self.profile: Optional[CarProfile] = None
        # The rim = template, painted in `_colour` (None = the template's own paint), under the AI design shown
        self._colour: Optional[Tuple[int, int, int]] = None
        self._designs: List[Image.Image] = []      # every AI result for this rim: each one cost money, keep them
        self._design = -1                           # the one shown, -1 = none
        self._manual: Optional[Image.Image] = None  # painted by hand: replaces all of the above
        self._installed = False                     # opened from an installed livery: its rims stay installed
        # The tyre: its template under the AI lettering shown
        self._tyre_designs: List[Image.Image] = []
        self._tyre_design = -1
        self._tyre_manual: Optional[Image.Image] = None
        self._tyre_installed = False
        self._build_ui()
        self._timer = QTimer(self)                  # sliders: rebuild once the hand rests
        self._timer.setSingleShot(True)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._rebuild)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; }")
        inner = QWidget()
        v = QVBoxLayout(inner)
        v.setContentsMargins(10, 10, 10, 10)
        v.setSpacing(8)

        info = QLabel(HOW_IT_WORKS)
        info.setWordWrap(True)
        info.setTextFormat(Qt.TextFormat.RichText)
        info.setStyleSheet(
            "QLabel { background-color: #17212e; border: 1px solid #234b73; border-radius: 6px;"
            " padding: 8px; color: #b9cbe0; font-size: 11px; }"
        )
        v.addWidget(info)

        self.lbl_car = QLabel("")
        self.lbl_car.setWordWrap(True)
        self.lbl_car.setStyleSheet("font-size: 11px;")
        v.addWidget(self.lbl_car)

        cards = QHBoxLayout()
        self.cards: Dict[str, WheelSlotCard] = {}
        self.slot_group = QButtonGroup(self)
        for slot in WHEEL_TEXTURE_NAMES:
            card = WheelSlotCard(slot)
            card.btn_load.clicked.connect(lambda _=False, s=slot: self._load_template(s))
            card.btn_reset.clicked.connect(lambda _=False, s=slot: self._reset(s))
            card.btn_clear.clicked.connect(lambda _=False, s=slot: self._clear(s))
            card.selected.connect(self._on_card_selected)
            self.slot_group.addButton(card.radio)
            self.cards[slot] = card
            cards.addWidget(card, 1)
        self.cards["WHEELDIFF"].radio.setChecked(True)
        v.addLayout(cards, 1)

        # Spin
        spin = QHBoxLayout()
        self.chk_spin = QCheckBox("Make the spinning rim from the rim (no AI)")
        self.chk_spin.setChecked(True)
        self.chk_spin.setToolTip("Turns the finished rim around its centre, so both always match.\n"
                                 "Switch it off to keep the blur texture you loaded or painted yourself.")
        self.chk_spin.setStyleSheet("color: #b0b8c6; font-size: 11px;")
        self.chk_spin.toggled.connect(self._on_spin_toggled)
        spin.addWidget(self.chk_spin)
        spin.addStretch()
        spin.addWidget(QLabel("Blur"))
        self.sl_spin = QSlider(Qt.Orientation.Horizontal)
        self.sl_spin.setRange(*rims.SPIN_RANGE)
        self.sl_spin.setValue(rims.DEFAULT_SPIN)
        self.sl_spin.setFixedWidth(160)
        self.sl_spin.setToolTip("How far the rim turns. Stock AMS2 rims use about 20° to 40°.")
        self.lbl_spin = QLabel(f"{rims.DEFAULT_SPIN}°")
        self.lbl_spin.setFixedWidth(30)
        self.sl_spin.valueChanged.connect(self._on_spin_moved)
        spin.addWidget(self.sl_spin)
        spin.addWidget(self.lbl_spin)
        v.addLayout(spin)

        box_style = ("QFrame { background-color: #1f2229; border: 1px solid #2e323b; border-radius: 6px; }"
                     "QLabel { border: none; } QRadioButton { border: none; color: #d0d4dc; font-size: 11px; }")

        # AI
        ai = QFrame()
        ai.setStyleSheet(box_style)
        al = QVBoxLayout(ai)
        al.setContentsMargins(8, 6, 8, 8)
        self.lbl_ai = QLabel("<b>✨ AI rim design</b>")
        self.lbl_ai.setStyleSheet("color: #d0d4dc; font-size: 11px;")
        al.addWidget(self.lbl_ai)
        self.ed_prompt = QPlainTextEdit()
        self.ed_prompt.setPlaceholderText(
            "Describe the rims, or leave empty to match the livery. E.g. 'pure white with a thin red stripe on the lip', "
            "'gold spokes, black lip', 'one blue spoke, small RCV lettering on the lip'")
        self.ed_prompt.setFixedHeight(58)
        self.ed_prompt.setStyleSheet("background-color: #181a20; border: 1px solid #3c404b; border-radius: 4px;"
                                     " padding: 4px; color: #fff; font-size: 11px;")
        al.addWidget(self.ed_prompt)
        mode = QHBoxLayout()
        self.rb_whole = QRadioButton("Whole rim")
        self.rb_whole.setToolTip("The AI picks and paints all colours.")
        self.rb_accents = QRadioButton("Accents on my colour")
        self.rb_accents.setToolTip("The AI only adds stripes, lettering or coloured spokes on a transparent layer.\n"
                                   "You can keep changing the rim colour under them without using AI again.")
        self.rb_whole.setChecked(True)
        self.mode_group = QButtonGroup(self)        # apart from the Rim / Blur selection above
        self.mode_group.addButton(self.rb_whole)
        self.mode_group.addButton(self.rb_accents)
        mode.addWidget(self.rb_whole)
        mode.addWidget(self.rb_accents)
        mode.addStretch()
        self.btn_prev = QPushButton("◀")
        self.btn_next = QPushButton("▶")
        self.lbl_design = QLabel("")
        self.lbl_design.setStyleSheet("color: #8c96a5; font-size: 11px;")
        for b, step in ((self.btn_prev, -1), (self.btn_next, 1)):
            b.setFixedWidth(30)
            b.clicked.connect(lambda _=False, k=step: self._step_design(k))
        self.btn_prev.setToolTip("Previous AI design. One step before design 1 is the texture without a design.")
        self.btn_next.setToolTip("Next AI design")
        mode.addWidget(self.btn_prev)
        mode.addWidget(self.lbl_design)
        mode.addWidget(self.btn_next)
        self.btn_ai = QPushButton("✨ Paint rim with AI")
        self.btn_ai.setStyleSheet(
            "QPushButton { background-color: #7b1fa2; color: white; font-weight: bold; border: none;"
            " border-radius: 5px; padding: 7px 14px; } QPushButton:hover { background-color: #8e24aa; }"
            " QPushButton:disabled { background: #252830; color: #555c68; }"
        )
        self.btn_ai.setToolTip("One Gemini request. The spinning rim is made from the result without AI.\n"
                               "Without an API key the rim just gets the livery's main colour.")
        self.btn_ai.clicked.connect(self._run_ai)
        mode.addWidget(self.btn_ai)
        al.addLayout(mode)
        v.addWidget(ai)

        # Colour
        tint = QFrame()
        tint.setStyleSheet(box_style)
        tl = QVBoxLayout(tint)
        tl.setContentsMargins(8, 6, 8, 8)
        t_head = QLabel("<b>🎨 Rim colour</b> &nbsp;<span style='color:#8c96a5'>(no AI - exactly the colour you pick, "
                        "with the rim's own grooves and bolts)</span>")
        t_head.setStyleSheet("color: #d0d4dc; font-size: 11px;")
        tl.addWidget(t_head)
        row = QHBoxLayout()
        self.btn_color = QPushButton()
        self.btn_color.setFixedSize(34, 26)
        self.btn_color.setToolTip("Pick any colour")
        self.btn_color.clicked.connect(self._pick_tint)
        row.addWidget(self.btn_color)
        self.palette_row = QHBoxLayout()
        self.palette_row.setSpacing(3)
        row.addLayout(self.palette_row)
        row.addStretch()
        row.addWidget(QLabel("Detail"))
        self.sl_detail = QSlider(Qt.Orientation.Horizontal)
        self.sl_detail.setRange(0, 200)
        self.sl_detail.setValue(100)
        self.sl_detail.setFixedWidth(140)
        self.sl_detail.setToolTip("How strongly the rim's grooves, bolts and shadows show. Left = flat paint.")
        self.sl_detail.valueChanged.connect(lambda _v: self._timer.start())
        row.addWidget(self.sl_detail)
        self.btn_tint = QPushButton("Apply colour")
        self.btn_tint.clicked.connect(self._apply_tint)
        row.addWidget(self.btn_tint)
        tl.addLayout(row)
        v.addWidget(tint)
        self._set_tint_color(self._tint_color)
        self.refresh_palette()

        hand = QHBoxLayout()
        hand.addStretch()
        self.btn_paint = QPushButton("🖌 Touch up by hand…")
        self.btn_paint.setToolTip("Opens the selected texture (Rim, Blur or Tyre) in the Paint Editor")
        self.btn_paint.clicked.connect(lambda: self.paintEditorRequested.emit(self.selected_slot()))
        hand.addWidget(self.btn_paint)
        v.addLayout(hand)
        self._on_card_selected(RIM)

        scroll.setWidget(inner)
        outer.addWidget(scroll)
        self.set_profile(None)

    # ------------------------------------------------------------------ state
    def selected_slot(self) -> str:
        for slot, card in self.cards.items():
            if card.radio.isChecked():
                return slot
        return "WHEELDIFF"

    def set_profile(self, profile: Optional[CarProfile]) -> None:
        self.profile = profile
        if profile is None:
            self.lbl_car.setText("")
            return
        if profile.supports_wheels:
            names = ", ".join(n for n in WHEEL_TEXTURE_NAMES if profile.supports(n))
            self.lbl_car.setText(f"✅ <b>{profile.car_folder}</b> supports custom wheels ({names}).")
            self.lbl_car.setStyleSheet("color: #81c784; font-size: 11px;")
        elif profile.dist_xml is not None:
            self.lbl_car.setText(f"⚠️ <b>{profile.car_folder}</b>'s _dist.xml doesn't list wheel textures. Custom rims "
                                 "may not show in game - choosing a different Base Livery is the safe option here.")
            self.lbl_car.setStyleSheet("color: #ffb74d; font-size: 11px;")
        else:
            self.lbl_car.setText(f"ℹ️ No _dist.xml found for <b>{profile.car_folder}</b>, so wheel support can't be "
                                 "checked. Most AMS2 cars support WHEELDIFF.")
            self.lbl_car.setStyleSheet("color: #8c96a5; font-size: 11px;")
        if self._painted():
            self._rebuild_blur()                    # this car may not have a blur texture

    def refresh_palette(self) -> None:
        while self.palette_row.count():
            w = self.palette_row.takeAt(0).widget()
            if w:
                w.deleteLater()
        body = self.body_provider()
        colours = ImageProcessor.dominant_colors(body, 6) if body is not None else []
        tips = {(255, 255, 255): "White", (18, 18, 20): "Black", (60, 62, 66): "Gunmetal", (192, 192, 192): "Silver",
                (212, 175, 55): "Gold"}
        for c in list(tips) + [c for c in colours if c not in tips]:
            b = QPushButton()
            b.setFixedSize(22, 22)
            b.setToolTip(tips.get(c, "From your livery"))
            b.setStyleSheet(f"background-color: rgb{tuple(c)}; border: 1px solid #555; border-radius: 3px;")
            b.clicked.connect(lambda _=False, col=QColor(*c): self._use_colour(col))
            self.palette_row.addWidget(b)

    def _set_tint_color(self, c: QColor) -> None:
        self._tint_color = QColor(c)
        self.btn_color.setStyleSheet(f"background-color: {c.name()}; border: 2px solid #9aa3b2; border-radius: 4px;")

    def _pick_tint(self) -> None:
        c = QColorDialog.getColor(self._tint_color, self, "Rim colour")
        if c.isValid():
            self._use_colour(c)

    def _use_colour(self, c: QColor) -> None:
        """A picked colour goes straight on the rim (nothing to undo: Reset brings the template back)."""
        self._set_tint_color(c)
        if self.cards[RIM].current() is not None:
            self._apply_tint()

    # ------------------------------------------------------------------ actions
    def _load_template(self, slot: str) -> None:
        path, _ = QFileDialog.getOpenFileName(self, f"Load {TEXTURE_SPECS[slot]['label']} texture", "", IMAGE_OPEN_FILTER)
        if not path:
            return
        try:
            img = rims.load_rim_image(path)
        except Exception as e:
            QMessageBox.warning(self, "Wheel texture", f"Could not open file:\n{e}")
            return
        self.set_template(slot, img)
        self.statusMessage.emit(f"Loaded {TEXTURE_SPECS[slot]['label']} texture ({img.width}×{img.height}).")

    def set_template(self, slot: str, img: Image.Image) -> None:
        """A freshly loaded rim or blur texture. A colour already chosen goes onto the new rim."""
        card = self.cards[slot]
        before = card.template
        card.template, card.result = img, None
        card.radio.setChecked(True)
        if slot == TYRE:
            self._tyre_manual, self._tyre_installed = None, False
            if before is not None and before.size != img.size:
                self._tyre_designs, self._tyre_design = [], -1
            self._rebuild_tyre()
            return
        if slot == RIM:
            self._manual = None
            self._installed = False
            if before is not None and not rims.same_layout(before, img):
                self._designs, self._design = [], -1    # painted for another rim's spokes
        elif not self.chk_spin.isChecked():
            card.result = img
        self._match_spin()
        self._rebuild()

    def _match_spin(self) -> None:
        """Takes the blur strength from the car's own blur texture, when both are loaded."""
        rim, blur = self.cards[RIM].template, self.cards[BLUR].template
        angle = rims.match_spin(rim, blur) if rim is not None and blur is not None else None
        if angle is not None:
            self.sl_spin.setValue(angle)
            self._timer.stop()

    def _painted(self) -> bool:
        return self._colour is not None or self._design >= 0 or self._manual is not None

    def _rebuild(self) -> None:
        """Puts the rim together from its parts, then spins it."""
        self._timer.stop()
        card = self.cards[RIM]
        if card.template is None:
            card.result = None
        elif self._manual is not None:
            card.result = self._manual
        elif self._painted():
            layer = self._designs[self._design] if self._design >= 0 else None
            card.result = rims.compose(card.template, self._colour, layer, self.sl_detail.value() / 100.0)
        else:
            card.result = card.template if self._installed else None
        card.note = ""
        if card.template is not None and not rims.has_holes(card.template) and rims.dark_holes(card.template).any():
            card.note = ("⚠️ The spoke holes of this texture are solid black, not see-through. If the template pack's "
                         "file has see-through holes, load that one.")
        card.refresh()
        self._rebuild_blur()
        self._update_designs()

    def _blur_wanted(self) -> bool:
        p = self.profile
        return p is None or p.dist_xml is None or p.supports(BLUR)

    def _rebuild_blur(self) -> None:
        rim, card = self.cards[RIM], self.cards[BLUR]
        if not self.chk_spin.isChecked():
            card.note = ""
            card.refresh()
            return
        card.result, card.note = None, ""
        if rim.result is not None and not self._painted():
            card.result = card.template             # an untouched installed livery keeps its own blur
        elif rim.result is not None and self._blur_wanted():
            card.result = rims.spin_blur(rim.result, self.sl_spin.value(), card.template)
            card.note = "✅ Made from the rim - will be installed with it."
        elif card.template is None:
            card.note = "Made automatically as soon as the rim has a colour or an AI design."
        else:
            card.note = "The car's own blur. Used as the pattern once the rim has a colour or an AI design."
        card.refresh()
        if card.current() is None and rim.template is not None:
            card.status.setText(card.note)

    def _on_spin_toggled(self, on: bool) -> None:
        self.sl_spin.setEnabled(on)
        card = self.cards[BLUR]
        if not on and card.template is not None:
            card.result = card.template             # back to the loaded blur texture
        self._rebuild_blur()

    def _on_spin_moved(self, value: int) -> None:
        self.lbl_spin.setText(f"{value}°")
        if hasattr(self, "_timer"):
            self._timer.start()

    def _rebuild_tyre(self) -> None:
        card = self.cards[TYRE]
        if card.template is None:
            card.result = None
        elif self._tyre_manual is not None:
            card.result = self._tyre_manual
        elif self._tyre_design >= 0:
            card.result = rims.tyre(card.template, self._tyre_designs[self._tyre_design])
        else:
            card.result = card.template if self._tyre_installed else None
        card.note = "" if card.result is not None or card.template is None else (
            "Template loaded. Select this card and let the AI add sidewall lettering - then it gets installed.")
        card.refresh()
        self._update_designs()

    def _reset(self, slot: str) -> None:
        if slot == TYRE:
            self._tyre_design, self._tyre_manual = -1, None
            self._rebuild_tyre()
        elif slot == RIM:
            self._colour, self._design, self._manual = None, -1, None
            self._rebuild()
        else:
            self.cards[BLUR].result = None
            self.chk_spin.setChecked(True)
            self._rebuild_blur()

    def _clear(self, slot: str) -> None:
        card = self.cards[slot]
        card.template = card.result = None
        if slot == TYRE:
            self._tyre_designs, self._tyre_design, self._tyre_manual, self._tyre_installed = [], -1, None, False
            self._rebuild_tyre()
        elif slot == RIM:
            self._forget()
            self._rebuild()
        else:
            # "don't install this texture": without switching the spin off it would come straight back
            self.chk_spin.setChecked(False)
            card.note = ""
            card.refresh()

    def _forget(self) -> None:
        self._colour, self._manual, self._installed = None, None, False
        self._designs, self._design = [], -1

    def _need_rim(self, slot: str = RIM) -> bool:
        if self.cards[slot].template is not None:
            return True
        QMessageBox.information(self, "Wheels", f"Load the {NOUN[slot]} texture from your template pack first.")
        return False

    def _apply_tint(self) -> None:
        if not self._need_rim():
            return
        c = self._tint_color
        self._colour, self._manual = (c.red(), c.green(), c.blue()), None
        # a whole-rim design would hide the colour; accents stay on top of it
        hides = self._design >= 0 and self._designs[self._design].info.get("whole")
        if hides:
            self._design = -1
        self._rebuild()
        self.statusMessage.emit(f"Rims painted {c.name().upper()}."
                                + (" The AI design is still there: step to it with ▶." if hides else ""))

    # ------------------------------------------------------------------ AI
    def _ai_slot(self) -> str:
        """What the AI box works on: the tyre when its card is selected, else the rim."""
        return TYRE if self.selected_slot() == TYRE else RIM

    def _on_card_selected(self, slot: str) -> None:
        if not hasattr(self, "lbl_ai"):             # the cards are made before the AI box
            return
        tyre = slot == TYRE
        self.lbl_ai.setText("<b>✨ AI tyre lettering</b>" if tyre else "<b>✨ AI rim design</b>")
        self.btn_ai.setText("✨ Letter tyre with AI" if tyre else "✨ Paint rim with AI")
        self.ed_prompt.setPlaceholderText(
            "Describe the sidewall, or leave empty to match the livery. E.g. 'yellow PIRELLI P ZERO lettering', "
            "'white MICHELIN logo twice', 'thin red compound ring'" if tyre else
            "Describe the rims, or leave empty to match the livery. E.g. 'pure white with a thin red stripe on the "
            "lip', 'gold spokes, black lip', 'one blue spoke, small RCV lettering on the lip'")
        self.rb_whole.setVisible(not tyre)
        self.rb_accents.setVisible(not tyre)
        self._update_designs()

    def _step_design(self, k: int) -> None:
        if self._ai_slot() == TYRE:
            self._show_tyre_design(self._tyre_design + k)
        else:
            self._show_design(self._design + k)

    def _show_design(self, i: int) -> None:
        self._design = max(-1, min(i, len(self._designs) - 1))
        self._manual = None
        self._rebuild()

    def _show_tyre_design(self, i: int) -> None:
        self._tyre_design = max(-1, min(i, len(self._tyre_designs) - 1))
        self._tyre_manual = None
        self._rebuild_tyre()

    def _update_designs(self) -> None:
        if not hasattr(self, "lbl_ai"):
            return
        designs, shown = (self._tyre_designs, self._tyre_design) if self._ai_slot() == TYRE else \
            (self._designs, self._design)
        n = len(designs)
        for w in (self.btn_prev, self.btn_next, self.lbl_design):
            w.setVisible(n > 0)
        self.btn_prev.setEnabled(shown >= 0)
        self.btn_next.setEnabled(shown < n - 1)
        self.lbl_design.setText(f"Design {shown + 1} of {n}" if shown >= 0 else f"No design ({n} made)")

    def _run_ai(self) -> None:
        if self._ai_slot() == TYRE:
            self._run_tyre_ai()
            return
        if self.is_busy() or not self._need_rim():
            return
        body = self.body_provider()
        if self.ai_engine is None or not self.ai_engine.is_configured():
            c = ImageProcessor.dominant_colors(body, 1)[0] if body is not None else (40, 40, 44)
            self._use_colour(QColor(*c))
            self.statusMessage.emit("No Gemini API key: the rim got the livery's main colour instead of an AI design.")
            return
        accents = self.rb_accents.isChecked()
        if accents and self._colour is None:
            c = self._tint_color
            self._colour = (c.red(), c.green(), c.blue())
        self.btn_ai.setEnabled(False)
        self.busyChanged.emit(True, "Painting the rim with AI...")
        template, prompt, colour = self.cards[RIM].template, self.ed_prompt.toPlainText(), self._colour
        self._worker = WheelWorker(lambda: self.ai_engine.generate_rim_layer(
            rim_template=template, body_livery=body, prompt=prompt, base_colour=colour, accents_only=accents))
        self._worker.finished_ok.connect(lambda img, t=template, a=accents: self._on_ai_done(img, t, a))
        self._worker.failed.connect(self._on_ai_failed)
        self._worker.start()

    def _on_ai_done(self, layer: Image.Image, template: Optional[Image.Image] = None, accents: bool = False) -> None:
        self.btn_ai.setEnabled(True)
        self.busyChanged.emit(False, "")
        if template is not None and template is not self.cards[RIM].template:
            self.statusMessage.emit("The AI design was dropped: another rim was loaded while it was being painted.")
            return
        layer.info["whole"] = not accents
        self._designs.append(layer)
        self._show_design(len(self._designs) - 1)
        self.statusMessage.emit("Rim painted. The spinning rim was made from it.")

    def _run_tyre_ai(self) -> None:
        if self.is_busy() or not self._need_rim(TYRE):
            return
        if self.ai_engine is None or not self.ai_engine.is_configured():
            QMessageBox.information(self, "Tyre", "Tyre lettering needs a Gemini API key (Settings).")
            return
        body = self.body_provider()
        template, prompt = self.cards[TYRE].template, self.ed_prompt.toPlainText()
        self.btn_ai.setEnabled(False)
        self.busyChanged.emit(True, "Lettering the tyre with AI...")
        self._worker = WheelWorker(lambda: self.ai_engine.generate_tyre_layer(template, body, prompt))
        self._worker.finished_ok.connect(lambda img, t=template: self._on_tyre_ai_done(img, t))
        self._worker.failed.connect(self._on_ai_failed)
        self._worker.start()

    def _on_tyre_ai_done(self, layer: Image.Image, template: Optional[Image.Image] = None) -> None:
        self.btn_ai.setEnabled(True)
        self.busyChanged.emit(False, "")
        if template is not None and template is not self.cards[TYRE].template:
            self.statusMessage.emit("The AI lettering was dropped: another tyre was loaded while it was being made.")
            return
        self._tyre_designs.append(layer)
        self._show_tyre_design(len(self._tyre_designs) - 1)
        self.statusMessage.emit("Tyre lettered.")

    def _on_ai_failed(self, msg: str) -> None:
        self.btn_ai.setEnabled(True)
        self.busyChanged.emit(False, "")
        QMessageBox.critical(self, "Wheel AI failed", msg)

    # ------------------------------------------------------------------ public API
    def get_slot_image(self, slot: str) -> Optional[Image.Image]:
        return self.cards[slot].current()

    def get_slot_template(self, slot: str) -> Optional[Image.Image]:
        return self.cards[slot].template

    def set_slot_result(self, slot: str, img: Optional[Image.Image]) -> None:
        """A texture painted by hand."""
        if slot == TYRE:
            self._tyre_manual = img
            self._rebuild_tyre()
        elif slot == RIM:
            template = self.cards[RIM].template
            if img is not None and template is not None and rims.has_holes(template):
                img = img.convert("RGBA")           # the spoke holes stay see-through
                img.putalpha(template.getchannel("A").resize(img.size))
            self._manual = img
            self._rebuild()
        else:
            self.chk_spin.setChecked(False)
            self.cards[BLUR].result = img
            self._rebuild_blur()

    def load_existing(self, textures: Dict[str, Image.Image]) -> None:
        """Called when an installed livery is opened: its current wheel textures become the starting point."""
        self._forget()
        for slot, card in self.cards.items():
            card.template, card.note = textures.get(slot), ""
        self._installed = self.cards[RIM].template is not None
        self._tyre_designs, self._tyre_design, self._tyre_manual = [], -1, None
        self._tyre_installed = self.cards[TYRE].template is not None
        self._rebuild_tyre()
        if not self._installed:                     # only a blur texture: keep it as it is
            self.chk_spin.setChecked(self.cards[BLUR].template is None)
            self.cards[BLUR].result = self.cards[BLUR].template
        else:
            self.chk_spin.setChecked(True)
        self._match_spin()
        self._rebuild()

    def get_extra_textures(self) -> Dict[str, Image.Image]:
        """Textures to install. Only edited ones - an untouched template would just re-install the stock rim."""
        if self._timer.isActive():
            self._rebuild()                         # a slider was moved just now
        return {s: c.result for s, c in self.cards.items() if c.result is not None}

    def is_busy(self) -> bool:
        return self._worker is not None and self._worker.isRunning()
