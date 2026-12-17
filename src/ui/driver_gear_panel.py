"""
Helmet & Suit tab: the driver's helmet, visor, race suit, gloves and seatbelts for a livery slot.

Start from a texture (a helmet / suit template, a skin pack, or gear another installed livery uses), then either
paint it yourself (quick recolour, or the full Paint Editor) or let the AI design it to match the car.
Installed as HELMET_OVERRIDE / OUTFIT_OVERRIDE next to the livery - see src/core/driver_gear.py.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from src.core.car_profile import CarProfile
from src.core.driver_gear import GEAR_BY_KEY, HELMET_KEYS, OUTFIT_KEYS, InstalledGear, find_installed_gear
from src.core.image_io import load_any_image
from src.core.image_processor import ImageProcessor
from src.utils.constants import IMAGE_OPEN_FILTER
from src.ui.qt_image import pil_to_qpixmap

HOW_IT_WORKS = (
    "<b>How helmets &amp; suits work in AMS2</b><br>"
    "Each livery slot can also change the driver's <b>helmet</b> (shell + visor) and <b>race suit</b> (torso, arms, "
    "legs, gloves, seatbelts). They are installed next to the livery and use the same slot number.<br>"
    "<b>1. Get a starting texture</b> - the helmet / suit layout depends on the car's driver model, so start from "
    "one made for this car: <b>📥 Use gear from an installed livery</b> (any skin you already have in AMS2), or "
    "<b>📂 Load</b> a helmet / suit template or skin-pack file (PNG / PSD / DDS).<br>"
    "<b>2. Make it yours</b> - recolour it, <b>🖌 paint it by hand</b> in the Paint Editor (brush, text, logos, "
    "fills), or <b>✨ design it with AI</b> to match your car.<br>"
    "<b>3. Install</b> - the normal <b>Install</b> button includes them, or install just the helmet &amp; suit below. "
    "Restart AMS2 to see changes."
)

# What Recolour / Design with AI change. The first entry's label names the selected card ("Only the Gloves").
SCOPES = [
    ("Only the selected one", "selected"),
    ("Helmet + visor", HELMET_KEYS),
    ("Suit, gloves + belts", OUTFIT_KEYS),
    ("Everything loaded", None),
]
CARD_STYLE = "QFrame#card {{ background-color: {bg}; border: {bw}px solid {bc}; border-radius: 8px; }}"

# AI order: the torso carries the main design, the rest follows it
AI_ORDER = ["SUIT_BODY", "HELMET", "SUIT_ARMS", "SUIT_LEGS", "GLOVES", "VISOR", "SEATBELTS"]
# which finished parts each part is shown for consistency (first two found are sent)
AI_ANCHORS = {
    "HELMET": ["SUIT_BODY"],
    "VISOR": ["HELMET", "SUIT_BODY"],
    "SUIT_BODY": ["HELMET"],
}
DEFAULT_ANCHORS = ["SUIT_BODY", "HELMET"]

BOX_STYLE = ("QFrame#box { background-color: #1f2229; border: 1px solid #2e323b; border-radius: 6px; }"
             " QLabel { border: none; }")


class GearWorker(QThread):
    slot_done = Signal(str, object)
    progress = Signal(str)
    failed = Signal(str)

    def __init__(self, ai_engine, jobs: List[Tuple[str, Image.Image]], body: Optional[Image.Image], prompt: str,
                 references: List[Image.Image], context: str, finished: Dict[str, Image.Image]):
        super().__init__()
        self.ai_engine, self.jobs, self.body, self.prompt = ai_engine, jobs, body, prompt
        self.references, self.context = references, context
        self.done_parts = dict(finished)   # not "finished": that is QThread's own signal
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self):
        from src.core.ai_engine import AIEngine

        use_ai = self.ai_engine is not None and self.ai_engine.is_configured()
        for i, (key, tpl) in enumerate(self.jobs):
            if self._stop:
                break
            slot = GEAR_BY_KEY[key]
            self.progress.emit(f"Designing {slot.label} with AI ({i + 1}/{len(self.jobs)})...")
            try:
                if use_ai:
                    anchors = [(GEAR_BY_KEY[k].label, self.done_parts[k])
                               for k in AI_ANCHORS.get(key, DEFAULT_ANCHORS) if k in self.done_parts and k != key]
                    img = self.ai_engine.generate_gear(
                        template=tpl, part=key, body_livery=self.body, prompt=self.prompt,
                        finished_parts=anchors[:2], references=self.references, context=self.context,
                    )
                else:
                    img = AIEngine.generate_mock_gear(tpl, self.body)
            except Exception as e:
                self.failed.emit(f"{slot.label}: {e}")
                return
            self.done_parts[key] = img
            self.slot_done.emit(key, img)


class GearCard(QFrame):
    """One texture slot: thumbnail, state and load / reset / clear buttons."""

    def __init__(self, key: str, parent=None):
        super().__init__(parent)
        self.key = key
        self.slot = GEAR_BY_KEY[key]
        self.original: Optional[Image.Image] = None   # as loaded (Reset goes back to it; Paint Editor guide)
        self.image: Optional[Image.Image] = None      # what gets installed
        self.installed_rel: Optional[str] = None      # unchanged texture of the livery being edited (not rewritten)
        self.was_installed = False                    # the edited livery had this texture (clearing removes it)
        self.setObjectName("card")
        self.set_selected_look(False)
        v = QVBoxLayout(self)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(4)

        self.radio = QRadioButton(self.slot.label)
        self.radio.setStyleSheet("color: #e0e4ec; font-weight: bold; font-size: 11px;")
        v.addWidget(self.radio)

        self.preview = QLabel("empty")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setFixedSize(150, 150)
        self.preview.setStyleSheet("QLabel { background-color: #121418; border: 1px dashed #3c404b; border-radius: 6px;"
                                   " color: #606674; font-size: 10px; }")
        self.preview.mousePressEvent = lambda _e: self.radio.setChecked(True)
        self.preview.setCursor(Qt.CursorShape.PointingHandCursor)
        self.preview.setToolTip("Click to select - Recolour and Design with AI can then change just this one")
        v.addWidget(self.preview, 0, Qt.AlignmentFlag.AlignHCenter)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setFixedWidth(150)
        self.status.setStyleSheet("color: #8c96a5; font-size: 10px;")
        v.addWidget(self.status)

        row = QHBoxLayout()
        row.setSpacing(3)
        self.btn_load = QPushButton("📂 Load")
        self.btn_load.setToolTip(f"Load the {self.slot.label.lower()} texture.\nUsually named like: {self.slot.hint}")
        self.btn_reset = QPushButton("↺")
        self.btn_reset.setToolTip("Undo all changes - back to the texture as it was loaded")
        self.btn_reset.setFixedWidth(28)
        self.btn_clear = QPushButton("✕")
        self.btn_clear.setToolTip("Don't install this texture (the game's default is used)")
        self.btn_clear.setFixedWidth(28)
        row.addWidget(self.btn_load, 1)
        row.addWidget(self.btn_reset)
        row.addWidget(self.btn_clear)
        v.addLayout(row)
        self.refresh()

    def mousePressEvent(self, e):   # a click anywhere on the card selects it
        self.radio.setChecked(True)
        super().mousePressEvent(e)

    def set_selected_look(self, on: bool) -> None:
        self.setStyleSheet(CARD_STYLE.format(bg="#1d2633" if on else "#1a1c22", bw=2 if on else 1,
                                             bc="#64b5f6" if on else "#2e323b"))

    # state ------------------------------------------------------------
    def set_loaded(self, img: Optional[Image.Image], installed_rel: Optional[str] = None) -> None:
        self.original = img
        self.image = img
        self.installed_rel = installed_rel
        self.refresh()

    def set_image(self, img: Optional[Image.Image]) -> None:
        self.image = img
        self.installed_rel = None
        if img is not None and self.original is None:
            self.original = img
        self.refresh()

    def reset(self) -> None:
        self.image = self.original
        self.refresh()

    def clear(self) -> None:
        self.original = self.image = None
        self.installed_rel = None
        self.refresh()

    def needs_install(self) -> bool:
        return self.image is not None and self.installed_rel is None

    def refresh(self) -> None:
        img = self.image
        self.btn_reset.setEnabled(img is not None and self.original is not None and img is not self.original)
        self.btn_clear.setEnabled(img is not None)
        if img is None:
            self.preview.clear()
            self.preview.setText("empty\n(game default)")
            if self.was_installed:
                self.status.setText("Will be removed - back to the game's default.")
                self.status.setStyleSheet("color: #ffb74d; font-size: 10px;")
            else:
                self.status.setText("Not changed - the game's default is used.")
                self.status.setStyleSheet("color: #606674; font-size: 10px;")
            return
        thumb = img.convert("RGB").copy()
        thumb.thumbnail((148, 148))
        self.preview.setPixmap(pil_to_qpixmap(thumb))
        if self.installed_rel is not None:
            self.status.setText("Installed - unchanged.")
            self.status.setStyleSheet("color: #8c96a5; font-size: 10px;")
        elif img is self.original:
            self.status.setText(f"Loaded ({img.width}×{img.height}). Will be installed as is.")
            self.status.setStyleSheet("color: #ffb74d; font-size: 10px;")
        else:
            self.status.setText("✅ Edited - will be installed.")
            self.status.setStyleSheet("color: #81c784; font-size: 10px;")


class InstalledGearDialog(QDialog):
    """Pick a helmet / suit set that an installed livery already uses."""

    def __init__(self, sets: List[InstalledGear], car: Optional[str], only_key: Optional[str] = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Use gear from an installed livery")
        self.resize(720, 460)
        self.sets = [s for s in sets if only_key is None or only_key in s.files]
        v = QVBoxLayout(self)
        what = GEAR_BY_KEY[only_key].label.lower() if only_key else "helmet / suit"
        note = QLabel(
            f"Every {what} texture your installed AMS2 liveries use. Pick one as the starting point for this "
            "livery - its files are copied, the other livery is not changed.<br><b>Prefer the same car</b>: other "
            "car classes can use a different driver model, so their layout may not fit."
        )
        note.setWordWrap(True)
        note.setTextFormat(Qt.TextFormat.RichText)
        v.addWidget(note)
        self.list = QListWidget()
        for s in self.sets:
            same = car and s.car.lower() == car.lower()
            name = f"  {s.livery_name}" if s.livery_name else ""
            item = QListWidgetItem(f"{'✅' if same else '⚠️'}  {s.car}  #{s.livery_id}{name}   —   {s.summary}"
                                   + ("" if same else "   (other car)"))
            item.setToolTip("\n".join(str(p) for p in s.files.values()))
            self.list.addItem(item)
        if self.sets:
            self.list.setCurrentRow(0)
        else:
            self.list.addItem("No installed livery uses a custom helmet / suit yet.")
            self.list.setEnabled(False)
        self.list.itemDoubleClicked.connect(lambda _i: self.accept())
        v.addWidget(self.list, 1)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Use this one")
        bb.button(QDialogButtonBox.StandardButton.Ok).setEnabled(bool(self.sets))
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def chosen(self) -> Optional[InstalledGear]:
        row = self.list.currentRow()
        return self.sets[row] if 0 <= row < len(self.sets) else None


class DriverGearPanel(QWidget):
    statusMessage = Signal(str)
    busyChanged = Signal(bool, str)
    paintEditorRequested = Signal(str)   # slot key
    installRequested = Signal()
    changed = Signal()

    def __init__(self, ai_engine=None, body_provider: Optional[Callable[[], Optional[Image.Image]]] = None,
                 context_provider: Optional[Callable[[], Tuple[str, str]]] = None,
                 overrides_provider: Optional[Callable[[], object]] = None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.ai_engine = ai_engine
        self.body_provider = body_provider or (lambda: None)
        self.context_provider = context_provider or (lambda: ("", ""))
        self.overrides_provider = overrides_provider
        self.profile: Optional[CarProfile] = None
        self.source: Optional[Tuple[str, int]] = None   # (car, livery id) the cards were loaded from
        self.references: List[Image.Image] = []
        self._worker: Optional[GearWorker] = None
        self._ai_running = False
        self._tint = QColor(200, 30, 40)
        self._build_ui()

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
        info.setStyleSheet("QLabel { background-color: #17212e; border: 1px solid #234b73; border-radius: 6px;"
                           " padding: 8px; color: #b9cbe0; font-size: 11px; }")
        v.addWidget(info)

        top = QHBoxLayout()
        self.lbl_car = QLabel("")
        self.lbl_car.setWordWrap(True)
        self.lbl_car.setStyleSheet("font-size: 11px;")
        top.addWidget(self.lbl_car, 1)
        self.btn_from_installed = QPushButton("📥 Use gear from an installed livery…")
        self.btn_from_installed.setToolTip("Start from a helmet / suit that one of your installed AMS2 liveries uses")
        self.btn_from_installed.clicked.connect(lambda: self._load_from_installed(None))
        top.addWidget(self.btn_from_installed)
        v.addLayout(top)

        # cards
        self.cards: Dict[str, GearCard] = {}
        self.group = QButtonGroup(self)
        grid = QHBoxLayout()
        for title, keys in (("🪖 Helmet", HELMET_KEYS), ("🧥 Race suit", OUTFIT_KEYS)):
            box = QFrame()
            box.setObjectName("box")
            box.setStyleSheet(BOX_STYLE)
            bl = QVBoxLayout(box)
            bl.setContentsMargins(8, 6, 8, 8)
            head = QLabel(f"<b>{title}</b>")
            head.setStyleSheet("color: #d0d4dc; font-size: 12px;")
            bl.addWidget(head)
            row = QHBoxLayout()
            row.setSpacing(6)
            for key in keys:
                card = GearCard(key)
                card.btn_load.clicked.connect(lambda _=False, k=key: self._load_menu(k))
                card.btn_reset.clicked.connect(lambda _=False, k=key: self._card_action(k, "reset"))
                card.btn_clear.clicked.connect(lambda _=False, k=key: self._card_action(k, "clear"))
                self.group.addButton(card.radio)
                self.cards[key] = card
                row.addWidget(card)
            row.addStretch()
            bl.addLayout(row)
            grid.addWidget(box, len(keys))
        v.addLayout(grid)
        for card in self.cards.values():
            card.radio.toggled.connect(lambda _on: self._on_selection_changed())

        scope_row = QHBoxLayout()
        scope_row.addWidget(QLabel("Recolour / AI applies to:"))
        self.cmb_scope = QComboBox()
        for label, _ in SCOPES:
            self.cmb_scope.addItem(label)
        self.cmb_scope.setMinimumWidth(190)
        self.cmb_scope.setToolTip("Which textures Apply recolour and Design with AI change.\n"
                                  "Click a card above to pick the one for 'Only the …'.")
        self.cmb_scope.currentIndexChanged.connect(lambda _i: self._refresh_action_labels())
        scope_row.addWidget(self.cmb_scope)
        scope_row.addStretch()
        v.addLayout(scope_row)

        # ---- paint it yourself
        paint = QFrame()
        paint.setObjectName("box")
        paint.setStyleSheet(BOX_STYLE)
        pl = QVBoxLayout(paint)
        pl.setContentsMargins(8, 6, 8, 8)
        ph = QLabel("<b>🎨 Paint it yourself</b> &nbsp;<span style='color:#8c96a5'>(no AI)</span>")
        ph.setStyleSheet("color: #d0d4dc; font-size: 11px;")
        pl.addWidget(ph)
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Colour"))
        self.btn_color = QPushButton()
        self.btn_color.setFixedSize(34, 26)
        self.btn_color.clicked.connect(self._pick_tint)
        r1.addWidget(self.btn_color)
        self.palette_row = QHBoxLayout()
        self.palette_row.setSpacing(3)
        r1.addLayout(self.palette_row)
        r1.addSpacing(10)
        r1.addWidget(QLabel("Strength"))
        self.sl_strength = QSlider(Qt.Orientation.Horizontal)
        self.sl_strength.setRange(10, 100)
        self.sl_strength.setValue(100)
        self.sl_strength.setFixedWidth(110)
        r1.addWidget(self.sl_strength)
        self.chk_highlights = QCheckBox("Keep white parts white")
        self.chk_highlights.setToolTip("Off: the whole texture takes the colour, shading and stitching are kept "
                                       "(best for white templates).\nOn: only the mid tones change - white logos and "
                                       "highlights stay white.")
        self.chk_highlights.setStyleSheet("color: #b0b8c6; font-size: 11px;")
        r1.addWidget(self.chk_highlights)
        self.btn_tint = QPushButton("Apply recolour")
        self.btn_tint.clicked.connect(self._apply_tint)
        r1.addWidget(self.btn_tint)
        r1.addStretch()
        self.btn_paint = QPushButton("🖌 Paint by hand…")
        self.btn_paint.setToolTip("Open the selected texture in the Paint Editor: brushes, fills, text, logos, layers.\n"
                                  "The loaded texture is shown faintly as a guide.")
        self.btn_paint.setStyleSheet(
            "QPushButton { background-color: #2b3547; border: 1px solid #3d5070; color: #82b1ff; border-radius: 5px;"
            " padding: 7px 12px; font-weight: bold; } QPushButton:hover { background-color: #374763; color: white; }")
        self.btn_paint.clicked.connect(self._paint_selected)
        r1.addWidget(self.btn_paint)
        pl.addLayout(r1)
        v.addWidget(paint)
        self._set_tint(self._tint)

        # ---- AI
        ai = QFrame()
        ai.setObjectName("box")
        ai.setStyleSheet(BOX_STYLE)
        al = QVBoxLayout(ai)
        al.setContentsMargins(8, 6, 8, 8)
        ah = QLabel("<b>✨ Design with AI</b> &nbsp;<span style='color:#8c96a5'>(one request per texture, about "
                    "30-90 s each - the torso is done first and the rest follows its design)</span>")
        ah.setWordWrap(True)
        ah.setStyleSheet("color: #d0d4dc; font-size: 11px;")
        al.addWidget(ah)
        self.ed_prompt = QLineEdit()
        self.ed_prompt.setPlaceholderText("Optional, e.g. 'matte black helmet with the red livery stripe over the top, "
                                          "my name on the back', 'retro 70s Gulf suit', 'copy the reference helmet'")
        self.ed_prompt.setStyleSheet("background-color: #181a20; border: 1px solid #3c404b; border-radius: 4px;"
                                     " padding: 5px; color: #fff; font-size: 11px;")
        al.addWidget(self.ed_prompt)
        r2 = QHBoxLayout()
        self.chk_match = QCheckBox("Use my car's colours")
        self.chk_match.setChecked(True)
        self.chk_match.setToolTip("Send the current livery so the AI uses its colours (not its stripes or shapes).\n"
                                  "Untick for a design that ignores the car completely.")
        self.chk_match.setStyleSheet("color: #b0b8c6; font-size: 11px;")
        r2.addWidget(self.chk_match)
        r2.addSpacing(12)
        self.btn_ref = QPushButton("🖼 Add reference picture…")
        self.btn_ref.setToolTip("Optional: photos of a helmet / suit design you like (up to 3)")
        self.btn_ref.clicked.connect(self._add_reference)
        r2.addWidget(self.btn_ref)
        self.refs_row = QHBoxLayout()
        self.refs_row.setSpacing(3)
        r2.addLayout(self.refs_row)
        self.btn_ref_clear = QPushButton("✕")
        self.btn_ref_clear.setFixedWidth(28)
        self.btn_ref_clear.setToolTip("Remove the reference pictures")
        self.btn_ref_clear.clicked.connect(self._clear_references)
        r2.addWidget(self.btn_ref_clear)
        r2.addStretch()
        self.btn_ai = QPushButton("✨ Design with AI")
        self.btn_ai.setStyleSheet(
            "QPushButton { background-color: #7b1fa2; color: white; font-weight: bold; border: none;"
            " border-radius: 5px; padding: 7px 14px; } QPushButton:hover { background-color: #8e24aa; }"
            " QPushButton:disabled { background: #252830; color: #555c68; }")
        self.btn_ai.setToolTip("Without an API key it falls back to a simple colour match.")
        self.btn_ai.clicked.connect(self._run_ai)
        r2.addWidget(self.btn_ai)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setToolTip("Stop after the texture being designed now")
        self.btn_stop.clicked.connect(self._stop_ai)
        r2.addWidget(self.btn_stop)
        al.addLayout(r2)
        v.addWidget(ai)
        self._refresh_references()

        # ---- install
        inst = QHBoxLayout()
        self.lbl_install = QLabel("")
        self.lbl_install.setWordWrap(True)
        self.lbl_install.setStyleSheet("color: #8c96a5; font-size: 11px;")
        inst.addWidget(self.lbl_install, 1)
        self.btn_install = QPushButton("⬇ Install helmet && suit only")
        self.btn_install.setToolTip("Install just these textures into the livery slot chosen on the Install & Export "
                                    "tab, without rebuilding the car's livery")
        self.btn_install.setStyleSheet(
            "QPushButton { background-color: #2e7d32; color: white; font-weight: bold; border: none;"
            " border-radius: 5px; padding: 7px 14px; } QPushButton:hover { background-color: #388e3c; }"
            " QPushButton:disabled { background: #252830; color: #555c68; }")
        self.btn_install.clicked.connect(self.installRequested.emit)
        inst.addWidget(self.btn_install)
        v.addLayout(inst)
        v.addStretch()

        scroll.setWidget(inner)
        outer.addWidget(scroll)
        self.cards["HELMET"].radio.setChecked(True)
        self.refresh_palette()
        self.set_profile(None)

    # ------------------------------------------------------------------ helpers
    def selected_key(self) -> str:
        for key, card in self.cards.items():
            if card.radio.isChecked():
                return key
        return "HELMET"

    def _on_selection_changed(self) -> None:
        key = self.selected_key()
        for k, card in self.cards.items():
            card.set_selected_look(k == key)
        self.cmb_scope.setItemText(0, f"Only the {GEAR_BY_KEY[key].label}")
        self._refresh_action_labels()

    def _scope_name(self) -> str:
        scope = SCOPES[self.cmb_scope.currentIndex()][1]
        if scope == "selected":
            return GEAR_BY_KEY[self.selected_key()].label
        return {id(HELMET_KEYS): "Helmet", id(OUTFIT_KEYS): "Suit"}.get(id(scope), "All")

    def _refresh_action_labels(self) -> None:
        if not hasattr(self, "btn_ai"):
            return
        name = self._scope_name()
        self.btn_tint.setText(f"Recolour {name}")
        self.btn_ai.setText(f"✨ Design {name} with AI")

    def _scope_keys(self) -> List[str]:
        scope = SCOPES[self.cmb_scope.currentIndex()][1]
        if scope is None:
            keys = list(self.cards)
        elif scope == "selected":
            keys = [self.selected_key()]
        else:
            keys = list(scope)
        return [k for k in keys if self.cards[k].image is not None]

    def _emit_changed(self) -> None:
        self._refresh_install_label()
        self.changed.emit()

    def set_target(self, car: str, livery_id: int) -> None:
        self._target = (car, livery_id)
        self._refresh_install_label()

    def _refresh_install_label(self) -> None:
        car, lid = getattr(self, "_target", ("", 0))
        images, remove = self.gear_to_install(car, lid)
        if images or remove:
            parts = [GEAR_BY_KEY[k].label for k in images]
            txt = (f"Ready: {', '.join(parts)}" if parts else "") + \
                  (f"{'; ' if parts else ''}removing {', '.join(GEAR_BY_KEY[k].label for k in remove)}" if remove else "")
            self.lbl_install.setText(f"{txt} → <b>{car or '?'}</b> slot <b>#{lid}</b>. "
                                     "The main Install button includes them too.")
            self.btn_install.setEnabled(bool(car) and not self._ai_running)
        else:
            self.lbl_install.setText("Nothing to install yet - load a texture above.")
            self.btn_install.setEnabled(False)

    def set_profile(self, profile: Optional[CarProfile]) -> None:
        self.profile = profile
        if profile is None:
            self.lbl_car.setText("")
            return
        text = ""
        if profile.dist_xml is not None:
            try:
                text = profile.dist_xml.read_text(encoding="utf-8", errors="replace").upper()
            except OSError:
                text = ""
        has_helmet, has_outfit = "BASE HELMETS" in text, "BASE OUTFITS" in text
        if has_helmet or has_outfit:
            what = " and ".join(n for n, ok in (("helmets", has_helmet), ("suits", has_outfit)) if ok)
            self.lbl_car.setText(f"✅ <b>{profile.car_folder}</b> supports custom {what}.")
            self.lbl_car.setStyleSheet("color: #81c784; font-size: 11px;")
        elif profile.dist_xml is not None:
            self.lbl_car.setText(f"⚠️ <b>{profile.car_folder}</b>'s _dist.xml doesn't mention helmets or suits - "
                                 "they may not change in game for this car.")
            self.lbl_car.setStyleSheet("color: #ffb74d; font-size: 11px;")
        else:
            self.lbl_car.setText(f"ℹ️ No _dist.xml found for <b>{profile.car_folder}</b>; most AMS2 cars support "
                                 "custom helmets and suits.")
            self.lbl_car.setStyleSheet("color: #8c96a5; font-size: 11px;")

    def refresh_palette(self) -> None:
        while self.palette_row.count():
            w = self.palette_row.takeAt(0).widget()
            if w:
                w.deleteLater()
        body = self.body_provider()
        colours = ImageProcessor.dominant_colors(body, 6) if body is not None else []
        presets = {(245, 245, 245): "White", (20, 20, 22): "Black", (200, 30, 40): "Red", (25, 60, 160): "Blue"}
        for c in colours + [p for p in presets if p not in colours]:
            b = QPushButton()
            b.setFixedSize(20, 20)
            b.setToolTip(presets.get(c, "From your livery"))
            b.setStyleSheet(f"background-color: rgb{tuple(c)}; border: 1px solid #555; border-radius: 3px;")
            b.clicked.connect(lambda _=False, col=QColor(*c): self._set_tint(col))
            self.palette_row.addWidget(b)

    def _set_tint(self, c: QColor) -> None:
        self._tint = QColor(c)
        self.btn_color.setStyleSheet(f"background-color: {c.name()}; border: 2px solid #9aa3b2; border-radius: 4px;")

    def _pick_tint(self) -> None:
        c = QColorDialog.getColor(self._tint, self, "Gear colour")
        if c.isValid():
            self._set_tint(c)

    # ------------------------------------------------------------------ loading
    def _load_menu(self, key: str) -> None:
        card = self.cards[key]
        card.radio.setChecked(True)
        menu = QMenu(self)
        menu.addAction("From a file (template, PNG, PSD, DDS)…", lambda: self._load_file(key))
        menu.addAction("From an installed livery…", lambda: self._load_from_installed(key))
        menu.exec(card.btn_load.mapToGlobal(card.btn_load.rect().bottomLeft()))

    def _load_file(self, key: str) -> None:
        slot = GEAR_BY_KEY[key]
        path, _ = QFileDialog.getOpenFileName(self, f"Load {slot.label} texture", "", IMAGE_OPEN_FILTER)
        if not path:
            return
        try:
            img = load_any_image(path)
        except Exception as e:
            QMessageBox.warning(self, "Helmet & Suit", f"Could not open file:\n{e}")
            return
        self.cards[key].set_loaded(img)
        self.statusMessage.emit(f"Loaded {slot.label} texture ({img.width}×{img.height}).")
        self._emit_changed()

    def _overrides_root(self):
        if self.overrides_provider is not None:
            return self.overrides_provider()
        from src.core.installer import LiveryInstaller
        return LiveryInstaller.get_overrides_path()

    def _load_from_installed(self, only_key: Optional[str]) -> None:
        car = self.profile.car_folder if self.profile else None
        sets = find_installed_gear(self._overrides_root(), car)
        dlg = InstalledGearDialog(sets, car, only_key, self)
        if dlg.exec() != QDialog.DialogCode.Accepted or dlg.chosen() is None:
            return
        chosen = dlg.chosen()
        images = chosen.load()
        if only_key:
            images = {only_key: images[only_key]} if only_key in images else {}
        for key, img in images.items():
            self.cards[key].set_loaded(img)
        if not images:
            QMessageBox.warning(self, "Helmet & Suit", "Those texture files couldn't be opened.")
            return
        self.statusMessage.emit(f"Using {', '.join(GEAR_BY_KEY[k].label for k in images)} from "
                                f"{chosen.car} #{chosen.livery_id} as the starting point.")
        self._emit_changed()

    def _card_action(self, key: str, action: str) -> None:
        card = self.cards[key]
        card.reset() if action == "reset" else card.clear()
        self._emit_changed()

    # ------------------------------------------------------------------ paint
    def _apply_tint(self) -> None:
        keys = self._scope_keys()
        if not keys:
            QMessageBox.information(self, "Helmet & Suit", f"Nothing to recolour: load a texture for "
                                    f"{self._scope_name()} first (📂 Load on its card).")
            return
        rgb = (self._tint.red(), self._tint.green(), self._tint.blue())
        for k in keys:
            card = self.cards[k]
            card.set_image(ImageProcessor.tint_texture(card.image, rgb, self.sl_strength.value() / 100.0,
                                                       self.chk_highlights.isChecked()))
        self.statusMessage.emit(f"Recoloured {', '.join(GEAR_BY_KEY[k].label for k in keys)} "
                                f"to {self._tint.name().upper()}.")
        self._emit_changed()

    def _paint_selected(self) -> None:
        key = self.selected_key()
        if self.cards[key].image is None:
            QMessageBox.information(self, "Helmet & Suit",
                                    f"Load a {GEAR_BY_KEY[key].label.lower()} texture first (📂 Load on its card).")
            return
        self.paintEditorRequested.emit(key)

    # ------------------------------------------------------------------ AI
    def _add_reference(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Reference pictures", "", IMAGE_OPEN_FILTER)
        for p in paths:
            if len(self.references) >= 3:
                break
            try:
                self.references.append(load_any_image(p))
            except Exception as e:
                QMessageBox.warning(self, "Reference picture", f"Could not open {p}:\n{e}")
        self._refresh_references()

    def _clear_references(self) -> None:
        self.references = []
        self._refresh_references()

    def _refresh_references(self) -> None:
        while self.refs_row.count():
            w = self.refs_row.takeAt(0).widget()
            if w:
                w.deleteLater()
        for img in self.references:
            t = img.convert("RGB").copy()
            t.thumbnail((26, 26))
            lab = QLabel()
            lab.setPixmap(pil_to_qpixmap(t))
            self.refs_row.addWidget(lab)
        self.btn_ref_clear.setVisible(bool(self.references))
        self.btn_ref.setEnabled(len(self.references) < 3)

    def _run_ai(self) -> None:
        keys = self._scope_keys()
        if not keys:
            QMessageBox.information(self, "Helmet & Suit", f"Load a texture for {self._scope_name()} first "
                                    "(📂 Load on its card) - the AI repaints it and keeps its layout.")
            return
        keys.sort(key=AI_ORDER.index)
        jobs = [(k, self.cards[k].original if self.cards[k].original is not None else self.cards[k].image)
                for k in keys]
        finished = {k: c.image for k, c in self.cards.items()
                    if k not in keys and c.image is not None and c.image is not c.original}
        team, driver = self.context_provider()
        context = ""
        if team or driver:
            context = (f"Team: {team or '-'}. Driver: {driver or '-'}. Put the driver's name on the gear only if the "
                       "design brief asks for it.")
        body = self.body_provider() if self.chk_match.isChecked() else None
        self._worker = GearWorker(self.ai_engine, jobs, body, self.ed_prompt.text(), list(self.references), context,
                                  finished)
        self._worker.progress.connect(lambda m: self.busyChanged.emit(True, m))
        self._worker.slot_done.connect(self._on_ai_slot)
        self._worker.failed.connect(self._on_ai_failed)
        self._worker.finished.connect(self._on_ai_finished)
        self._ai_running = True
        self.btn_ai.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_install.setEnabled(False)
        self.busyChanged.emit(True, "Designing helmet & suit with AI...")
        self._worker.start()

    def _stop_ai(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self.btn_stop.setEnabled(False)
            self.statusMessage.emit("Stopping after the current texture...")

    def _on_ai_slot(self, key: str, img: Image.Image) -> None:
        self.cards[key].set_image(img)
        self._emit_changed()

    def _on_ai_failed(self, msg: str) -> None:
        QMessageBox.critical(self, "Helmet & Suit AI failed", msg)

    def _on_ai_finished(self) -> None:
        self._ai_running = False
        self._refresh_install_label()
        self.btn_ai.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self._refresh_action_labels()
        self.busyChanged.emit(False, "")

    # ------------------------------------------------------------------ public API
    def get_slot_image(self, key: str) -> Optional[Image.Image]:
        return self.cards[key].image

    def get_slot_original(self, key: str) -> Optional[Image.Image]:
        return self.cards[key].original

    def set_slot_image(self, key: str, img: Optional[Image.Image]) -> None:
        self.cards[key].set_image(img)
        self._emit_changed()

    def load_existing(self, gear: Dict[str, Tuple[Image.Image, str]], source: Optional[Tuple[str, int]]) -> None:
        """An installed livery was opened: its helmet / suit become the cards (unchanged ones aren't rewritten)."""
        self.source = source
        for key, card in self.cards.items():
            img, rel = gear.get(key, (None, None))
            card.was_installed = img is not None
            card.set_loaded(img, rel if img is not None else None)
        self._emit_changed()

    def gear_to_install(self, car: str, livery_id: int) -> Tuple[Dict[str, Image.Image], List[str]]:
        """
        ({slot key: image} to write, [slot keys] to remove) for installing into car / livery_id.
        Into the slot the cards were loaded from: only edited textures are written, cleared ones removed.
        Into any other slot: every texture is written.
        """
        same = (self.source is not None and car and self.source[0].lower() == car.lower()
                and int(self.source[1]) == int(livery_id))
        if same:
            images = {k: c.image for k, c in self.cards.items() if c.needs_install()}
            remove = [k for k, c in self.cards.items() if c.was_installed and c.image is None]
        else:
            images = {k: c.image for k, c in self.cards.items() if c.image is not None}
            remove = []
        return images, remove

    def mark_installed(self, car: str, livery_id: int, rel_paths: Dict[str, str]) -> None:
        """After an install: the cards now match what's in the game for that slot."""
        self.source = (car, int(livery_id))
        for key, card in self.cards.items():
            if key in rel_paths and card.image is not None:
                card.installed_rel = rel_paths[key]
                card.was_installed = True
            elif card.image is None:
                card.was_installed = False
            card.refresh()
        self._emit_changed()

    def has_gear(self) -> bool:
        return any(c.image is not None for c in self.cards.values())

    def is_busy(self) -> bool:
        return self._worker is not None and self._worker.isRunning()
