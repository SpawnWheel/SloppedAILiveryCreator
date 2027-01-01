"""
"Preview from Screenshot" dialog.

Load an AMS2 screenshot of the finished livery -> the car is found (Gemini), cut out, levelled and placed on a
transparent 2048x768 canvas -> fine-tune -> save as PNG and/or use it as the livery's in-game preview.

Reference (per car, remembered): a preview of the same car to copy, e.g. a 3D-rendered one from a skin pack.
"Match reference framing" puts the car into the reference's car box, the ghost shows the reference see-through
over the result, and "Redraw like reference" asks Nano Banana 3 to draw the screenshot's livery in the reference's
pose (one request, see preview_builder.restage_like_reference).

With a reference (and an API key) it is one step: opening a screenshot starts that redraw at once, and the cut-out is
only made when asked for ("Cut out instead"). Without a reference, drawing a box round the car cuts it out.
"""

from pathlib import Path
from typing import Optional

from PIL import Image
from PySide6.QtCore import QPoint, QRect, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from src.core import preview_builder as pb
from src.core.config import config
from src.core.image_io import load_any_image
from src.ui.qt_image import pil_to_qpixmap
from src.utils.constants import PREVIEW_HEIGHT, PREVIEW_WIDTH

SCREENSHOT_FILTER = "Screenshots (*.png *.jpg *.jpeg *.bmp *.webp *.tga *.dds);;All Files (*.*)"


class AnalyseWorker(QThread):
    progress = Signal(str)
    done = Signal(object)    # CarAnalysis
    failed = Signal(str)

    def __init__(self, image: Image.Image, use_ai: bool, box_hint=None, ai_hints=None, parent=None):
        super().__init__(parent)
        self.image = image
        self.use_ai = use_ai
        self.box_hint = box_hint
        self.ai_hints = ai_hints

    def run(self):
        try:
            models = list(pb.DEFAULT_VISION_MODELS)
            custom = (config.get("vision_model") or "").strip()
            if custom:
                models = [custom] + [m for m in models if m != custom]
            result = pb.analyse_screenshot(
                self.image,
                api_key=config.api_key,
                models=models,
                use_ai=self.use_ai,
                progress=self.progress.emit,
                box_hint=self.box_hint,
                ai_hints=self.ai_hints,
            )
            self.done.emit(result)
        except Exception as e:
            self.failed.emit(str(e))


class RestageWorker(QThread):
    progress = Signal(str)
    done = Signal(object, str)   # car RGBA image, info
    failed = Signal(str)

    def __init__(self, screenshot: Image.Image, reference: Image.Image, sheet: Optional[Image.Image], parent=None):
        super().__init__(parent)
        self.screenshot = screenshot
        self.reference = reference
        self.sheet = sheet

    def run(self):
        try:
            car, info = pb.restage_like_reference(self.screenshot, self.reference, config.api_key,
                                                  livery_sheet=self.sheet, progress=self.progress.emit)
            self.done.emit(car, info)
        except Exception as e:
            self.failed.emit(str(e))


class ScreenshotView(QLabel):
    """
    Shows the screenshot with the detected cut-out; drag a rectangle to tell it where the car is.

    Visual guides only (no snapping, nothing remembered between screenshots): a crosshair across the whole
    screenshot follows the mouse, faint centre lines, and while dragging the box edges are extended across the
    image with the box size shown. Esc cancels a drag.
    """

    boxDrawn = Signal(tuple)  # (x0, y0, x1, y1) in source pixels

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background:#121418; border:1px solid #2e323b; color:#6b7280;")
        self.setText("Drop or open an AMS2 screenshot of your livery")
        self._src: Optional[Image.Image] = None
        self._overlay: Optional[Image.Image] = None
        self._contacts = None
        self._drag_start: Optional[QPoint] = None
        self._drag_rect: Optional[QRect] = None
        self._pix: Optional[QPixmap] = None
        self._pix_key = None
        self._hover: Optional[QPoint] = None
        self._snapped_x: Optional[int] = None   # guide lines currently snapped to (widget px)
        self._snapped_y: Optional[int] = None
        self._ghost = None                      # kept for the guide-drawing code; never set
        self._box = None                        # box used for the current cut-out (source px)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_box(self, box):
        """The box the current cut-out uses (source px), drawn so you can see / match it."""
        self._box = box
        self.update()

    def set_image(self, img: Optional[Image.Image]):
        self._box = None
        self._src = img
        self._overlay = None
        self._contacts = None
        self._drag_start = None
        self._drag_rect = None
        self._snapped_x = self._snapped_y = None
        self.update()

    def set_analysis(self, analysis: Optional["pb.CarAnalysis"]):
        if analysis is None or self._src is None:
            self._overlay = None
            self._contacts = None
        else:
            import numpy as np
            a = analysis.alpha
            # tint everything that is NOT the car
            dim = (1.0 - a) * 170
            ov = np.zeros(a.shape + (4,), np.uint8)
            ov[..., 0] = 10
            ov[..., 1] = 12
            ov[..., 2] = 16
            ov[..., 3] = dim.clip(0, 255).astype(np.uint8)
            self._overlay = Image.fromarray(ov, "RGBA")
            self._contacts = None  # no auto-straightening any more, so no tyre line to show
        self.update()

    # geometry ---------------------------------------------------------------------------------
    def _target_rect(self) -> QRect:
        if self._src is None:
            return QRect()
        w, h = self._src.size
        avail = self.contentsRect()
        s = min(avail.width() / w, avail.height() / h)
        tw, th = int(w * s), int(h * s)
        return QRect(avail.x() + (avail.width() - tw) // 2, avail.y() + (avail.height() - th) // 2, tw, th)

    def _to_src(self, p: QPoint):
        r = self._target_rect()
        if r.isEmpty():
            return 0, 0
        w, h = self._src.size
        x = (p.x() - r.x()) / r.width() * w
        y = (p.y() - r.y()) / r.height() * h
        return int(max(0, min(w, x))), int(max(0, min(h, y)))

    # guides -----------------------------------------------------------------------------------
    def _ghost_rect(self) -> Optional[QRect]:
        return None

    def _snap(self, p: QPoint, free: bool) -> QPoint:
        """Keeps the point on the screenshot (no snapping)."""
        r = self._target_rect()
        self._snapped_x = self._snapped_y = None
        return QPoint(max(r.left(), min(r.right(), p.x())), max(r.top(), min(r.bottom(), p.y())))

    @staticmethod
    def _line(painter: QPainter, x1, y1, x2, y2, color: QColor, style=Qt.PenStyle.SolidLine, width: int = 1):
        """Guide line with a dark halo so it reads on any screenshot."""
        painter.setPen(QPen(QColor(0, 0, 0, 150), width + 2))
        painter.drawLine(x1, y1, x2, y2)
        painter.setPen(QPen(color, width, style))
        painter.drawLine(x1, y1, x2, y2)

    def _draw_guides(self, painter: QPainter, r: QRect):
        L = self._line
        # image centre lines
        centre = QColor(255, 255, 255, 140)
        L(painter, r.center().x(), r.top(), r.center().x(), r.bottom(), centre, Qt.PenStyle.DotLine)
        L(painter, r.left(), r.center().y(), r.right(), r.center().y(), centre, Qt.PenStyle.DotLine)
        # previous box as a ghost, with its edges extended
        g = self._ghost_rect()
        if g is not None:
            ext = QColor("#4fc3f7")
            ext.setAlpha(150)
            for x in (g.left(), g.right()):
                L(painter, x, r.top(), x, r.bottom(), ext, Qt.PenStyle.DashLine)
            for y in (g.top(), g.bottom()):
                L(painter, r.left(), y, r.right(), y, ext, Qt.PenStyle.DashLine)
            painter.setPen(QPen(QColor(0, 0, 0, 150), 4))
            painter.drawRect(g)
            painter.setPen(QPen(QColor("#4fc3f7"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(g)
        if self._drag_rect is not None:
            d = self._drag_rect
            # current box edges across the whole screenshot
            edge = QColor("#ffca28")
            edge.setAlpha(170)
            for x in (d.left(), d.right()):
                L(painter, x, r.top(), x, r.bottom(), edge)
            for y in (d.top(), d.bottom()):
                L(painter, r.left(), y, r.right(), y, edge)
        elif self._hover is not None and r.contains(self._hover):
            # crosshair
            hx = self._snapped_x if self._snapped_x is not None else self._hover.x()
            hy = self._snapped_y if self._snapped_y is not None else self._hover.y()
            L(painter, hx, r.top(), hx, r.bottom(), QColor(255, 255, 255, 220))
            L(painter, r.left(), hy, r.right(), hy, QColor(255, 255, 255, 220))
        # guides we are snapped to: bright highlight
        if self._snapped_x is not None:
            L(painter, self._snapped_x, r.top(), self._snapped_x, r.bottom(), QColor("#76ff03"), width=2)
        if self._snapped_y is not None:
            L(painter, r.left(), self._snapped_y, r.right(), self._snapped_y, QColor("#76ff03"), width=2)

    def _draw_size_label(self, painter: QPainter, r: QRect):
        if self._drag_rect is None or self._src is None:
            return
        d = self._drag_rect
        x0, y0 = self._to_src(d.topLeft())
        x1, y1 = self._to_src(d.bottomRight())
        w, h = self._src.size
        text = f"{x1 - x0} x {y1 - y0} px  ({(x1 - x0) / w:.0%} x {(y1 - y0) / h:.0%})"
        fm = painter.fontMetrics()
        tw, th = fm.horizontalAdvance(text) + 10, fm.height() + 4
        tx = max(r.left(), min(d.left(), r.right() - tw))
        ty = d.top() - th - 3 if d.top() - th - 3 >= r.top() else d.bottom() + 3
        painter.fillRect(QRect(tx, ty, tw, th), QColor(18, 20, 24, 220))
        painter.setPen(QColor("#ffca28"))
        painter.drawText(QRect(tx, ty, tw, th), Qt.AlignmentFlag.AlignCenter, text)

    # painting ---------------------------------------------------------------------------------
    def paintEvent(self, event):
        if self._src is None:
            return super().paintEvent(event)
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#121418"))
        r = self._target_rect()
        if self._pix is None or self._pix_key != (id(self._src), r.size().toTuple()):
            self._pix = pil_to_qpixmap(self._src).scaled(
                r.size(), Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self._pix_key = (id(self._src), r.size().toTuple())
        painter.drawPixmap(r.topLeft(), self._pix)
        if self._overlay is not None:
            ov = pil_to_qpixmap(self._overlay).scaled(
                r.size(), Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.FastTransformation)
            painter.drawPixmap(r.topLeft(), ov)
        if self._contacts:
            w, h = self._src.size
            pts = [QPoint(int(r.x() + x / w * r.width()), int(r.y() + y / h * r.height())) for x, y in self._contacts]
            painter.setPen(QPen(QColor("#4fc3f7"), 2, Qt.PenStyle.DashLine))
            painter.drawLine(pts[0], pts[1])
            painter.setPen(QPen(QColor("#4fc3f7"), 2))
            for pt in pts:
                painter.drawEllipse(pt, 5, 5)
        if self._box is not None and self._drag_rect is None:
            w, h = self._src.size
            x0, y0, x1, y1 = self._box
            br = QRect(QPoint(round(r.x() + x0 / w * r.width()), round(r.y() + y0 / h * r.height())),
                       QPoint(round(r.x() + x1 / w * r.width()), round(r.y() + y1 / h * r.height())))
            painter.setPen(QPen(QColor(0, 0, 0, 150), 4))
            painter.drawRect(br)
            painter.setPen(QPen(QColor("#ffca28"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(br)
        self._draw_guides(painter, r)
        if self._drag_rect is not None:
            painter.setPen(QPen(QColor(0, 0, 0, 160), 4))
            painter.drawRect(self._drag_rect)
            painter.setPen(QPen(QColor("#ffca28"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(self._drag_rect)
            self._draw_size_label(painter, r)
        painter.end()

    # box drawing ------------------------------------------------------------------------------
    @staticmethod
    def _free(e) -> bool:
        return bool(e.modifiers() & Qt.KeyboardModifier.AltModifier)

    def mousePressEvent(self, e):
        if self._src is not None and e.button() == Qt.MouseButton.LeftButton \
                and self._target_rect().contains(e.position().toPoint()):
            self.setFocus()
            self._drag_start = self._snap(e.position().toPoint(), self._free(e))
            self._drag_rect = QRect(self._drag_start, QSize(0, 0))
            self.update()

    def mouseMoveEvent(self, e):
        self._hover = e.position().toPoint()
        if self._drag_start is not None:
            end = self._snap(self._hover, self._free(e))
            self._drag_rect = QRect(self._drag_start, end).normalized()
        elif self._src is not None:
            # show which guide a click here would snap to
            self._snap(self._hover, self._free(e))
        self.update()

    def leaveEvent(self, e):
        self._hover = None
        if self._drag_start is None:
            self._snapped_x = self._snapped_y = None
        self.update()
        super().leaveEvent(e)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape and self._drag_start is not None:
            self._drag_start = None
            self._drag_rect = None
            self._snapped_x = self._snapped_y = None
            self.update()
            return
        super().keyPressEvent(e)

    def mouseReleaseEvent(self, e):
        if self._drag_start is None:
            return
        rect = self._drag_rect
        self._drag_start = None
        self._drag_rect = None
        self._snapped_x = self._snapped_y = None
        self.update()
        if rect is None or rect.width() < 12 or rect.height() < 12:
            return
        x0, y0 = self._to_src(rect.topLeft())
        x1, y1 = self._to_src(rect.bottomRight())
        if x1 - x0 > 10 and y1 - y0 > 10:
            self.boxDrawn.emit((x0, y0, x1, y1))


class PreviewView(QLabel):
    """The 2048x768 result, letter-boxed on a checkerboard / dark / light background."""

    BACKGROUNDS = ["Checkerboard", "Dark (game menu)", "Light"]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, int(420 * PREVIEW_HEIGHT / PREVIEW_WIDTH))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._img: Optional[Image.Image] = None
        self._pix: Optional[QPixmap] = None
        self._ghost: Optional[QPixmap] = None
        self._bg = 0

    def set_ghost(self, img: Optional[Image.Image]):
        """A reference preview drawn see-through over the result, to check the two line up."""
        self._ghost = pil_to_qpixmap(img) if img is not None else None
        self.update()

    def heightForWidth(self, w: int) -> int:
        return int(w * PREVIEW_HEIGHT / PREVIEW_WIDTH)

    def hasHeightForWidth(self) -> bool:
        return True

    def set_background(self, idx: int):
        self._bg = idx
        self.update()

    def set_image(self, img: Optional[Image.Image]):
        self._img = img
        self._pix = pil_to_qpixmap(img) if img is not None else None
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        avail = self.contentsRect()
        s = min(avail.width() / PREVIEW_WIDTH, avail.height() / PREVIEW_HEIGHT)
        tw, th = int(PREVIEW_WIDTH * s), int(PREVIEW_HEIGHT * s)
        r = QRect(avail.x() + (avail.width() - tw) // 2, avail.y() + (avail.height() - th) // 2, tw, th)
        if self._bg == 0:
            c1, c2, step = QColor("#2a2d34"), QColor("#3a3e47"), 12
            for yy in range(r.top(), r.bottom(), step):
                for xx in range(r.left(), r.right(), step):
                    painter.fillRect(QRect(xx, yy, min(step, r.right() - xx + 1), min(step, r.bottom() - yy + 1)),
                                     c1 if ((xx - r.left()) // step + (yy - r.top()) // step) % 2 else c2)
        else:
            painter.fillRect(r, QColor("#16181d") if self._bg == 1 else QColor("#e6e8ec"))
        if self._pix is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(r, self._pix)
        if self._ghost is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.setOpacity(0.38)
            painter.drawPixmap(r, self._ghost)
            painter.setOpacity(1.0)
        painter.setPen(QPen(QColor("#4b5160"), 1))
        painter.drawRect(r.adjusted(0, 0, -1, -1))
        painter.end()


class PreviewFromScreenshotDialog(QDialog):
    """Returns the finished preview in `result_image` when accepted ("Use as In-Game Preview")."""

    def __init__(self, parent: Optional[QWidget] = None, screenshot_path: Optional[Path] = None,
                 car_folder: str = "", livery_sheet: Optional[Image.Image] = None):
        super().__init__(parent)
        self._car = (car_folder or "").strip()
        self._sheet = livery_sheet
        self._reference: Optional[Image.Image] = None
        self._ref_box = None
        self._ref_path: Optional[Path] = None
        self._compose_src: Optional[Image.Image] = None   # what compose_preview cuts from: screenshot or AI redraw
        self._restage_worker: Optional[RestageWorker] = None
        self.setWindowTitle(f"Preview from Screenshot  -  {PREVIEW_WIDTH} x {PREVIEW_HEIGHT}, transparent")
        self.setMinimumSize(980, 680)
        self.setAcceptDrops(True)
        self._src: Optional[Image.Image] = None
        self._src_path: Optional[Path] = None
        self._analysis: Optional[pb.CarAnalysis] = None
        self._worker: Optional[AnalyseWorker] = None
        self.result_image: Optional[Image.Image] = None
        self._box = None
        self._hints: Optional[pb.AIHints] = None   # the AI cut-out of this screenshot (reused: no second request)
        self._redrawn = False                      # the result shows the AI redraw, not the cut-out
        self._recompose_timer = QTimer(self, singleShot=True, interval=90)
        self._recompose_timer.timeout.connect(self._recompose)
        self._build_ui()
        self._load_saved_reference()
        self._set_controls_enabled(False)
        if screenshot_path:
            self.load_screenshot(Path(screenshot_path))

    # UI ---------------------------------------------------------------------------------------
    def _build_ui(self):
        root = QVBoxLayout(self)

        top = QHBoxLayout()
        self.btn_open = QPushButton("📂 Open Screenshot...")
        self.btn_open.clicked.connect(self._choose_file)
        top.addWidget(self.btn_open)
        self.chk_ai = QCheckBox("Use AI (Gemini) to find the car")
        self.chk_ai.setChecked(bool(config.api_key) and bool(config.get("preview_use_ai", True)))
        self.chk_ai.toggled.connect(lambda on: (config.set("preview_use_ai", bool(on)), self._update_mode()))
        self.chk_ai.setToolTip("Uses your Gemini API key: finds the car, its outline, wheels and facing.\n"
                               "Without it the cut-out is done locally - draw a box around the car to help it.")
        top.addWidget(self.chk_ai)
        self.btn_reanalyse = QPushButton("↻ Redo AI cut-out")
        self.btn_reanalyse.clicked.connect(self._cut_out)
        top.addWidget(self.btn_reanalyse)
        self.btn_prompt = QPushButton("✎ AI prompt...")
        self.btn_prompt.setToolTip("See / edit the instruction sent to Gemini with your screenshot.")
        self.btn_prompt.clicked.connect(self._edit_prompt)
        top.addWidget(self.btn_prompt)
        top.addStretch(1)
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet("color:#8c96a5;")
        top.addWidget(self.lbl_status)
        root.addLayout(top)

        ref = QHBoxLayout()
        ref.addWidget(QLabel("<b>Reference</b>" + (f" <span style='color:#8c96a5'>({self._car})</span>"
                                                    if self._car else "") + ":"))
        self.ref_thumb = QLabel()
        self.ref_thumb.setFixedSize(120, round(120 * PREVIEW_HEIGHT / PREVIEW_WIDTH))
        self.ref_thumb.setStyleSheet("background:#121418; border:1px solid #2e323b; color:#6b7280; font-size:10px;")
        self.ref_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ref.addWidget(self.ref_thumb)
        self.lbl_ref = QLabel("none")
        self.lbl_ref.setStyleSheet("color:#8c96a5;")
        ref.addWidget(self.lbl_ref)
        self.btn_ref = QPushButton("Choose...")
        self.btn_ref.setToolTip("A preview of this same car to copy - e.g. the 3D-rendered preview of a skin pack\n"
                                "(PNG or DDS with a transparent background). Remembered for this car.")
        self.btn_ref.clicked.connect(self._choose_reference)
        ref.addWidget(self.btn_ref)
        self.btn_ref_clear = QPushButton("✕")
        self.btn_ref_clear.setToolTip("Stop using a reference for this car")
        self.btn_ref_clear.setFixedWidth(28)
        self.btn_ref_clear.clicked.connect(lambda: self._set_reference(None, remember=True))
        ref.addWidget(self.btn_ref_clear)
        self.chk_match = QCheckBox("Match its framing")
        self.chk_match.setChecked(bool(config.get("preview_match_reference", True)))
        self.chk_match.setToolTip("Puts the car exactly where the reference's car is (same size, same spot),\n"
                                  "instead of the automatic framing.")
        self.chk_match.toggled.connect(lambda on: (config.set("preview_match_reference", bool(on)), self._schedule()))
        ref.addWidget(self.chk_match)
        self.chk_ghost = QCheckBox("Ghost")
        self.chk_ghost.setToolTip("Shows the reference see-through over the result, to check they line up.")
        self.chk_ghost.toggled.connect(self._update_ghost)
        ref.addWidget(self.chk_ghost)
        ref.addStretch(1)
        self.btn_restage = QPushButton("✨ Redraw like reference (AI)")
        self.btn_restage.setToolTip(
            "One Nano Banana 3 request: the reference (sent grey, as a pose guide), your screenshot and the\n"
            "livery sheet go in; the car comes back drawn from the reference's camera angle with your livery,\n"
            "on a transparent background. Check logos and text afterwards - it is still an AI drawing.")
        self.btn_restage.setStyleSheet("QPushButton{background:#2f3b2c;border:1px solid #4b6b3f;color:#a5d6a7;"
                                       "padding:4px 10px;}QPushButton:disabled{background:#2a2d34;color:#666;"
                                       "border-color:#3a3e47;}")
        self.btn_restage.clicked.connect(self._restage)
        ref.addWidget(self.btn_restage)
        self.btn_restage_prompt = QPushButton("✎")
        self.btn_restage_prompt.setToolTip("See / edit the instruction sent with 'Redraw like reference'.")
        self.btn_restage_prompt.setFixedWidth(28)
        self.btn_restage_prompt.clicked.connect(self._edit_restage_prompt)
        ref.addWidget(self.btn_restage_prompt)
        root.addLayout(ref)

        mid = QHBoxLayout()
        left = QVBoxLayout()
        self.lbl_hint = QLabel()
        self.lbl_hint.setWordWrap(True)
        left.addWidget(self.lbl_hint)
        self.shot_view = ScreenshotView()
        self.shot_view.boxDrawn.connect(self._on_box_drawn)
        left.addWidget(self.shot_view, 1)
        mid.addLayout(left, 3)

        ctrl = QGroupBox("Fine-tune")
        form = QFormLayout(ctrl)
        self.sld_rot, self.lbl_rot = self._slider(-150, 150, 0, form, "Rotation", lambda v: f"{v / 10:+.1f}°")
        self.sld_scale, self.lbl_scale = self._slider(50, 150, 100, form, "Size", lambda v: f"{v}%")
        self.sld_x, self.lbl_x = self._slider(-300, 300, 0, form, "Left / right", lambda v: f"{v / 10:+.1f}%")
        self.sld_y, self.lbl_y = self._slider(-300, 300, 0, form, "Up / down", lambda v: f"{v / 10:+.1f}%")
        self.sld_soft, self.lbl_soft = self._slider(0, 40, 10, form, "Edge softness", lambda v: f"{v / 10:.1f}px")
        self.chk_mirror = QCheckBox("Mirror (flip left/right)")
        self.chk_mirror.setToolTip("Makes the car face the other way. Careful: lettering and numbers get mirrored too.")
        self.chk_mirror.toggled.connect(self._schedule)
        form.addRow(self.chk_mirror)
        self.chk_fill = QCheckBox("Fill windows / enclosed gaps")
        self.chk_fill.setChecked(True)
        self.chk_fill.setToolTip(
            "Makes holes that are completely surrounded by the car solid again, using the screenshot's own pixels:\n"
            "windows, gaps between rim spokes. Switched on automatically for closed cars; switch it off for open\n"
            "cars and roll cages where you want to see through the gaps.")
        self.chk_fill.toggled.connect(self._schedule)
        form.addRow(self.chk_fill)
        self.btn_reset = QPushButton("Reset to automatic")
        self.btn_reset.clicked.connect(self._reset_params)
        form.addRow(self.btn_reset)
        self.lbl_info = QLabel("")
        self.lbl_info.setWordWrap(True)
        self.lbl_info.setStyleSheet("color:#8c96a5; font-size:11px;")
        form.addRow(self.lbl_info)
        mid.addWidget(ctrl, 2)
        root.addLayout(mid, 3)

        res_head = QHBoxLayout()
        res_head.addWidget(QLabel(f"<b>In-game preview</b> &nbsp;<span style='color:#8c96a5'>"
                                  f"{PREVIEW_WIDTH} x {PREVIEW_HEIGHT} PNG, transparent background</span>"))
        res_head.addStretch(1)
        res_head.addWidget(QLabel("Show on:"))
        self.cmb_bg = QComboBox()
        self.cmb_bg.addItems(PreviewView.BACKGROUNDS)
        res_head.addWidget(self.cmb_bg)
        root.addLayout(res_head)
        self.result_view = PreviewView()
        self.cmb_bg.currentIndexChanged.connect(self.result_view.set_background)
        root.addWidget(self.result_view, 2)

        btns = QHBoxLayout()
        btns.addStretch(1)
        self.btn_save = QPushButton("💾 Save PNG...")
        self.btn_save.clicked.connect(self._save_png)
        btns.addWidget(self.btn_save)
        self.btn_use = QPushButton("✔ Use as In-Game Preview")
        self.btn_use.setStyleSheet("QPushButton{background:#2e7d32;color:white;padding:6px 14px;font-weight:bold;}"
                                   "QPushButton:disabled{background:#2a2d34;color:#666;}")
        self.btn_use.clicked.connect(self._use)
        btns.addWidget(self.btn_use)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.reject)
        btns.addWidget(btn_close)
        root.addLayout(btns)

    def _slider(self, lo, hi, val, form, label, fmt):
        row = QHBoxLayout()
        s = QSlider(Qt.Orientation.Horizontal)
        s.setRange(lo, hi)
        s.setValue(val)
        s.setProperty("default", val)
        lbl = QLabel(fmt(val))
        lbl.setMinimumWidth(52)
        s.valueChanged.connect(lambda v: (lbl.setText(fmt(v)), self._schedule()))
        row.addWidget(s, 1)
        row.addWidget(lbl)
        holder = QWidget()
        holder.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        form.addRow(label, holder)
        return s, lbl

    def _set_controls_enabled(self, on: bool):
        for w in (self.sld_rot, self.sld_scale, self.sld_x, self.sld_y, self.sld_soft, self.chk_mirror, self.chk_fill,
                  self.btn_reset, self.btn_save, self.btn_use):
            w.setEnabled(on)
        self._update_restage_enabled()
        self._update_mode()

    def _one_step(self) -> bool:
        """A reference to copy and a key to ask with: a screenshot goes straight to the redraw."""
        return self._reference is not None and bool(config.api_key)

    def _update_mode(self):
        """The hint above the screenshot and the cut-out button, for with / without a reference."""
        one = self._one_step()
        self.lbl_hint.setText("<b>Screenshot</b> &nbsp;<span style='color:#8c96a5'>" + (
            "Open one and the AI draws the preview straight away, like the reference (one request). Want the exact "
            "game picture instead? Click 'Cut out instead' - a box around the car is optional."
            if one else
            "Drag a box around the car - the AI cuts it out (one request) and everything outside the box is dropped. "
            "Redraw the box any time to trim again, no new request (Esc cancels).") + "</span>")
        instead = one and (self._redrawn or self._hints is None)
        self.btn_reanalyse.setText("✂ Cut out instead" if instead else "↻ Redo AI cut-out")
        self.btn_reanalyse.setToolTip(
            "Uses the car exactly as it looks in the screenshot, without its background, instead of the AI redraw.\n"
            + ("Already made for this screenshot - no new request." if self._hints is not None else "One request.")
            if instead else
            "Asks Gemini again (one request) - use it when the green-screen came back poor.")
        boxless = one and self.chk_ai.isChecked()
        self.btn_reanalyse.setEnabled(self._src is not None and not self._busy() and (self._box is not None or boxless))

    def _cut_out(self):
        self._analyse(fresh=not (self._one_step() and self._redrawn), box_hint=self._box)

    def _busy(self) -> bool:
        return any(w is not None and w.isRunning() for w in (self._worker, self._restage_worker))

    def _update_restage_enabled(self):
        ok = self._src is not None and self._reference is not None and bool(config.api_key) and not self._busy()
        self.btn_restage.setEnabled(ok)
        if not config.api_key:
            self.btn_restage.setToolTip("Needs your Gemini API key (Settings).")

    def _on_idle(self):
        self._update_restage_enabled()
        self._update_mode()

    # reference --------------------------------------------------------------------------------
    def _saved_references(self) -> dict:
        refs = config.get("preview_reference_by_car", {}) or {}
        return dict(refs) if isinstance(refs, dict) else {}

    def _load_saved_reference(self):
        path = self._saved_references().get(self._car) if self._car else None
        if path and Path(path).is_file():
            try:
                self._set_reference(Path(path), remember=False)
                return
            except Exception as e:
                print(f"[PreviewDialog] saved reference {path} could not be opened: {e}")
        self._set_reference(None, remember=False)

    def _choose_reference(self):
        start = ""
        if self._ref_path is not None:
            start = str(self._ref_path.parent)
        elif self._car:
            car_dir = Path(config.ams2_overrides_path) / self._car
            start = str(car_dir) if car_dir.is_dir() else ""
        path, _ = QFileDialog.getOpenFileName(self, "Choose a Reference Preview", start,
                                              "Previews (*.png *.dds *.webp *.jpg *.jpeg);;All Files (*.*)")
        if not path:
            return
        try:
            self._set_reference(Path(path), remember=True)
        except Exception as e:
            QMessageBox.critical(self, "Could not open", f"Failed to open the reference:\n{e}")
            return
        if self._ref_box is None:
            QMessageBox.information(
                self, "No transparent background",
                "This reference has no transparent background, so the app can't tell where its car is:\n"
                "'Match its framing' is off for it. It still works as a pose guide for 'Redraw like reference'.")

    def _set_reference(self, path: Optional[Path], remember: bool):
        if path is None:
            self._reference, self._ref_box, self._ref_path = None, None, None
        else:
            img = pb.load_reference(path)
            self._reference, self._ref_box, self._ref_path = img, pb.reference_box(img), path
        if remember and self._car:
            refs = self._saved_references()
            if path is None:
                refs.pop(self._car, None)
            else:
                refs[self._car] = str(path)
            config.set("preview_reference_by_car", refs)
        if self._reference is None:
            self.ref_thumb.setPixmap(QPixmap())
            self.ref_thumb.setText("no reference")
            self.lbl_ref.setText("none" if self._car else "none (no car selected - won't be remembered)")
        else:
            from src.core.image_processor import ImageProcessor
            flat = ImageProcessor.flatten_on(self._reference, (18, 20, 24)).convert("RGB")
            self.ref_thumb.setPixmap(pil_to_qpixmap(flat).scaled(
                self.ref_thumb.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
            self.lbl_ref.setText(path.name + ("" if self._ref_box else "  (no transparency - framing off)"))
        for w in (self.chk_match, self.chk_ghost, self.btn_ref_clear):
            w.setEnabled(self._reference is not None)
        self.chk_match.setEnabled(self._ref_box is not None)
        self._update_restage_enabled()
        self._update_mode()
        if remember and self._one_step() and self._src is not None and not self._busy():
            self.lbl_status.setText("Click 'Redraw like reference' to use it on this screenshot.")
        self._update_ghost()
        self._schedule()

    def _update_ghost(self, *_):
        self.result_view.set_ghost(self._reference if (self._reference is not None and self.chk_ghost.isChecked())
                                   else None)

    # AI redraw like the reference -------------------------------------------------------------
    def _restage(self):
        if self._src is None or self._reference is None or self._busy():
            return
        self._set_controls_enabled(False)
        self.btn_open.setEnabled(False)
        self.btn_restage.setEnabled(False)
        self.btn_reanalyse.setEnabled(False)
        self.lbl_status.setText("Redrawing like the reference...")
        self._restage_worker = RestageWorker(self._src, self._reference, self._sheet, parent=self)
        self._restage_worker.progress.connect(self.lbl_status.setText)
        self._restage_worker.done.connect(self._on_restaged)
        self._restage_worker.failed.connect(self._on_restage_failed)
        self._restage_worker.finished.connect(self._on_idle)
        self._restage_worker.start()

    def _on_restaged(self, car: Image.Image, info: str):
        src, analysis = pb.analysis_from_render(car)
        self._compose_src = src
        self._analysis = analysis
        self._redrawn = True
        self.shot_view.set_analysis(None)
        self._reset_sliders()
        self.chk_fill.blockSignals(True)
        self.chk_fill.setChecked(False)
        self.chk_fill.blockSignals(False)
        self.btn_open.setEnabled(True)
        self._set_controls_enabled(True)
        self.lbl_info.setText(f"AI redraw like the reference: {info}.\nCheck the logos and lettering against your "
                              "livery - 'Cut out instead' uses the game's own picture.")
        self.lbl_status.setText("Done - compare with the ghost, fine-tune if needed.")
        self._recompose()

    def _on_restage_failed(self, msg: str):
        self.btn_open.setEnabled(True)
        self._set_controls_enabled(self._analysis is not None)
        self.lbl_status.setText("Redraw failed.")
        QMessageBox.warning(self, "Couldn't redraw the car", msg[:600])

    def _edit_restage_prompt(self):
        from PySide6.QtWidgets import QDialogButtonBox, QPlainTextEdit
        d = QDialog(self)
        d.setWindowTitle("'Redraw like reference' prompt")
        d.resize(700, 460)
        lay = QVBoxLayout(d)
        lay.addWidget(QLabel("Sent with the pose guide (reference in grey), your screenshot and the livery sheet."))
        edit = QPlainTextEdit(pb.restage_prompt())
        lay.addWidget(edit, 1)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
                              | QDialogButtonBox.StandardButton.RestoreDefaults)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        bb.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(
            lambda: edit.setPlainText(pb.RESTAGE_PROMPT))
        lay.addWidget(bb)
        if d.exec():
            text = edit.toPlainText().strip()
            config.set("restage_prompt", "" if text == pb.RESTAGE_PROMPT.strip() else text)

    # loading ----------------------------------------------------------------------------------
    def _choose_file(self):
        start = config.get("last_screenshot_dir", "") or ""
        path, _ = QFileDialog.getOpenFileName(self, "Open AMS2 Screenshot", start, SCREENSHOT_FILTER)
        if path:
            self.load_screenshot(Path(path))

    def load_screenshot(self, path: Path):
        if self._busy():            # its answer would land on the new screenshot
            self.lbl_status.setText("Still working on the last one - open this one when it's done.")
            return
        try:
            img = load_any_image(path).convert("RGB")
        except Exception as e:
            QMessageBox.critical(self, "Could not open", f"Failed to open the screenshot:\n{e}")
            return
        config.set("last_screenshot_dir", str(path.parent))
        self._src = img
        self._src_path = path
        self._analysis = None
        self._compose_src = None
        self.shot_view.set_image(img)
        self.result_view.set_image(None)
        self._reset_sliders()
        self._box = None
        self._hints = None
        self._redrawn = False
        self.result_image = None
        self.lbl_info.setText("")
        self.lbl_status.setText("Draw a box around the car to cut it out.")
        self._set_controls_enabled(False)
        if self._one_step():
            self._restage()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for url in e.mimeData().urls():
            p = Path(url.toLocalFile())
            if p.is_file():
                self.load_screenshot(p)
                return

    # analysis ---------------------------------------------------------------------------------
    def _analyse(self, fresh: bool, box_hint=None):
        if self._src is None or self._busy():
            return
        if box_hint is None and not (self._one_step() and self.chk_ai.isChecked()):
            self.lbl_status.setText("Draw a box around the car first.")
            return
        # the AI green-screen of this screenshot is reused when only the box changes (no new request)
        hints = None if fresh else self._hints
        self._set_controls_enabled(False)
        self.btn_open.setEnabled(False)
        self.btn_reanalyse.setEnabled(False)
        self.lbl_status.setText("Analysing...")
        self._worker = AnalyseWorker(self._src, self.chk_ai.isChecked(), box_hint=box_hint, ai_hints=hints, parent=self)
        self._worker.progress.connect(self.lbl_status.setText)
        self._worker.done.connect(self._on_analysis)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._on_idle)
        self._worker.start()

    def _edit_prompt(self):
        from PySide6.QtWidgets import QDialogButtonBox, QPlainTextEdit
        d = QDialog(self)
        d.setWindowTitle("Green-screen prompt sent to Gemini")
        d.resize(640, 360)
        lay = QVBoxLayout(d)
        lay.addWidget(QLabel("Sent with your screenshot. Every pixel Gemini paints green becomes transparent."))
        edit = QPlainTextEdit(pb.green_screen_prompt())
        lay.addWidget(edit, 1)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
                              | QDialogButtonBox.StandardButton.RestoreDefaults)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        bb.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(
            lambda: edit.setPlainText(pb.GREEN_SCREEN_PROMPT))
        lay.addWidget(bb)
        if d.exec():
            text = edit.toPlainText().strip()
            config.set("green_screen_prompt", "" if text == pb.GREEN_SCREEN_PROMPT.strip() else text)
            self.lbl_status.setText("Prompt saved - click 'Redo AI cut-out' to use it.")

    def _on_box_drawn(self, box):
        # First box on a screenshot -> one AI request (whole screenshot green-screened). Redrawing the box
        # only re-trims that result: anything outside the box is dropped. No extra request.
        # With a reference the result is the redraw: a box alone never sends anything, the button does.
        self._box = box
        self.shot_view.set_box(box)
        if self._one_step() and self._hints is None and self.chk_ai.isChecked():
            self._update_mode()
            if not self._busy():
                self.lbl_status.setText("Box set - click 'Cut out instead' to use it.")
            return
        self._analyse(fresh=False, box_hint=box)

    def _on_analysis(self, analysis: "pb.CarAnalysis"):
        self._analysis = analysis
        self._hints = analysis.ai if analysis.ai is not None and analysis.ai.matte is not None else None
        self._redrawn = False
        self._compose_src = self._src
        if analysis.closed_cockpit is not None:
            self.chk_fill.blockSignals(True)
            self.chk_fill.setChecked(bool(analysis.closed_cockpit))
            self.chk_fill.blockSignals(False)
        self.btn_open.setEnabled(True)
        self._set_controls_enabled(True)
        self.shot_view.set_analysis(analysis)
        facing = {"left": "left", "right": "right", "toward": "the camera",
                  "away": "away from the camera"}.get(analysis.facing, "")
        bits = [f"Found with: {analysis.method}." + (f" Car faces {facing}." if facing else "")]
        bits += analysis.notes
        self.lbl_info.setText("\n".join(bits))
        self.lbl_status.setText("Done - fine-tune if needed.")
        self._recompose()

    def _on_failed(self, msg: str):
        self.btn_open.setEnabled(True)
        self._set_controls_enabled(self._analysis is not None)
        self.lbl_status.setText("Failed.")
        QMessageBox.warning(self, "Couldn't build the preview",
                            f"{msg}\n\nTry drawing a box around the car on the screenshot.")

    # composition ------------------------------------------------------------------------------
    def params(self) -> pb.PreviewParams:
        return pb.PreviewParams(
            rotation=self.sld_rot.value() / 10.0,
            scale=self.sld_scale.value() / 100.0,
            offset_x=self.sld_x.value() / 1000.0,
            offset_y=self.sld_y.value() / 1000.0,
            mirror=self.chk_mirror.isChecked(),
            edge_softness=self.sld_soft.value() / 10.0,
            fill_gaps=self.chk_fill.isChecked(),
            fit_box=self._ref_box if (self._ref_box is not None and self.chk_match.isChecked()) else None,
        )

    def _schedule(self, *_):
        if self._analysis is not None:
            self._recompose_timer.start()

    def _recompose(self):
        src = self._compose_src if self._compose_src is not None else self._src
        if src is None or self._analysis is None:
            return
        self.result_image = pb.compose_preview(src, self._analysis, self.params())
        self.result_view.set_image(self.result_image)

    def _reset_sliders(self):
        for sl in (self.sld_rot, self.sld_scale, self.sld_x, self.sld_y, self.sld_soft):
            sl.setValue(sl.property("default"))  # also refreshes the value labels
        self.chk_mirror.setChecked(False)

    def _reset_params(self):
        for s in (self.sld_rot, self.sld_scale, self.sld_x, self.sld_y, self.sld_soft):
            s.blockSignals(True)
            s.setValue(s.property("default"))
            s.blockSignals(False)
        self.lbl_rot.setText("+0.0°"); self.lbl_scale.setText("100%")
        self.lbl_x.setText("+0.0%"); self.lbl_y.setText("+0.0%"); self.lbl_soft.setText("1.0px")
        self.chk_mirror.setChecked(False)
        self.chk_fill.setChecked(self._analysis is None or self._analysis.closed_cockpit is not False)
        self._recompose()

    # output -----------------------------------------------------------------------------------
    def _save_png(self):
        if self.result_image is None:
            return
        start_dir = config.get("last_preview_dir", "") or (str(self._src_path.parent) if self._src_path else "")
        stem = (self._src_path.stem if self._src_path else "livery") + "_preview.png"
        path, _ = QFileDialog.getSaveFileName(self, "Save Preview PNG", str(Path(start_dir) / stem), "PNG (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        self.result_image.save(path, format="PNG")
        config.set("last_preview_dir", str(Path(path).parent))
        self.lbl_status.setText(f"Saved {Path(path).name}")

    def _use(self):
        if self.result_image is None:
            return
        self.accept()

    def done(self, result: int):
        # a Gemini request can't be cancelled - let it finish in the background instead of killing the thread
        for w in (self._worker, self._restage_worker):
            if w is not None and w.isRunning():
                for sig in (w.progress, w.done, w.failed, w.finished):
                    try:
                        sig.disconnect()
                    except (RuntimeError, TypeError):
                        pass
                w.setParent(None)
                _RUNNING.add(w)
                w.finished.connect(lambda w=w: _RUNNING.discard(w))
        super().done(result)


_RUNNING: set = set()  # workers outliving their dialog
