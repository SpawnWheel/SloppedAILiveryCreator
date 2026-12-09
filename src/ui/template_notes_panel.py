"""
Template Notes tab: guide marks for the AI, saved per template.

  * "This way up" arrow - drag it from the sidebar onto a panel; drag the round handle at its tip to turn it.
  * Note               - drag it onto the sheet and type a short note.

Both are drawn onto Image 1 when the livery is generated, and the prompt tells the model to use them as guidance
only - never to paint them into the result (see src/core/template_notes.py).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from PIL import Image
from PySide6.QtCore import QMimeData, QPoint, QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import (QColor, QDrag, QFont, QFontMetricsF, QPainter, QPainterPath, QPen, QPixmap, QPolygonF,
                           QTransform)
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPlainTextEdit, QPushButton, QScrollArea, QSplitter, QVBoxLayout, QWidget)

from src.core import template_notes as tn
from src.ui.editor.theme import ACCENT, BORDER, EDITOR_QSS, PANEL, PASTEBOARD, TEXT, TEXT_DIM
from src.ui.qt_image import pil_to_qimage

MIME = "application/x-ams2-template-mark"


def _qc(rgb, a: int = 255) -> QColor:
    return QColor(int(rgb[0]), int(rgb[1]), int(rgb[2]), a)


# ----------------------------------------------------------------------------------------------
# Worker
# ----------------------------------------------------------------------------------------------

class _AnalyseWorker(QThread):
    done = Signal(object, object)   # (analysis or None, guide PIL image or None)

    def __init__(self, img: Image.Image):
        super().__init__()
        self.img = img

    def run(self):
        try:
            from src.core import template_fit

            an = template_fit.analyse_template(self.img)
            guide = template_fit.render_ai_guide(self.img, an) if an is not None else None
            self.done.emit(an, guide)
        except Exception as e:
            print(f"[TemplateNotes] analysis failed: {e}")
            self.done.emit(None, None)


# ----------------------------------------------------------------------------------------------
# Sidebar tiles you drag onto the sheet
# ----------------------------------------------------------------------------------------------

def _tile_pixmap(kind: str, size: int = 44) -> QPixmap:
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    if kind == "arrow":
        shape = tn.arrow_shape(tn.UpArrow((0.5, 0.56)), (size, size))
        k = 0.85 / tn.ARROW_LENGTH   # arrow_shape scales by ARROW_LENGTH; blow it up to fill the tile
        c = QPointF(size / 2, size * 0.56)
        poly = QPolygonF([c + (QPointF(x, y) - c) * k for x, y in shape])
        p.setPen(QPen(_qc(tn.ARROW_EDGE), 1.5))
        p.setBrush(_qc(tn.ARROW_COLOUR))
        p.drawPolygon(poly)
    else:
        r = QRectF(4, 8, size - 8, size - 16)
        p.setPen(QPen(_qc(tn.NOTE_EDGE), 1.5))
        p.setBrush(_qc(tn.NOTE_FILL))
        p.drawRect(r)
        p.setPen(QPen(QColor(0, 0, 0, 170), 2))
        for i in range(3):
            y = r.top() + 7 + i * 7
            p.drawLine(QPointF(r.left() + 5, y), QPointF(r.right() - (12 if i == 2 else 5), y))
    p.end()
    return pm


class MarkTile(QFrame):
    """A draggable source tile. Click (without dragging) = add one in the middle of the view."""

    clicked = Signal(str)

    def __init__(self, kind: str, title: str, subtitle: str, parent=None):
        super().__init__(parent)
        self.kind = kind
        self._press: Optional[QPoint] = None
        self.setObjectName("MarkTile")
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Drag onto the template")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        icon = QLabel()
        icon.setPixmap(_tile_pixmap(kind))
        lay.addWidget(icon)
        text = QLabel(f"<b>{title}</b><br><span style='color:{TEXT_DIM}'>{subtitle}</span>")
        text.setWordWrap(True)
        lay.addWidget(text, 1)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._press = e.position().toPoint()

    def mouseMoveEvent(self, e):
        if self._press is None or (e.position().toPoint() - self._press).manhattanLength() < 6:
            return
        self._press = None
        mime = QMimeData()
        mime.setData(MIME, self.kind.encode())
        drag = QDrag(self)
        drag.setMimeData(mime)
        pm = _tile_pixmap(self.kind, 40)
        drag.setPixmap(pm)
        drag.setHotSpot(QPoint(pm.width() // 2, pm.height() // 2))
        drag.exec(Qt.DropAction.CopyAction)

    def mouseReleaseEvent(self, e):
        if self._press is not None and e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.kind)
        self._press = None


# ----------------------------------------------------------------------------------------------
# The sheet view
# ----------------------------------------------------------------------------------------------

class NotesCanvas(QWidget):
    """The template's layout map with the arrows and notes on top. Selection is ("arrow" | "note", index)."""

    changed = Signal()                 # something moved / turned / was added or deleted
    selectionChanged = Signal()
    dropped = Signal(str, float, float)   # kind, fraction x, y
    editNoteRequested = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(320, 320)
        self.pix: Optional[QPixmap] = None
        self.img_size = (1, 1)
        self.analysis = None
        self.notes: Optional[tn.TemplateNotes] = None
        self.sel: Optional[Tuple[str, int]] = None
        self._scale = 1.0
        self._offset = QPointF(0, 0)
        self._user_view = False
        self._drag_mode: Optional[str] = None       # "move" | "rotate" | "pan"
        self._drag_from = QPointF()
        self._drag_orig = None
        self._moved = False
        self._hover_panel = -1
        self._panel_paths: dict = {}
        self._note_rects: list = []                 # image-px QRectF per note (from the last paint)
        self._message = "Load a template in the AI Generation tab."

    # ------------------------------------------------------------------ data
    def set_image(self, img: Optional[Image.Image]) -> None:
        if img is None:
            self.pix = None
            self.img_size = (1, 1)
        else:
            self.pix = QPixmap.fromImage(pil_to_qimage(img.convert("RGB"), premultiplied=False))
            self.img_size = img.size
        self._user_view = False
        self._fit()
        self.update()

    def set_analysis(self, analysis) -> None:
        self.analysis = analysis
        self._panel_paths.clear()
        self._hover_panel = -1
        self.update()

    def set_message(self, text: str) -> None:
        self._message = text
        self.update()

    def select(self, sel: Optional[Tuple[str, int]]) -> None:
        if sel != self.sel:
            self.sel = sel
            self.selectionChanged.emit()
        self.update()

    def view_centre(self) -> Tuple[float, float]:
        f = self.to_frac(QPointF(self.width() / 2, self.height() / 2))
        return (float(np.clip(f[0], 0.05, 0.95)), float(np.clip(f[1], 0.05, 0.95)))

    # ------------------------------------------------------------------ view transform
    def _fit(self) -> None:
        W, H = self.img_size
        if W <= 1 or self.width() < 10:
            return
        m = 12
        s = min((self.width() - 2 * m) / W, (self.height() - 2 * m - 22) / H)
        self._scale = max(0.01, s)
        self._offset = QPointF((self.width() - W * self._scale) / 2, (self.height() - 22 - H * self._scale) / 2)

    def resizeEvent(self, e):
        if not self._user_view:
            self._fit()
        super().resizeEvent(e)

    def to_img(self, p: QPointF) -> QPointF:
        return QPointF((p.x() - self._offset.x()) / self._scale, (p.y() - self._offset.y()) / self._scale)

    def to_frac(self, p: QPointF) -> Tuple[float, float]:
        q = self.to_img(p)
        return (q.x() / self.img_size[0], q.y() / self.img_size[1])

    def wheelEvent(self, e):
        if self.pix is None:
            return
        factor = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        pos = e.position()
        before = self.to_img(pos)
        self._scale = float(np.clip(self._scale * factor, 0.05, 20))
        self._offset = QPointF(pos.x() - before.x() * self._scale, pos.y() - before.y() * self._scale)
        self._user_view = True
        self.update()

    # ------------------------------------------------------------------ panels (highlight while placing arrows)
    def _panel_at(self, frac) -> int:
        return tn.panel_index_at(self.analysis, frac) if self.analysis is not None else -1

    def _panel_path(self, idx: int) -> Optional[QPainterPath]:
        if idx < 0 or self.analysis is None or self.analysis.labels is None:
            return None
        if idx not in self._panel_paths:
            from src.ui.editor.masks import mask_to_path

            labels = self.analysis.labels
            k = max(1, max(labels.shape) // 1024)
            small = labels[::k, ::k]
            m = (small == self.analysis.panel_ids[idx]).astype(np.uint8) * 255
            W, H = self.img_size
            t = QTransform.fromScale(W / small.shape[1], H / small.shape[0])
            self._panel_paths[idx] = t.map(mask_to_path(m))
        return self._panel_paths[idx]

    # ------------------------------------------------------------------ hit tests (image px)
    def _arrow_poly(self, a: tn.UpArrow) -> QPolygonF:
        return QPolygonF([QPointF(x, y) for x, y in tn.arrow_shape(a, self.img_size)])

    def _handle_radius(self) -> float:
        return 9.0 / self._scale

    def _hit(self, ip: QPointF) -> Optional[Tuple[str, int, str]]:
        """(kind, index, part) under an image-px point; part = 'tip' for the rotate handle of the selected arrow."""
        if self.notes is None:
            return None
        if self.sel and self.sel[0] == "arrow" and 0 <= self.sel[1] < len(self.notes.arrows):
            tip = tn.arrow_tip(self.notes.arrows[self.sel[1]], self.img_size)
            if math.hypot(ip.x() - tip[0], ip.y() - tip[1]) <= self._handle_radius() * 1.4:
                return ("arrow", self.sel[1], "tip")
        for i in range(len(self._note_rects) - 1, -1, -1):
            if self._note_rects[i].contains(ip):
                return ("note", i, "body")
        for i in range(len(self.notes.arrows) - 1, -1, -1):
            if self._arrow_poly(self.notes.arrows[i]).containsPoint(ip, Qt.FillRule.OddEvenFill):
                return ("arrow", i, "body")
        return None

    # ------------------------------------------------------------------ drag and drop from the sidebar
    def dragEnterEvent(self, e):
        if e.mimeData().hasFormat(MIME) and self.pix is not None:
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        if not e.mimeData().hasFormat(MIME):
            return
        e.acceptProposedAction()
        kind = bytes(e.mimeData().data(MIME)).decode()
        hp = self._panel_at(self.to_frac(e.position())) if kind == "arrow" else -1
        if hp != self._hover_panel:
            self._hover_panel = hp
            self.update()

    def dragLeaveEvent(self, _e):
        self._hover_panel = -1
        self.update()

    def dropEvent(self, e):
        if not e.mimeData().hasFormat(MIME):
            return
        kind = bytes(e.mimeData().data(MIME)).decode()
        fx, fy = self.to_frac(e.position())
        self._hover_panel = -1
        e.acceptProposedAction()
        if 0 <= fx <= 1 and 0 <= fy <= 1:
            self.dropped.emit(kind, fx, fy)
        self.setFocus()

    # ------------------------------------------------------------------ mouse
    def mousePressEvent(self, e):
        self.setFocus()
        if self.pix is None:
            return
        if e.button() == Qt.MouseButton.MiddleButton or (
                e.button() == Qt.MouseButton.LeftButton and e.modifiers() & Qt.KeyboardModifier.ControlModifier):
            self._drag_mode = "pan"
            self._drag_from = e.position()
            self._drag_orig = QPointF(self._offset)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if e.button() != Qt.MouseButton.LeftButton:
            return
        hit = self._hit(self.to_img(e.position()))
        if hit is None:
            self.select(None)
            return
        kind, idx, part = hit
        self.select((kind, idx))
        self._drag_mode = "rotate" if part == "tip" else "move"
        self._drag_from = e.position()
        item = self.notes.arrows[idx] if kind == "arrow" else self.notes.notes[idx]
        self._drag_orig = tuple(item.pos)
        self._moved = False

    def mouseMoveEvent(self, e):
        if self._drag_mode == "pan":
            self._offset = self._drag_orig + (e.position() - self._drag_from)
            self._user_view = True
            self.update()
            return
        if self._drag_mode in ("move", "rotate") and self.sel and self.notes is not None:
            kind, idx = self.sel
            W, H = self.img_size
            if self._drag_mode == "move":
                d = (e.position() - self._drag_from) / self._scale
                pos = (float(np.clip(self._drag_orig[0] + d.x() / W, 0, 1)),
                       float(np.clip(self._drag_orig[1] + d.y() / H, 0, 1)))
                if kind == "arrow":
                    self.notes.arrows[idx].pos = pos
                    self._hover_panel = self._panel_at(pos)
                else:
                    self.notes.notes[idx].pos = pos
            else:
                a = self.notes.arrows[idx]
                ip = self.to_img(e.position())
                ang = math.degrees(math.atan2(ip.x() - a.pos[0] * W, -(ip.y() - a.pos[1] * H))) % 360
                if not e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    ang = round(ang / 15.0) * 15 % 360
                a.angle = float(ang)
            self._moved = True
            self.update()
            return
        hit = self._hit(self.to_img(e.position())) if self.pix is not None else None
        if hit is None:
            self.setCursor(Qt.CursorShape.ArrowCursor)
        elif hit[2] == "tip":
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.SizeAllCursor)

    def mouseReleaseEvent(self, e):
        mode, self._drag_mode = self._drag_mode, None
        self._hover_panel = -1
        if mode == "pan":
            self.setCursor(Qt.CursorShape.ArrowCursor)
        elif mode in ("move", "rotate") and self._moved:
            self.changed.emit()
        self.update()

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            hit = self._hit(self.to_img(e.position()))
            if hit and hit[0] == "note":
                self.editNoteRequested.emit(hit[1])
                return
            if hit is None:
                self._user_view = False
                self._fit()
                self.update()

    def keyPressEvent(self, e):
        if self.notes is None or not self.sel:
            return super().keyPressEvent(e)
        kind, idx = self.sel
        k = e.key()
        if k in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_selected()
        elif kind == "arrow" and k == Qt.Key.Key_R:
            step = -90 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 90
            self.rotate_selected(step)
        elif kind == "arrow" and k in (Qt.Key.Key_BracketLeft, Qt.Key.Key_Minus):
            self.resize_selected(1 / 1.2)
        elif kind == "arrow" and k in (Qt.Key.Key_BracketRight, Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.resize_selected(1.2)
        elif kind == "note" and k in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_F2):
            self.editNoteRequested.emit(idx)
        elif k == Qt.Key.Key_Escape:
            self.select(None)
        else:
            super().keyPressEvent(e)

    # ------------------------------------------------------------------ edits
    def selected_arrow(self) -> Optional[tn.UpArrow]:
        if self.notes and self.sel and self.sel[0] == "arrow" and 0 <= self.sel[1] < len(self.notes.arrows):
            return self.notes.arrows[self.sel[1]]
        return None

    def rotate_selected(self, step: int) -> None:
        a = self.selected_arrow()
        if a is not None:
            a.angle = (round(a.angle / 90.0) * 90 + step) % 360   # snap to the next quarter turn
            self.changed.emit()
            self.update()

    def resize_selected(self, factor: float) -> None:
        a = self.selected_arrow()
        if a is not None:
            a.scale = float(np.clip(a.scale * factor, 0.3, 4.0))
            self.changed.emit()
            self.update()

    def delete_selected(self) -> None:
        if self.notes is None or not self.sel:
            return
        kind, idx = self.sel
        items = self.notes.arrows if kind == "arrow" else self.notes.notes
        if 0 <= idx < len(items):
            del items[idx]
            self.select(None)
            self.changed.emit()

    # ------------------------------------------------------------------ painting
    def paintEvent(self, _e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(PASTEBOARD))
        if self.pix is None:
            p.setPen(QColor(TEXT_DIM))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._message)
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.save()
        p.translate(self._offset)
        p.scale(self._scale, self._scale)
        p.drawPixmap(0, 0, self.pix)
        W, H = self.img_size
        lw = 1.0 / self._scale
        edge = max(2.0, 0.0016 * max(W, H))

        path = self._panel_path(self._hover_panel)
        if path is not None:
            p.fillPath(path, QColor(47, 143, 240, 70))
            p.setPen(QPen(QColor(ACCENT), 2 * lw))
            p.drawPath(path)

        self._note_rects = []
        notes = self.notes
        if notes is not None:
            # arrows
            for i, a in enumerate(notes.arrows):
                poly = self._arrow_poly(a)
                selected = self.sel == ("arrow", i)
                if selected:
                    halo = QPen(QColor(255, 255, 255), edge + 6 * lw)
                    halo.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                    p.setPen(halo)
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawPolygon(poly)
                p.setPen(QPen(_qc(tn.ARROW_EDGE), edge))
                p.setBrush(_qc(tn.ARROW_COLOUR))
                p.drawPolygon(poly)
                L = tn.ARROW_LENGTH * max(W, H) * a.scale
                tip = poly[3]
                ang = math.radians(a.angle)
                c = QPointF(tip.x() + math.sin(ang) * 0.28 * L, tip.y() - math.cos(ang) * 0.28 * L)
                self._outlined_text(p, c, "UP", max(10.0, 0.28 * L), _qc(tn.ARROW_COLOUR), edge)
                if selected:
                    r = self._handle_radius()
                    p.setPen(QPen(QColor(ACCENT), 2 * lw))
                    p.setBrush(QColor(255, 255, 255))
                    p.drawEllipse(tip, r, r)

            # notes (same layout as template_notes.draw_marks, so the editor shows what the AI gets)
            px = max(12.0, round(tn.NOTE_FONT * max(W, H)))
            f = QFont("Arial")
            f.setBold(True)
            f.setPixelSize(int(px))
            fm = QFontMetricsF(f)
            pad = max(4.0, px // 3)
            p.setFont(f)
            shown = 0
            for i, n in enumerate(notes.notes):
                empty = not n.text.strip()
                lines = ["(type a note)"] if empty else tn.note_label(shown, n.text)
                if not empty:
                    shown += 1
                line_h = fm.height() + px // 4
                bw = max(fm.horizontalAdvance(s) for s in lines) + 2 * pad
                bh = line_h * len(lines) - px // 4 + 2 * pad
                x = min(max(0.0, n.pos[0] * W), max(0.0, W - bw))
                y = min(max(0.0, n.pos[1] * H), max(0.0, H - bh))
                r = QRectF(x, y, bw, bh)
                self._note_rects.append(r)
                selected = self.sel == ("note", i)
                if selected:
                    p.setPen(QPen(QColor(255, 255, 255), edge + 6 * lw))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawRect(r)
                fill = _qc(tn.NOTE_FILL, 150 if empty else 255)
                p.setPen(QPen(_qc(tn.NOTE_EDGE), edge, Qt.PenStyle.DashLine if empty else Qt.PenStyle.SolidLine))
                p.setBrush(fill)
                p.drawRect(r)
                p.setPen(QColor(0, 0, 0, 140) if empty else _qc(tn.NOTE_TEXT))
                for k, s in enumerate(lines):
                    p.drawText(QPointF(x + pad, y + pad + fm.ascent() + k * line_h), s)
        p.restore()

        hint = ("Drag the arrow or note from the right onto the template · drag to move · drag the white handle to "
                "turn an arrow (Shift = free angle) · R = turn 90° · Del = delete · wheel = zoom · Ctrl+drag = pan")
        p.setPen(QColor(TEXT))
        p.fillRect(QRectF(0, self.height() - 22, self.width(), 22), QColor(20, 21, 24, 220))
        p.drawText(QRectF(8, self.height() - 22, self.width() - 16, 22),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, hint)

    @staticmethod
    def _outlined_text(p: QPainter, centre: QPointF, text: str, px: float, colour: QColor, edge: float) -> None:
        f = QFont("Arial")
        f.setBold(True)
        f.setPixelSize(max(1, int(px)))
        path = QPainterPath()
        path.addText(0, 0, f, text)
        br = path.boundingRect()
        path.translate(centre - br.center())
        p.setPen(QPen(QColor(0, 0, 0), edge * 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                      Qt.PenJoinStyle.RoundJoin))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(colour)
        p.drawPath(path)


# ----------------------------------------------------------------------------------------------
# Preview of exactly what the AI receives
# ----------------------------------------------------------------------------------------------

class _PreviewDialog(QDialog):
    def __init__(self, image: Image.Image, text: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("What the AI gets")
        self.resize(1100, 760)
        lay = QVBoxLayout(self)
        split = QSplitter(Qt.Orientation.Horizontal)
        pic = QLabel()
        pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pm = QPixmap.fromImage(pil_to_qimage(image.convert("RGB"), premultiplied=False))
        pic.setPixmap(pm.scaled(700, 700, Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation))
        split.addWidget(pic)
        txt = QPlainTextEdit(text or "(no notes - nothing extra is added to the prompt)")
        txt.setReadOnly(True)
        split.addWidget(txt)
        split.setSizes([700, 400])
        lay.addWidget(split, 1)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)


# ----------------------------------------------------------------------------------------------
# The tab
# ----------------------------------------------------------------------------------------------

SIDEBAR_QSS = EDITOR_QSS + f"""
QWidget#NotesSidebar {{ background: {PANEL}; }}
QLabel[step="true"] {{ color: #ffffff; font-size: 12px; font-weight: bold; padding-top: 6px; }}
QLabel[hint="true"] {{ color: {TEXT_DIM}; font-size: 11px; }}
QFrame#MarkTile {{ background: #1f2023; border: 1px solid {BORDER}; border-radius: 6px; }}
QFrame#MarkTile:hover {{ border: 1px solid {ACCENT}; }}
"""


def _step(text: str) -> QLabel:
    l = QLabel(text)
    l.setProperty("step", True)
    return l


def _hint(text: str) -> QLabel:
    l = QLabel(text)
    l.setProperty("hint", True)
    l.setWordWrap(True)
    return l


class TemplateNotesPanel(QWidget):
    notesChanged = Signal()
    statusMessage = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.template: Optional[Image.Image] = None
        self.template_name = ""
        self.notes: Optional[tn.TemplateNotes] = None
        self.analysis = None
        self._worker: Optional[_AnalyseWorker] = None
        self._build()

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        self.setStyleSheet(SIDEBAR_QSS)
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.canvas = NotesCanvas(self)
        self.canvas.changed.connect(self._save)
        self.canvas.selectionChanged.connect(self._on_selection)
        self.canvas.dropped.connect(self._add)
        self.canvas.editNoteRequested.connect(self._edit_note)
        root.addWidget(self.canvas, 1)

        side = QWidget()
        side.setObjectName("NotesSidebar")
        sl = QVBoxLayout(side)
        sl.setContentsMargins(12, 10, 12, 12)
        sl.setSpacing(8)

        self.lbl_title = QLabel("No template loaded")
        self.lbl_title.setStyleSheet("font-size: 13px; font-weight: bold; color: white;")
        self.lbl_title.setWordWrap(True)
        sl.addWidget(self.lbl_title)
        self.lbl_status = _hint("Load the car's template in the AI Generation tab. Notes are saved per template.")
        sl.addWidget(self.lbl_status)

        sl.addWidget(_step("Drag onto the template"))
        self.tile_arrow = MarkTile("arrow", "This way up", "Drop on a panel, point it at the top of that part")
        self.tile_note = MarkTile("note", "Note", "A short note for the AI about that area")
        for t in (self.tile_arrow, self.tile_note):
            t.clicked.connect(lambda kind: self._add(kind, *self.canvas.view_centre()))
            sl.addWidget(t)
        sl.addWidget(_hint("The AI sees these drawn on the template and is told to use them as guidance only - "
                           "never to paint them into the livery."))

        # selected item
        sl.addWidget(_step("Selected"))
        self.lbl_sel = _hint("Nothing selected. Click an arrow or note on the template.")
        sl.addWidget(self.lbl_sel)

        self.arrow_box = QWidget()
        ab = QHBoxLayout(self.arrow_box)
        ab.setContentsMargins(0, 0, 0, 0)
        ab.setSpacing(4)
        for text, tip, fn in (("⟲ 90°", "Turn anticlockwise (Shift+R)", lambda: self.canvas.rotate_selected(-90)),
                              ("⟳ 90°", "Turn clockwise (R)", lambda: self.canvas.rotate_selected(90)),
                              ("−", "Smaller ([)", lambda: self.canvas.resize_selected(1 / 1.2)),
                              ("+", "Bigger (])", lambda: self.canvas.resize_selected(1.2))):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            ab.addWidget(b)
        sl.addWidget(self.arrow_box)

        self.edit_note = QLineEdit()
        self.edit_note.setPlaceholderText("Type the note, e.g. \"this is the roof\"")
        self.edit_note.setMaxLength(tn.MAX_NOTE_CHARS)
        self.edit_note.textEdited.connect(self._note_text_edited)
        self.edit_note.editingFinished.connect(self._save)
        sl.addWidget(self.edit_note)

        self.btn_delete = QPushButton("🗑 Delete")
        self.btn_delete.setToolTip("Delete the selected arrow or note (Del)")
        self.btn_delete.clicked.connect(self.canvas.delete_selected)
        sl.addWidget(self.btn_delete)

        sl.addSpacing(6)
        row = QHBoxLayout()
        self.btn_preview = QPushButton("👁 Preview what the AI gets")
        self.btn_preview.setToolTip("Image 1 exactly as it is sent, and the text added to the prompt")
        self.btn_preview.clicked.connect(self._preview)
        row.addWidget(self.btn_preview, 1)
        sl.addLayout(row)
        self.btn_clear = QPushButton("Clear all")
        self.btn_clear.clicked.connect(self._clear_all)
        sl.addWidget(self.btn_clear)
        sl.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        side.setMaximumWidth(300)
        scroll.setFixedWidth(312)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        root.addWidget(scroll)
        self._refresh()

    # ------------------------------------------------------------------ template
    def set_template(self, img: Optional[Image.Image], name: str = "") -> None:
        self.template = img
        self.template_name = name
        self.analysis = None
        self.canvas.set_analysis(None)
        self.canvas.sel = None
        if img is None:
            self.notes = None
            self.canvas.notes = None
            self.canvas.set_image(None)
            self.lbl_title.setText("No template loaded")
            self._refresh()
            return
        self.notes = tn.notes_for(img, name)
        self.canvas.notes = self.notes
        self.canvas.set_image(img)
        self.lbl_title.setText(f"📐 {name or 'Template'}")
        self._worker = _AnalyseWorker(img)
        self._worker.done.connect(self._on_analysed)
        self._worker.start()
        self._refresh()

    def _on_analysed(self, analysis, guide) -> None:
        if self.sender() is not self._worker:
            return
        self.analysis = analysis
        if guide is not None:
            self.canvas.set_image(guide)   # same size as the template, so fractions still line up
        self.canvas.set_analysis(analysis)
        self._refresh()

    def summary(self) -> str:
        return self.notes.summary() if self.notes is not None else ""

    # ------------------------------------------------------------------ edits
    def _add(self, kind: str, fx: float, fy: float) -> None:
        if self.notes is None:
            self.statusMessage.emit("Load a template in the AI Generation tab first.")
            return
        if kind == "arrow":
            self.notes.arrows.append(tn.UpArrow((fx, fy), float(self._guess_angle((fx, fy)))))
            self.canvas.select(("arrow", len(self.notes.arrows) - 1))
            self._save()
        else:
            self.notes.notes.append(tn.Note((fx, fy), ""))
            self.canvas.select(("note", len(self.notes.notes) - 1))
            self.canvas.update()
            self._edit_note(len(self.notes.notes) - 1)

    def _guess_angle(self, pos) -> int:
        """A new arrow on a panel whose placeholder number is rotated starts pointing the same way."""
        if self.analysis is None:
            return 0
        idx = tn.panel_index_at(self.analysis, pos)
        for m in getattr(self.analysis, "markers", []) or []:
            if idx >= 0 and m.panel == idx and m.rotation is not None:
                return int(m.rotation)
        return 0

    def _edit_note(self, idx: int) -> None:
        if self.notes is None or not (0 <= idx < len(self.notes.notes)):
            return
        self.canvas.select(("note", idx))
        self.edit_note.setFocus()
        self.edit_note.selectAll()

    def _note_text_edited(self, text: str) -> None:
        sel = self.canvas.sel
        if self.notes is not None and sel and sel[0] == "note" and 0 <= sel[1] < len(self.notes.notes):
            self.notes.notes[sel[1]].text = text
            self.canvas.update()

    def _drop_empty_notes(self) -> None:
        """Notes left without text are removed when they lose the selection."""
        if self.notes is None:
            return
        sel = self.canvas.sel
        keep = [n for i, n in enumerate(self.notes.notes) if n.text.strip() or sel == ("note", i)]
        if len(keep) != len(self.notes.notes):
            cur = self.notes.notes[sel[1]] if sel and sel[0] == "note" else None
            self.notes.notes = keep
            if cur is not None:
                self.canvas.sel = ("note", keep.index(cur))
            self._save()

    def _clear_all(self) -> None:
        if self.notes is None or (not self.notes.arrows and not self.notes.notes):
            return
        if QMessageBox.question(self, "Template Notes", "Remove every arrow and note from this template?") \
                != QMessageBox.StandardButton.Yes:
            return
        self.notes.arrows.clear()
        self.notes.notes.clear()
        self.canvas.select(None)
        self._save()

    def _save(self) -> None:
        if self.template is None or self.notes is None:
            return
        try:
            tn.save_notes(self.template, self.notes)
        except Exception as e:
            QMessageBox.warning(self, "Template Notes", f"Couldn't save the notes:\n{e}")
            return
        self.notesChanged.emit()
        self._refresh()

    def _preview(self) -> None:
        if self.template is None:
            return
        from src.core import template_fit

        self._save()
        try:
            prep = template_fit.prepare_for_ai(self.template)
        except Exception as e:
            QMessageBox.warning(self, "Template Notes", f"Couldn't build the preview:\n{e}")
            return
        _PreviewDialog(prep.image, prep.notes_text, self).exec()

    # ------------------------------------------------------------------ refresh
    def _on_selection(self) -> None:
        self._drop_empty_notes()
        self._refresh()

    def _refresh(self) -> None:
        n = self.notes
        has = n is not None
        for w in (self.tile_arrow, self.tile_note, self.btn_preview, self.btn_clear):
            w.setEnabled(has)
        if has:
            s = n.summary()
            self.lbl_status.setText(("Saved: " + s) if s else
                                    "Nothing added yet. Drag an arrow onto any panel that isn't upright on the "
                                    "sheet, and add notes where the AI needs a hint.")
        sel = self.canvas.sel
        kind = sel[0] if sel else None
        self.arrow_box.setVisible(kind == "arrow")
        self.edit_note.setVisible(kind == "note")
        self.btn_delete.setEnabled(kind is not None)
        if kind == "arrow" and has and 0 <= sel[1] < len(n.arrows):
            a = n.arrows[sel[1]]
            self.lbl_sel.setText(f"Up arrow - up on the car points {tn._direction(a.angle)} on the sheet "
                                 f"({a.angle:.0f}°).")
        elif kind == "note" and has and 0 <= sel[1] < len(n.notes):
            self.lbl_sel.setText("Note - type it below (Enter when done).")
            if self.edit_note.text() != n.notes[sel[1]].text:
                self.edit_note.setText(n.notes[sel[1]].text)
        else:
            self.lbl_sel.setText("Nothing selected. Click an arrow or note on the template.")
        self.canvas.update()
