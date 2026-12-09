"""
Bezier path model for the Pen tool (Photoshop-style).

Each anchor has a position and two control handles (absolute document coordinates). A handle that sits on its
anchor means "no handle", so an anchor without handles is a sharp corner and a segment between two such
anchors is a straight line. Segment i runs anchor[i] -> anchor[i+1] as a cubic: (p0, p0.out, p1.in, p1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from PySide6.QtCore import QPointF
from PySide6.QtGui import QPainterPath


def _same(a: QPointF, b: QPointF, eps: float = 1e-6) -> bool:
    return abs(a.x() - b.x()) < eps and abs(a.y() - b.y()) < eps


def mirror(anchor: QPointF, handle: QPointF, length: Optional[float] = None) -> QPointF:
    """The point opposite `handle` around `anchor` (same length, or `length`)."""
    dx, dy = handle.x() - anchor.x(), handle.y() - anchor.y()
    if length is not None:
        d = math.hypot(dx, dy)
        if d < 1e-9:
            return QPointF(anchor)
        dx, dy = dx / d * length, dy / d * length
    return QPointF(anchor.x() - dx, anchor.y() - dy)


def snap45(origin: QPointF, p: QPointF) -> QPointF:
    dx, dy = p.x() - origin.x(), p.y() - origin.y()
    ang = round(math.atan2(dy, dx) / (math.pi / 4)) * (math.pi / 4)
    length = math.hypot(dx, dy)
    return QPointF(origin.x() + length * math.cos(ang), origin.y() + length * math.sin(ang))


@dataclass
class Anchor:
    p: QPointF
    hin: QPointF = None   # type: ignore[assignment]
    hout: QPointF = None  # type: ignore[assignment]

    def __post_init__(self):
        self.p = QPointF(self.p)
        self.hin = QPointF(self.p) if self.hin is None else QPointF(self.hin)
        self.hout = QPointF(self.p) if self.hout is None else QPointF(self.hout)

    @property
    def has_in(self) -> bool:
        return not _same(self.hin, self.p)

    @property
    def has_out(self) -> bool:
        return not _same(self.hout, self.p)

    @property
    def smooth(self) -> bool:
        return self.has_in or self.has_out

    def make_corner(self) -> None:
        self.hin = QPointF(self.p)
        self.hout = QPointF(self.p)

    def set_symmetric(self, out: QPointF) -> None:
        self.hout = QPointF(out)
        self.hin = mirror(self.p, out)

    def move_by(self, dx: float, dy: float) -> None:
        d = QPointF(dx, dy)
        self.p += d
        self.hin += d
        self.hout += d

    def copy(self) -> "Anchor":
        return Anchor(QPointF(self.p), QPointF(self.hin), QPointF(self.hout))


@dataclass
class PenPath:
    anchors: List[Anchor] = field(default_factory=list)
    closed: bool = False

    def __len__(self) -> int:
        return len(self.anchors)

    @property
    def empty(self) -> bool:
        return not self.anchors

    def add(self, p: QPointF) -> Anchor:
        a = Anchor(p)
        self.anchors.append(a)
        return a

    def pop(self) -> None:
        if self.closed:
            self.closed = False
        elif self.anchors:
            self.anchors.pop()

    def copy(self) -> "PenPath":
        return PenPath([a.copy() for a in self.anchors], self.closed)

    def to_path(self, close: Optional[bool] = None) -> QPainterPath:
        """QPainterPath of the anchors. close=None uses self.closed; True closes it (for filling)."""
        close = self.closed if close is None else close
        path = QPainterPath()
        if not self.anchors:
            return path
        a0 = self.anchors[0]
        path.moveTo(a0.p)
        for prev, cur in zip(self.anchors, self.anchors[1:]):
            self._seg(path, prev, cur)
        if close and len(self.anchors) > 1:
            last = self.anchors[-1]
            if last.has_out or a0.has_in:
                path.cubicTo(last.hout, a0.hin, a0.p)
            path.closeSubpath()
        return path

    @staticmethod
    def _seg(path: QPainterPath, a: Anchor, b: Anchor) -> None:
        if a.has_out or b.has_in:
            path.cubicTo(a.hout, b.hin, b.p)
        else:
            path.lineTo(b.p)

    def preview_segment(self, to: QPointF) -> QPainterPath:
        """Rubber band from the last anchor to the mouse (curved if the last anchor has an out-handle)."""
        path = QPainterPath()
        if not self.anchors or self.closed:
            return path
        last = self.anchors[-1]
        path.moveTo(last.p)
        if last.has_out:
            path.cubicTo(last.hout, to, to)
        else:
            path.lineTo(to)
        return path

    def hit(self, pt: QPointF, tol: float, mapper=None) -> Optional[Tuple[str, int]]:
        """('in' | 'out' | 'anchor', index) of the handle / anchor near pt. `mapper` maps document points to
        the space pt is in (the widget), so the tolerance is in screen pixels."""
        m = mapper or (lambda q: q)

        def near(q: QPointF) -> bool:
            w = m(q)
            return abs(w.x() - pt.x()) <= tol and abs(w.y() - pt.y()) <= tol

        # handles first (they sit on top), last anchor's handles before older ones
        for i in range(len(self.anchors) - 1, -1, -1):
            a = self.anchors[i]
            if a.has_out and near(a.hout):
                return "out", i
            if a.has_in and near(a.hin):
                return "in", i
        for i in range(len(self.anchors) - 1, -1, -1):
            if near(self.anchors[i].p):
                return "anchor", i
        return None

    def bounding_rect(self):
        return self.to_path(True).controlPointRect()
