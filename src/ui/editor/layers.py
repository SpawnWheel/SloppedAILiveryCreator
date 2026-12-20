"""
Layer model for the Livery Paint Editor.

  RasterLayer  - a full-size paintable bitmap (the base livery is one of these)
  ImageLayer   - a placed PNG / sponsor decal with move / scale / rotate / flip
  TextLayer    - live, editable text (race numbers, driver names) with outline, same transform as decals

All coordinates are texture ("document") pixels.
"""

from __future__ import annotations

import json
import os
import uuid
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPolygonF,
    QTransform,
)

from src.ui.editor.masks import mask_bbox, mask_from_png_bytes, mask_to_alpha_qimage, mask_to_path, mask_to_png_bytes
from src.ui.editor.fonts import make_font

BLEND_MODES = {
    "Normal": QPainter.CompositionMode.CompositionMode_SourceOver,
    "Multiply": QPainter.CompositionMode.CompositionMode_Multiply,
    "Screen": QPainter.CompositionMode.CompositionMode_Screen,
    "Overlay": QPainter.CompositionMode.CompositionMode_Overlay,
    "Darken": QPainter.CompositionMode.CompositionMode_Darken,
    "Lighten": QPainter.CompositionMode.CompositionMode_Lighten,
}


def new_image(w: int, h: int) -> QImage:
    img = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    return img


class Layer:
    kind = "base"
    default_finish = "Paint"  # in-game finish (src/core/finish_maps.py): Paint / Chrome / Sticker / Matte / Metallic

    def __init__(self, name: str):
        self.uid = uuid.uuid4().hex[:10]
        self.name = name
        self.visible = True
        self.opacity = 1.0
        self.blend = "Normal"
        self.locked = False
        self.clip: Optional["LayerClip"] = None  # restricts where the layer shows (e.g. selected panels)
        self.finish = self.default_finish

    # interface
    def paint_content(self, painter: QPainter) -> None:
        """Draws the layer's pixels in document coordinates - no opacity, blend or clip."""
        raise NotImplementedError

    def paint(self, painter: QPainter) -> None:
        """Fast on-screen drawing: opacity + blend, clip applied as a (hard-edged) clip path."""
        painter.save()
        self._apply_common(painter)
        if self.clip is not None:
            painter.setClipPath(self.clip.path(), Qt.ClipOperation.IntersectClip)
        self.paint_content(painter)
        painter.restore()

    def is_item(self) -> bool:
        return False

    def props(self) -> Dict:
        return {"name": self.name, "visible": self.visible, "opacity": self.opacity,
                "blend": self.blend, "locked": self.locked, "finish": self.finish}

    def set_props(self, d: Dict) -> None:
        for k in ("name", "visible", "opacity", "blend", "locked", "finish"):
            if k in d:
                setattr(self, k, d[k])

    def _apply_common(self, painter: QPainter) -> None:
        painter.setOpacity(max(0.0, min(1.0, self.opacity)))
        painter.setCompositionMode(BLEND_MODES.get(self.blend, BLEND_MODES["Normal"]))


class LayerClip:
    """
    A mask (document-size uint8) that limits where a layer is visible. Created when a decal / text is placed
    while panels are selected, so it can be moved and scaled but never spills onto other panels.
    """

    def __init__(self, mask: np.ndarray, label: str = ""):
        self.mask = np.ascontiguousarray(mask, np.uint8)
        self.label = label
        self._path: Optional[QPainterPath] = None
        self._img: Optional[QImage] = None
        self._bbox: Optional[QRect] = None

    def path(self) -> QPainterPath:
        if self._path is None:
            self._path = mask_to_path(self.mask)
        return self._path

    def qimage(self) -> QImage:
        if self._img is None:
            self._img = mask_to_alpha_qimage(self.mask)
        return self._img

    def bbox(self) -> QRect:
        if self._bbox is None:
            self._bbox = mask_bbox(self.mask) or QRect()
        return self._bbox

    def copy(self) -> "LayerClip":
        c = LayerClip(self.mask.copy(), self.label)
        c._path, c._img, c._bbox = self._path, self._img, self._bbox
        return c


class RasterLayer(Layer):
    kind = "raster"

    def __init__(self, name: str, image: QImage):
        super().__init__(name)
        if image.format() != QImage.Format.Format_ARGB32_Premultiplied:
            image = image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
        self.image = image

    def paint_content(self, painter: QPainter) -> None:
        painter.drawImage(0, 0, self.image)


class ItemLayer(Layer):
    """Common transform logic for things you place and move around (decals, text)."""

    def __init__(self, name: str):
        super().__init__(name)
        self.x = 0.0  # centre in document px
        self.y = 0.0
        self.sx = 1.0
        self.sy = 1.0
        self.rotation = 0.0  # degrees
        self.flip_h = False
        self.flip_v = False

    def is_item(self) -> bool:
        return True

    def source(self) -> QImage:
        raise NotImplementedError

    def source_size(self):
        s = self.source()
        return s.width(), s.height()

    def transform(self) -> QTransform:
        w, h = self.source_size()
        t = QTransform()
        t.translate(self.x, self.y)
        t.rotate(self.rotation)
        t.scale(self.sx * (-1 if self.flip_h else 1), self.sy * (-1 if self.flip_v else 1))
        t.translate(-w / 2.0, -h / 2.0)
        return t

    def corners(self) -> List[QPointF]:
        w, h = self.source_size()
        t = self.transform()
        return [t.map(QPointF(0, 0)), t.map(QPointF(w, 0)), t.map(QPointF(w, h)), t.map(QPointF(0, h))]

    def contains(self, pt: QPointF) -> bool:
        return QPolygonF(self.corners()).containsPoint(pt, Qt.FillRule.OddEvenFill)

    def bounding_rect(self) -> QRectF:
        return QPolygonF(self.corners()).boundingRect()

    def paint_content(self, painter: QPainter) -> None:
        src = self.source()
        if src.isNull():
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setTransform(self.transform(), True)
        painter.drawImage(0, 0, src)
        painter.restore()

    def clamp_to_clip(self) -> None:
        """Keeps the item's centre inside its clip area so it can't be dragged off and lost."""
        if self.clip is None:
            return
        r = self.clip.bbox()
        if r.isEmpty():
            return
        self.x = min(max(self.x, r.left()), r.right() + 1)
        self.y = min(max(self.y, r.top()), r.bottom() + 1)

    def transform_state(self) -> Dict:
        return {"x": self.x, "y": self.y, "sx": self.sx, "sy": self.sy,
                "rotation": self.rotation, "flip_h": self.flip_h, "flip_v": self.flip_v}

    def set_transform_state(self, d: Dict) -> None:
        for k, v in d.items():
            setattr(self, k, v)

    def props(self) -> Dict:
        d = super().props()
        d.update(self.transform_state())
        return d

    def set_props(self, d: Dict) -> None:
        super().set_props(d)
        self.set_transform_state({k: d[k] for k in ("x", "y", "sx", "sy", "rotation", "flip_h", "flip_v") if k in d})


class ImageLayer(ItemLayer):
    kind = "image"
    default_finish = "Sticker"  # placed logos / decals are vinyl stickers: never chrome, even on a chrome car

    def __init__(self, name: str, image: QImage):
        super().__init__(name)
        self.image = image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)

    def source(self) -> QImage:
        return self.image


class TextLayer(ItemLayer):
    kind = "text"
    default_finish = "Sticker"

    def __init__(self, name: str = "Text", text: str = "42"):
        super().__init__(name)
        self.text = text
        self.font_family = "Arial"
        self.font_style = ""  # e.g. "Black", "Condensed Bold"; "" = use the bold / italic flags (old projects)
        self.font_size = 220
        self.bold = True
        self.italic = False
        self.color = QColor(255, 255, 255)
        self.outline_color = QColor(0, 0, 0)
        self.outline_width = 0
        self.letter_spacing = 0.0
        self._cache: Optional[QImage] = None
        self._cache_key = None

    def _key(self):
        return (self.text, self.font_family, self.font_style, self.font_size, self.bold, self.italic,
                self.color.rgba(), self.outline_color.rgba(), self.outline_width, self.letter_spacing)

    def invalidate(self) -> None:
        self._cache = None

    def source(self) -> QImage:
        key = self._key()
        if self._cache is not None and self._cache_key == key:
            return self._cache
        font = make_font(self.font_family, self.font_style, self.bold, self.italic, int(self.font_size))
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, self.letter_spacing)

        lines = (self.text or " ").split("\n")
        fm = QFontMetricsF(font)
        line_h = fm.lineSpacing()
        width = max(fm.horizontalAdvance(line) for line in lines)
        pad = self.outline_width + max(4, self.font_size * 0.08)
        w = int(width + pad * 2) + 2
        h = int(line_h * len(lines) + pad * 2) + 2

        path = QPainterPath()
        for i, line in enumerate(lines):
            lw = fm.horizontalAdvance(line)
            path.addText(QPointF(pad + (width - lw) / 2.0, pad + fm.ascent() + i * line_h), font, line)

        img = new_image(max(1, w), max(1, h))
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.outline_width > 0:
            stroker = QPainterPathStroker()
            stroker.setWidth(self.outline_width * 2)
            stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.fillPath(stroker.createStroke(path).united(path), QBrush(self.outline_color))
        p.fillPath(path, QBrush(self.color))
        p.end()

        self._cache = img
        self._cache_key = key
        return img

    def text_props(self) -> Dict:
        return {"text": self.text, "font_family": self.font_family, "font_style": self.font_style,
                "font_size": self.font_size,
                "bold": self.bold, "italic": self.italic, "color": self.color.name(QColor.NameFormat.HexArgb),
                "outline_color": self.outline_color.name(QColor.NameFormat.HexArgb),
                "outline_width": self.outline_width, "letter_spacing": self.letter_spacing}

    def set_text_props(self, d: Dict) -> None:
        for k, v in d.items():
            if k in ("color", "outline_color"):
                v = QColor(v) if not isinstance(v, QColor) else v
            setattr(self, k, v)
        self.invalidate()

    def props(self) -> Dict:
        d = super().props()
        d.update(self.text_props())
        return d

    def set_props(self, d: Dict) -> None:
        super().set_props(d)
        self.set_text_props({k: d[k] for k in self.text_props().keys() if k in d})


# ------------------------------------------------------------------------------
# Rasterising / compositing helpers
# ------------------------------------------------------------------------------


def render_clipped_content(layer: Layer, w: int, h: int):
    """(image, top-left) of the layer's pixels with its clip applied exactly (soft edges kept)."""
    clip = layer.clip
    r = clip.bbox().intersected(QRect(0, 0, w, h)) if clip is not None else QRect(0, 0, w, h)
    if r.isEmpty():
        return None, r.topLeft()
    tmp = new_image(r.width(), r.height())
    tp = QPainter(tmp)
    tp.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    tp.setRenderHint(QPainter.RenderHint.Antialiasing)
    tp.translate(-r.x(), -r.y())
    layer.paint_content(tp)
    if clip is not None:
        tp.resetTransform()
        tp.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
        tp.drawImage(QPointF(0, 0), clip.qimage(), QRectF(r))
    tp.end()
    return tmp, r.topLeft()


def paint_exact(layer: Layer, painter: QPainter, w: int, h: int) -> None:
    """Like layer.paint() but applies a clip mask with exact (anti-aliased) edges. Used for exports/caches."""
    if layer.clip is None:
        layer.paint(painter)
        return
    img, tl = render_clipped_content(layer, w, h)
    if img is None:
        return
    painter.save()
    layer._apply_common(painter)
    painter.drawImage(tl, img)
    painter.restore()


def composite(layers: List[Layer], w: int, h: int, background: Optional[QColor] = None) -> QImage:
    img = new_image(w, h)
    if background is not None:
        img.fill(background)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    for layer in layers:
        if layer.visible:
            paint_exact(layer, p, w, h)
    p.end()
    return img


def bake_layer(layer: Layer, w: int, h: int) -> QImage:
    """The layer's own pixels (clip applied, opacity/blend NOT applied) as a full-size image."""
    img = new_image(w, h)
    content, tl = render_clipped_content(layer, w, h)
    if content is not None:
        p = QPainter(img)
        p.drawImage(tl, content)
        p.end()
    return img


def rasterize_item(layer: Layer, w: int, h: int) -> RasterLayer:
    r = RasterLayer(layer.name, bake_layer(layer, w, h))
    r.opacity, r.blend, r.visible, r.finish = layer.opacity, layer.blend, layer.visible, layer.finish
    return r


def is_sticker(layer: Layer) -> bool:
    """Layers in the STICKERS & DECALS group (always above the BASE PAINT group, glossy vinyl in game)."""
    return layer.finish == "Sticker"


def uses_finishes(layers: List[Layer]) -> bool:
    """True when any visible layer has a finish that needs the per-pixel finish map (anything but Paint/Sticker
    on its own - a Sticker only matters on top of chrome / matte / metallic, but it is cheap to include)."""
    return any(l.visible and l.finish != "Paint" for l in layers)


def finish_label_map(layers: List[Layer], w: int, h: int) -> Optional[np.ndarray]:
    """
    Per-pixel finish label (src/core/finish_maps.py indices) from the layer stack, bottom to top: wherever a visible
    layer is mostly opaque, its finish wins. None when every layer is plain Paint (nothing special to write).
    """
    from src.core.finish_maps import finish_index
    from src.ui.editor.masks import qimage_alpha

    if not uses_finishes(layers):
        return None
    labels = np.zeros((h, w), np.uint8)
    for layer in layers:
        if not layer.visible or layer.opacity < 0.5:
            continue
        a = qimage_alpha(bake_layer(layer, w, h))
        labels[a >= 128] = finish_index(layer.finish)
    return labels


# ------------------------------------------------------------------------------
# Project (layered file) save / load  -  a zip with manifest.json + PNGs
# ------------------------------------------------------------------------------

PROJECT_EXT = ".ams2paint"


def _qimage_png_bytes(img: QImage) -> bytes:
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice

    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    buf.close()
    return bytes(ba)


def _qimage_from_bytes(data: bytes) -> QImage:
    img = QImage()
    img.loadFromData(data, "PNG")
    return img.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)


@dataclass
class ProjectData:
    width: int
    height: int
    layers: List[Layer]
    guide_png: Optional[bytes] = None
    meta: Optional[Dict] = None


def save_project(path, data: ProjectData) -> None:
    """Writes the project next to `path` first, so a failed save never damages the file that was there."""
    tmp = f"{path}.tmp"
    try:
        _write_project(tmp, data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _write_project(path, data: ProjectData) -> None:
    manifest = {"version": 1, "width": data.width, "height": data.height, "layers": [], "meta": data.meta or {}}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, layer in enumerate(data.layers):
            entry = {"kind": layer.kind, "props": layer.props()}
            if isinstance(layer, (RasterLayer, ImageLayer)):
                fname = f"layer_{i:02d}.png"
                zf.writestr(fname, _qimage_png_bytes(layer.image))
                entry["file"] = fname
            if layer.clip is not None:
                cname = f"clip_{i:02d}.png"
                zf.writestr(cname, mask_to_png_bytes(layer.clip.mask))
                entry["clip"] = cname
                entry["clip_label"] = layer.clip.label
            manifest["layers"].append(entry)
        if data.guide_png:
            zf.writestr("guide.png", data.guide_png)
            manifest["guide"] = "guide.png"
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))


def load_project(path) -> ProjectData:
    with zipfile.ZipFile(path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json"))
        layers: List[Layer] = []
        for entry in manifest["layers"]:
            kind, props = entry["kind"], entry.get("props", {})
            if kind == "raster":
                layer: Layer = RasterLayer(props.get("name", "Layer"), _qimage_from_bytes(zf.read(entry["file"])))
            elif kind == "image":
                layer = ImageLayer(props.get("name", "Decal"), _qimage_from_bytes(zf.read(entry["file"])))
            elif kind == "text":
                layer = TextLayer(props.get("name", "Text"))
            else:
                continue
            layer.set_props(props)
            if entry.get("clip"):
                m = mask_from_png_bytes(zf.read(entry["clip"]))
                if m is not None and m.shape == (manifest["height"], manifest["width"]):
                    layer.clip = LayerClip(m, entry.get("clip_label", ""))
            layers.append(layer)
        guide = zf.read(manifest["guide"]) if manifest.get("guide") else None
    return ProjectData(manifest["width"], manifest["height"], layers, guide, manifest.get("meta"))


def clone_layer(layer: Layer) -> Layer:
    if isinstance(layer, RasterLayer):
        c: Layer = RasterLayer(layer.name, layer.image.copy())
    elif isinstance(layer, ImageLayer):
        c = ImageLayer(layer.name, layer.image.copy())
    elif isinstance(layer, TextLayer):
        c = TextLayer(layer.name, layer.text)
    else:
        raise TypeError(layer)
    c.set_props(layer.props())
    c.clip = layer.clip.copy() if layer.clip is not None else None
    return c


def snapshot_layer(layer: Layer) -> Layer:
    """
    Cheap independent copy: QImages are implicitly shared (copy-on-write), so a snapshot costs almost nothing
    until one side paints. Used to store a version's layers while the editor keeps working on its own copy.
    """
    if isinstance(layer, RasterLayer):
        c: Layer = RasterLayer(layer.name, QImage(layer.image))
    elif isinstance(layer, ImageLayer):
        c = ImageLayer(layer.name, QImage(layer.image))
    elif isinstance(layer, TextLayer):
        c = TextLayer(layer.name, layer.text)
    else:
        raise TypeError(layer)
    c.set_props(layer.props())
    c.clip = layer.clip  # clip masks are never modified in place, so sharing is safe
    return c
