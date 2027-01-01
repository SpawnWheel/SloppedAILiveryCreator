"""
Main Application Window for AMS2 AI Livery Studio.
Integrates all panels, async worker threads, settings, and menus.
"""

import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QIcon, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QCompleter,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.core.ai_costs import costs
from src.core.ai_engine import AIEngine
from src.core.config import config
from src.core.exporter import LiveryExporter
from src.core.image_processor import ImageProcessor
from src.core.installer import LiveryInstaller
from src.core.livery_edit import LoadedLivery, opaque_body
from src.core.livery_layers import LAYERED_FINISHES, LiveryLayers
from src.core.xml_manager import XMLManager
from src.ui.actions_panel import ActionsPanel, BackupRestoreDialog
from src.ui.deployment_panel import DeploymentPanel
from src.ui.editor.livery_editor import LiveryPaintEditor, PaintEditorWidget
from src.ui.editor.theme import MAIN_TABS_QSS
from src.ui.load_livery_dialog import LoadLiveryDialog
from src.ui.preview_panel import LiveryRevision, PreviewPanel
from src.ui.qt_image import pil_to_qpixmap
from src.ui.prompt_dialog import PromptEditorDialog
from src.ui.prompt_pack_dialog import PromptPackDialog, copy_pack_to_clipboard
from src.ui.reference_panel import ReferencePanel
from src.ui.template_notes_panel import TemplateNotesPanel
from src.ui.widgets.status_bar import CustomStatusBar
from src.ui.wheels_panel import WheelsPanel
from src.ui.driver_gear_panel import DriverGearPanel
from src.ui.wireframe_panel import WireframePanel
from src.utils.constants import (
    APP_NAME,
    APP_VERSION,
    AVAILABLE_AI_MODELS,
    DEFAULT_AI_MODEL,
    FALLBACK_AI_MODEL,
    SUPPORTED_LIVERY_INSTALL_EXTS,
    TEXTURE_SPECS,
)
from src.utils.file_helpers import cleanup_dir, get_cache_dir, slugify


class SettingsDialog(QDialog):
    """Configuration dialog for API Keys, AI Models, and AMS2 installation paths."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Settings — AMS2 AI Livery Studio")
        self.setMinimumWidth(520)
        self.setStyleSheet("background-color: #1e2026; color: #ffffff;")

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(16, 16, 16, 16)

        form = QFormLayout()
        form.setSpacing(10)

        # Gemini API Key Input
        self.key_edit = QLineEdit(config.api_key)
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("Enter Google AI Studio API Key (AIzaSy...)")
        self.key_edit.setStyleSheet(
            "background-color: #14161a; border: 1px solid #3c404b; padding: 6px; border-radius: 4px;"
        )
        form.addRow("Google AI API Key:", self.key_edit)

        # AI Generation Model
        self.model_combo = QComboBox()
        for m in AVAILABLE_AI_MODELS:
            self.model_combo.addItem(m)
        current_model = config.get("ai_model", DEFAULT_AI_MODEL)
        self.model_combo.setCurrentText(current_model)
        self.model_combo.setStyleSheet(
            "background-color: #14161a; border: 1px solid #3c404b; padding: 6px; border-radius: 4px; color: #ffffff;"
        )
        form.addRow("AI Generation Model:", self.model_combo)

        # AMS2 Overrides Path
        path_layout = QHBoxLayout()
        self.path_edit = QLineEdit(str(config.ams2_overrides_path))
        self.path_edit.setStyleSheet(
            "background-color: #14161a; border: 1px solid #3c404b; padding: 6px; border-radius: 4px;"
        )
        path_layout.addWidget(self.path_edit, 1)

        btn_browse = QPushButton("Browse...")
        btn_browse.setStyleSheet(
            "background-color: #2b303c; border: 1px solid #3c404b; padding: 6px 12px; border-radius: 4px;"
        )
        btn_browse.clicked.connect(self._browse_path)
        path_layout.addWidget(btn_browse)

        form.addRow("AMS2 Overrides Path:", path_layout)

        # Lossless copies of installed bodies (the game's body.dds is DXT5 and reopens blocky)
        from src.core.livery_masters import default_masters_dir

        masters_layout = QHBoxLayout()
        self.masters_edit = QLineEdit(str(config.get("livery_masters_dir", "") or ""))
        self.masters_edit.setPlaceholderText(f"Default: {default_masters_dir()}")
        self.masters_edit.setToolTip(
            "Every install keeps the exact body image here (one PNG per livery, about 20-40 MB) so reopening an "
            "installed livery\nis sharp instead of showing the game file's DXT5 compression blocks.\n"
            "Leave empty for the default. Can't be inside the AMS2 folder.")
        self.masters_edit.setStyleSheet(
            "background-color: #14161a; border: 1px solid #3c404b; padding: 6px; border-radius: 4px;"
        )
        masters_layout.addWidget(self.masters_edit, 1)
        btn_masters = QPushButton("Browse...")
        btn_masters.setStyleSheet(
            "background-color: #2b303c; border: 1px solid #3c404b; padding: 6px 12px; border-radius: 4px;"
        )
        btn_masters.clicked.connect(self._browse_masters)
        masters_layout.addWidget(btn_masters)
        form.addRow("Lossless copies folder:", masters_layout)
        layout.addLayout(form)

        # Action Buttons
        btn_box = QHBoxLayout()
        btn_box.addStretch()

        btn_cancel = QPushButton("Cancel")
        btn_cancel.setStyleSheet(
            "background-color: #2b303c; border: 1px solid #3c404b; padding: 6px 14px; border-radius: 4px;"
        )
        btn_cancel.clicked.connect(self.reject)
        btn_box.addWidget(btn_cancel)

        btn_save = QPushButton("Save Settings")
        btn_save.setStyleSheet(
            "background-color: #0078d4; color: white; font-weight: bold; border: none; padding: 6px 16px; border-radius: 4px;"
        )
        btn_save.clicked.connect(self._save)
        btn_box.addWidget(btn_save)

        layout.addLayout(btn_box)

    def _browse_path(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select Automobilista 2 CustomLiveries Overrides Folder", self.path_edit.text()
        )
        if folder:
            self.path_edit.setText(folder)

    def _browse_masters(self):
        from src.core.livery_masters import masters_dir

        folder = QFileDialog.getExistingDirectory(
            self, "Folder for lossless copies of installed liveries", self.masters_edit.text() or str(masters_dir()))
        if folder:
            self.masters_edit.setText(folder)

    def _save(self):
        from src.core import livery_masters

        new_overrides = Path(self.path_edit.text().strip())
        masters = self.masters_edit.text().strip()
        old_overrides = config.ams2_overrides_path
        config.ams2_overrides_path = new_overrides   # inside_game() checks against the path being saved
        if masters and livery_masters.inside_game(masters):
            config.ams2_overrides_path = old_overrides
            QMessageBox.warning(
                self, "Lossless copies folder",
                "That folder is inside the AMS2 install. Pick a folder outside the game, or leave the box empty "
                f"for the default:\n{livery_masters.default_masters_dir()}")
            return
        old_dir = livery_masters.masters_dir()
        config.api_key = self.key_edit.text().strip()
        config.set("ai_model", self.model_combo.currentText())
        config.set("livery_masters_dir", masters)
        new_dir = livery_masters.masters_dir()
        try:
            livery_masters.move_masters(old_dir, new_dir)
        except Exception as e:
            QMessageBox.warning(self, "Lossless copies folder",
                                f"Couldn't move the existing copies from\n{old_dir}\nto\n{new_dir}:\n{e}\n\n"
                                "Move them by hand, or liveries installed before will reopen from the DDS.")
        self.accept()


# ==============================================================================
# Background Worker Threads
# ==============================================================================


class GenerationWorker(QThread):
    """Background worker for AI generation to prevent UI freezes."""

    finished = Signal(object, str)  # (PIL.Image, template-fit report)
    error = Signal(str)
    progress = Signal(str)          # status text for a second step (out-of-bounds clean-up)

    def __init__(
        self,
        ai_engine: AIEngine,
        wireframe: Optional[Image.Image],
        references: List[Tuple[Image.Image, str]],
        prompt: str = "",
        system_instruction: Optional[str] = None,
        target_resolution: int = 4096,
        layer_finish: str = "",
    ):
        super().__init__()
        self.layer_finish = layer_finish                 # Chrome / Metallic / Matte: ask for paint + stickers
        self.layers: Optional[LiveryLayers] = None       # ... and this is what came back
        self.ai_engine = ai_engine
        self.wireframe = wireframe
        self.references = references
        self.prompt = prompt
        self.system_instruction = system_instruction
        self.target_resolution = target_resolution
        self.interaction_id: Optional[str] = None  # Nano Banana 3 request that made the result

    def _run_layers(self):
        from src.core import livery_layers as ll

        layers = self.ai_engine.generate_livery_layers(
            wireframe=self.wireframe, references=self.references, finish=self.layer_finish, prompt=self.prompt,
            system_instruction=self.system_instruction, target_resolution=self.target_resolution)
        self.interaction_id = self.ai_engine.last_interaction_id
        layers, report = fit_layers_to_template(layers, self.wireframe)
        # The paid logo refit works on a flat picture and would merge the layers: only check, for free
        notes = [ll.split_note(layers)[1], ll.zone_warning(layers.stickers, out_of_bounds_masks(
            self.wireframe, layers.paint.size))]
        self.layers = layers
        self.finished.emit(layers.composite(), "; ".join(x for x in [report] + notes if x))

    def run(self):
        try:
            if self.layer_finish:
                self._run_layers()
                return
            img = self.ai_engine.generate_livery(
                wireframe=self.wireframe,
                references=self.references,
                prompt=self.prompt,
                system_instruction=self.system_instruction,
                target_resolution=self.target_resolution,
            )
            self.interaction_id = self.ai_engine.last_interaction_id
            img, report = fit_to_template(img, self.wireframe)
            notes = list(getattr(self.ai_engine, "last_notes", []) or [])
            img, cleaned = clean_out_of_bounds(self.ai_engine, img, self.wireframe, self.progress.emit)
            self.ai_engine.last_interaction_id = self.interaction_id   # refinements continue from the livery
            if cleaned:
                notes.append(cleaned)
            if notes:
                report = "; ".join([report] + notes) if report else "; ".join(notes)
            self.finished.emit(img, report)
        except Exception as e:
            self.error.emit(str(e))


OUT_OF_BOUNDS_GUIDE = (
    "The extra image is the picture as it was, with the OUT OF BOUNDS zone hatched and outlined in red. In the main "
    "picture that zone has already been blanked out, so any logo, number or text that crossed into it now looks cut "
    "off - the extra image shows it whole. The red marks are a guide only - never paint them.")
OUT_OF_BOUNDS_EDIT = (
    "The red OUT OF BOUNDS zone ({where}) must end up with NO logo, sponsor name, race number, text or badge in it - "
    "not even a small part.\n"
    "Any such element that lies in the zone or crosses into it (it looks cut off at the blanked zone) must be "
    "REFITTED, not cut: redraw the whole element, complete and identical in design, wording, colours and style, made "
    "smaller and/or moved along the panel so it sits entirely outside the red zone with a clear gap from it. Example: "
    "a race number half inside the zone becomes a slightly smaller, complete number placed next to the zone. Make "
    "room by moving neighbouring elements a little if needed. Never crop an element at the zone's edge and never "
    "leave a fragment of one behind.\n"
    "Then paint the zone, and any space the elements left, with the surrounding base paint, stripes and pattern so "
    "the design continues seamlessly.\n"
    "Elements that don't touch the zone keep their exact size, place and look. If nothing touches the zone, return "
    "the picture unchanged.\n"
    "Before answering, check the red zone once more: if any part of a logo, number or letter is inside it, fix it.")
OUT_OF_BOUNDS_CROP = 0.25     # close-up around each zone (fraction of the sheet's long side); elements refit in it


def out_of_bounds_regions(notes, wireframe: Optional[Image.Image], size: Tuple[int, int]) -> list:
    """
    One (zone, editable, parts) per group of nearby out-of-bounds areas, for the double-check (parts = each area's
    own mask, so the prompt can say where each one is). zone = the areas;
    editable = the zone plus the whole template panels it lies on, within a close-up square round it
    (OUT_OF_BOUNDS_CROP), so an element crossing into the zone - even a long sponsor name - can be shrunk or moved
    whole instead of cut. Areas whose close-ups overlap share one pair. Empty when there are no such areas.
    """
    from src.core import template_notes as tn

    W, H = size
    side = int(OUT_OF_BOUNDS_CROP * max(W, H))
    groups = []                                       # [box, [areas]]
    for a in (notes.areas_of("out") if notes is not None else []):
        m = tn.area_mask(a, size)
        bb = m.getbbox()
        if bb is None:
            continue
        cx, cy = (bb[0] + bb[2]) // 2, (bb[1] + bb[3]) // 2
        half = max(side, bb[2] - bb[0], bb[3] - bb[1]) // 2
        box = [max(0, cx - half), max(0, cy - half), min(W, cx + half), min(H, cy + half)]
        for g in groups:
            if box[0] < g[0][2] and g[0][0] < box[2] and box[1] < g[0][3] and g[0][1] < box[3]:
                g[0] = [min(g[0][0], box[0]), min(g[0][1], box[1]), max(g[0][2], box[2]), max(g[0][3], box[3])]
                g[1].append(m)
                break
        else:
            groups.append([box, [m]])

    labels = ids = None
    if wireframe is not None and groups:
        try:
            from src.core import template_fit

            an = template_fit.analyse_template(wireframe)
            if an is not None and an.labels is not None:
                labels = np.asarray(Image.fromarray(an.labels.astype(np.int32)).resize(size, Image.Resampling.NEAREST))
                ids = set(int(i) for i in an.panel_ids)
        except Exception as e:
            print(f"[OutOfBounds] panel mask skipped: {e}")

    out = []
    for box, masks in groups:
        zone = np.zeros((H, W), np.uint8)
        for m in masks:
            zone = np.maximum(zone, np.asarray(m))
        crop = np.zeros((H, W), bool)
        crop[box[1]:box[3], box[0]:box[2]] = True
        if labels is not None:
            touched = [i for i in np.unique(labels[zone > 0]) if int(i) in ids]
            room = np.isin(labels, touched) & crop
        else:
            room = crop
        editable = np.where(room | (zone > 0), 255, 0).astype(np.uint8)
        out.append((Image.fromarray(zone, "L"), Image.fromarray(editable, "L"), masks))
    return out


def out_of_bounds_guide(img: Image.Image, zone: Image.Image) -> Image.Image:
    """The livery with the zone hatched and outlined in red (what the model is told to keep elements out of)."""
    from PIL import ImageChops, ImageDraw, ImageFilter

    W, H = img.size
    out = img.convert("RGB").copy()
    hatch = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(hatch)
    step = max(12, int(0.012 * max(W, H)))
    for x0 in range(-H, W, step):
        d.line([(x0, H), (x0 + H, 0)], fill=150, width=max(2, step // 6))
    red = (255, 30, 30)
    out.paste(red, (0, 0), ImageChops.multiply(hatch, zone))
    e = max(3, int(0.002 * max(W, H))) * 2 + 1
    out.paste(red, (0, 0), ImageChops.subtract(zone.filter(ImageFilter.MaxFilter(e)), zone))
    return out


def blank_zone(img: Image.Image, zone: Image.Image) -> Image.Image:
    """The zone filled in from the paint around it (inpainted at ~1K), so elements crossing it look cut off."""
    import cv2

    W, H = img.size
    k = max(1, max(W, H) // 1024)
    small = np.asarray(img.convert("RGB").resize((W // k, H // k), Image.Resampling.BILINEAR))
    m = np.asarray(zone.resize((W // k, H // k), Image.Resampling.NEAREST))
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))       # take the element's outline too
    filled = Image.fromarray(cv2.inpaint(small, m, 6, cv2.INPAINT_TELEA)).resize((W, H), Image.Resampling.BILINEAR)
    out = img.convert("RGBA").copy()
    grown = zone.filter(ImageFilter.MaxFilter(4 * k + 1))
    out.paste(filled, (0, 0), grown)
    return out


def zone_position_text(parts: list, editable: Image.Image) -> str:
    """Where each zone part is in the picture refine_areas will send (its crop round `editable`), in words."""
    box, _ = AIEngine.area_edit_box(editable, editable.size, AIEngine.MASK_EDIT_MAX, AIEngine.MASK_EDIT_MIN)
    bw, bh = box[2] - box[0], box[3] - box[1]
    pct = lambda v, o, n: int(round(100 * min(max((v - o) / n, 0), 1)))  # noqa: E731
    room = np.asarray(editable) > 0
    ys, xs = np.nonzero(room[box[1]:box[3], box[0]:box[2]])
    where = []
    for m in parts:
        zl, zt, zr, zb = m.getbbox()
        text = (f"x {pct(zl, box[0], bw)}-{pct(zr, box[0], bw)}% from the left, "
                f"y {pct(zt, box[1], bh)}-{pct(zb, box[1], bh)}% from the top of the picture")
        if len(xs):   # which way the free paint is: move elements that way
            zx, zy = (zl + zr) / 2 - box[0], (zt + zb) / 2 - box[1]
            dx, dy = float(xs.mean() - zx), float(ys.mean() - zy)
            way = ("to the right" if dx > 0 else "to the left") if abs(dx) >= abs(dy) else (
                "downwards" if dy > 0 else "upwards")
            text += f" (the free space is {way} of it - move elements {way}, away from it)"
        where.append(text)
    if len(where) == 1:
        return where[0]
    return f"{len(where)} separate parts: " + "; ".join(f"part {i + 1} at {w}" for i, w in enumerate(where))


def clean_out_of_bounds(engine: AIEngine, img: Image.Image, wireframe: Optional[Image.Image],
                        progress=None) -> Tuple[Image.Image, str]:
    """
    Template Notes "out of bounds" areas, when the Template Notes tick box is on (config out_of_bounds_cleanup):
    after a generation, logos / numbers / text the model put in or across them are refitted (shrunk or moved, whole)
    with masked Nano Banana 3 edits - one close-up per group of nearby areas, sent in parallel. Only the panels
    round each zone can change. Returns (image, report note); the image is unchanged when it's off, there are no
    such areas, the model can't do mask edits, or every edit fails (a generation is never lost to it).
    """
    if wireframe is None or not config.get("out_of_bounds_cleanup", False):
        return img, ""
    try:
        from concurrent.futures import ThreadPoolExecutor

        from src.core import template_notes as tn

        notes = tn.load_notes(wireframe)
        work = img.convert("RGBA")      # fully loaded once - the edits below read it from several threads
        regions = out_of_bounds_regions(notes, wireframe, work.size)
        if not regions:
            return img, ""
        areas = notes.areas_of("out")
        extra = [f"About the zone: {' '.join(a.text.split())}" for a in areas if a.text.strip()]
        plural = "s" if len(areas) != 1 else ""
        if progress:
            progress(f"Refitting logos around {len(areas)} out-of-bounds area{plural}...")

        def edit(region):
            zone, editable, parts = region
            text = "\n".join([OUT_OF_BOUNDS_EDIT.format(where=zone_position_text(parts, editable))] + extra)
            # Live tests (10 Dec 2026, MCR2000): long sponsor names crossing the zone come back whole, smaller and
            # clear of it; a race number at the zone comes back whole (no longer cut in half) but the model won't move
            # it off the zone. Leaving the zone out of the mask made it change nothing at all, so it stays in.
            # The blanked copy differs from img only inside the zone (inside `editable`), so everything outside
            # `editable` stays exactly as in img.
            return engine.refine_areas(blank_zone(work, zone), editable, text,
                                       area_guide=out_of_bounds_guide(work, zone), guide_text=OUT_OF_BOUNDS_GUIDE,
                                       livery_context=False)

        with ThreadPoolExecutor(max_workers=min(4, len(regions))) as pool:
            futures = [pool.submit(edit, r) for r in regions]
        out, done, errors = work, 0, []
        for (zone, editable, _parts), fut in zip(regions, futures):
            try:
                res = fut.result()
            except Exception as e:
                errors.append(str(e)[:80])
                continue
            # each edit only changed its own region (plus refine_areas' 2 px feather, kept by the grown mask)
            out = Image.composite(res.convert("RGBA"), out, editable.filter(ImageFilter.MaxFilter(7)))
            done += 1
        if not done:
            raise RuntimeError(errors[0] if errors else "no result")
        note = f"logos refitted around {len(areas)} out-of-bounds area{plural}"
        if errors:
            note += f" ({len(errors)} of {len(regions)} edits failed: {errors[0]})"
        return out, note
    except Exception as e:
        print(f"[OutOfBounds] skipped: {e}")
        return img, f"out-of-bounds clean-up skipped ({str(e)[:80]})"


def fit_to_template(img: Image.Image, wireframe: Optional[Image.Image],
                    previous: Optional[Image.Image] = None):
    """Applies the 'Lock to template' post-processing (auto-align + clip to UV islands) if enabled.
    Panel-edge padding is NOT done here - it only matters to the game, so it is added when installing / exporting
    (pad_for_game) and the versions you look at and edit keep clean panel edges."""
    from src.core.template_fit import sheet_size

    # Final size: the template's working sheet (short side 4096 - see sheet_size), so generations and refinements
    # (which come back square from the model) all match. Without a template: the version being refined.
    target = sheet_size(wireframe.size) if wireframe is not None else (previous.size if previous else img.size)
    if not config.get("lock_to_template", True) or (wireframe is None and previous is None):
        return ImageProcessor.resize_keep_colour(img, target), ""
    try:
        from src.core.template_fit import lock_to_template

        out, report = lock_to_template(img, wireframe, previous=previous,
                                       do_clip=config.get("clip_to_islands", True), do_clean_edges=False)
        return ImageProcessor.resize_keep_colour(out, target), report.summary()
    except Exception as e:  # never lose a paid-for generation over post-processing
        print(f"[TemplateFit] skipped: {e}")
        return ImageProcessor.resize_keep_colour(img, target), ""


def fit_layers_to_template(layers: LiveryLayers, wireframe: Optional[Image.Image],
                           previous: Optional[Image.Image] = None):
    """fit_to_template() for paint + stickers: the paint is lined up with the template, the stickers move along."""
    from src.core.livery_layers import warp_stickers
    from src.core.template_fit import FitReport, lock_to_template, sheet_size

    paint, stickers = layers.paint, layers.stickers
    target = sheet_size(wireframe.size) if wireframe is not None else (previous.size if previous else paint.size)
    report = FitReport()
    if config.get("lock_to_template", True) and (wireframe is not None or previous is not None):
        try:
            paint, report = lock_to_template(paint, wireframe, previous=previous,
                                             do_clip=config.get("clip_to_islands", True), do_clean_edges=False)
            if stickers is not None:
                stickers = warp_stickers(stickers, report.warp)
        except Exception as e:  # never lose a paid-for generation over post-processing
            print(f"[TemplateFit] skipped: {e}")
            paint, stickers, report = layers.paint, layers.stickers, FitReport()
    paint = ImageProcessor.resize_keep_colour(paint, target)
    if stickers is not None and stickers.size != target:
        stickers = stickers.resize(target, Image.Resampling.LANCZOS)
    return LiveryLayers(paint, stickers, layers.finish), report.summary()


def out_of_bounds_masks(wireframe: Optional[Image.Image], size: Tuple[int, int]) -> list:
    """The Template Notes out-of-bounds areas as masks (none when the Template Notes tick box is off)."""
    if wireframe is None or not config.get("out_of_bounds_cleanup", False):
        return []
    try:
        from src.core import template_notes as tn

        return [tn.area_mask(a, size) for a in tn.load_notes(wireframe).areas_of("out")]
    except Exception as e:
        print(f"[OutOfBounds] check skipped: {e}")
        return []


def pad_for_game(img: Image.Image, template: Optional[Image.Image]) -> Image.Image:
    """
    Edge padding for the installed texture only: spreads each panel's edge colours ~18 px (on 4K) into the empty
    background so the game's mip-maps don't show dark lines along panel seams at a distance. Paint inside the
    panels is untouched. Skipped when turned off (Tools menu) or there is no template.
    """
    if template is None or not config.get("clean_panel_edges", True):
        return img
    try:
        from src.core.template_fit import clean_panel_edges

        out = clean_panel_edges(img, template)
        return ImageProcessor.resize_keep_colour(out, img.size)  # plain RGBA resize blacks out alpha-0 paint
    except Exception as e:  # never block an install over padding
        print(f"[TemplateFit] edge padding skipped: {e}")
        return img


def game_textures(img: Image.Image, template: Optional[Image.Image], finish_job: Optional[dict]):
    """
    Everything the game needs on top of the colour texture, built in the worker thread:
      finish_job  {"labels", "paint_alpha", "special"} -> BODY alpha + SPEC / FRESNEL for chrome (finish_maps.py)
      template    -> panel-edge padding (pad_for_game) for the body and the maps
    Returns (body_image, finish_textures). body_image carries its alpha when finish_job is given.
    """
    maps: Dict[str, Image.Image] = {}
    if finish_job is not None:
        from src.core.finish_maps import build_finish_textures

        res = build_finish_textures(img, finish_job.get("labels"), finish_job.get("paint_alpha", 255),
                                    finish_job.get("special", False), finish_job.get("chrome_base", False),
                                    finish_job.get("base_alpha"))
        img, maps = res.body, res.maps
    img = pad_for_game(img, template)
    maps = {k: pad_for_game(v, template) for k, v in maps.items()}
    return img, maps


class RefinementWorker(QThread):
    """Background worker for iterative livery refinement with Gemini multimodal generation."""

    finished = Signal(object, str)  # (PIL.Image, template-fit report)
    error = Signal(str)

    def __init__(
        self,
        ai_engine: AIEngine,
        current_livery: Image.Image,
        annotated_livery: Optional[Image.Image],
        notes: str,
        wireframe: Optional[Image.Image],
        references: List[Tuple[Image.Image, str]],
        finish: str,
        iteration: int = 2,
        target_resolution: int = 4096,
        previous_interaction_id: Optional[str] = None,
        layer_finish: str = "",
    ):
        super().__init__()
        self.layer_finish = layer_finish                 # the version has paint + stickers: get both back
        self.layers: Optional[LiveryLayers] = None
        self.ai_engine = ai_engine
        self.previous_interaction_id = previous_interaction_id
        self.interaction_id: Optional[str] = None  # Nano Banana 3 request that made the result
        self.current_livery = current_livery
        self.annotated_livery = annotated_livery
        self.notes = notes
        self.wireframe = wireframe
        self.references = references
        self.finish = finish
        self.iteration = iteration
        self.target_resolution = target_resolution

    def run(self):
        try:
            if self.ai_engine.is_configured():
                img = self.ai_engine.refine_livery(
                    current_livery=self.current_livery,
                    annotated_livery=self.annotated_livery,
                    notes=self.notes,
                    wireframe=self.wireframe,
                    references=self.references,
                    finish=self.finish,
                    target_resolution=self.target_resolution,
                    previous_interaction_id=self.previous_interaction_id,
                    **({"layer_finish": self.layer_finish} if self.layer_finish else {}),
                )
                self.interaction_id = self.ai_engine.last_interaction_id
                if self.layer_finish:
                    from src.core.livery_layers import split_note

                    self.layers, report = fit_layers_to_template(img, self.wireframe, previous=self.current_livery)
                    note = split_note(self.layers)[1]
                    self.finished.emit(self.layers.composite(), f"{report}; {note}" if report else note)
                    return
            else:
                img = self.ai_engine.refine_mock_livery(
                    current_livery=self.current_livery,
                    annotated_livery=self.annotated_livery,
                    notes=self.notes,
                    finish=self.finish,
                    iteration=self.iteration,
                    target_resolution=self.target_resolution,
                )
            img, report = fit_to_template(img, self.wireframe, previous=self.current_livery)
            self.finished.emit(img, report)
        except Exception as e:
            self.error.emit(str(e))


class AreaEditWorker(QThread):
    """Background worker for a lasso area edit (Nano Banana 3 mask): only the marked areas are repainted."""

    finished = Signal(object, str)  # (PIL.Image, status note)
    error = Signal(str)

    def __init__(self, ai_engine: AIEngine, current_livery: Image.Image, mask: Image.Image,
                 guide: Optional[Image.Image], area_count: int, notes: str,
                 previous_interaction_id: Optional[str] = None,
                 references: Optional[List[Tuple[Image.Image, str]]] = None):
        super().__init__()
        self.references = list(references or [])
        self.ai_engine = ai_engine
        self.current_livery = current_livery
        self.mask = mask
        self.guide = guide
        self.area_count = area_count
        self.notes = notes
        self.previous_interaction_id = previous_interaction_id
        self.interaction_id: Optional[str] = None

    def run(self):
        try:
            img = self.ai_engine.refine_areas(
                self.current_livery, self.mask, self.notes, area_guide=self.guide, area_count=self.area_count,
                previous_interaction_id=self.previous_interaction_id, references=self.references)
            self.interaction_id = self.ai_engine.last_interaction_id
            scale = getattr(self.ai_engine, "last_area_scale", 1.0)
            n = self.area_count
            note = f"{n} area{'s' if n > 1 else ''} repainted, rest untouched"
            if scale < 0.99:
                note += (f" (edited at {scale:.0%} resolution - the areas are spread wide; mark areas closer "
                         "together for full detail)")
            self.finished.emit(img, note)
        except Exception as e:
            self.error.emit(str(e))


class StickerWorker(QThread):
    """Background worker for AI stickers: transparent stickers for the selected areas, cut into separate pieces."""

    finished = Signal(object, str)  # (list of src.core.stickers.Sticker, status note)
    error = Signal(str)

    def __init__(self, ai_engine: AIEngine, livery: Image.Image, mask: Image.Image, notes: str,
                 references: Optional[List[Tuple[Image.Image, str]]] = None,
                 template: Optional[Image.Image] = None):
        super().__init__()
        self.ai_engine = ai_engine
        self.livery = livery
        self.mask = mask
        self.notes = notes
        self.references = list(references or [])
        self.template = template

    def run(self):
        try:
            from src.core import stickers

            sheet = self.ai_engine.generate_stickers(self.livery, self.mask, self.notes, references=self.references,
                                                     template=self.template)
            self.finished.emit(stickers.split(sheet, np.asarray(self.mask)), "")
        except Exception as e:
            self.error.emit(str(e))


class InstallWorker(QThread):
    """Background worker for livery processing, DDS compression, and AMS2 install."""

    success = Signal(object, object)  # (Path, Optional[Path])
    error = Signal(str)

    def __init__(
        self,
        car_folder: str,
        livery_id: int,
        team_name: str,
        driver: str,
        texture_image: Image.Image,
        finish_type: str,
        custom_preview_image: Optional[Image.Image] = None,
        base_livery: str = "Default",
        extra_textures: Optional[Dict[str, Image.Image]] = None,
        install_kwargs: Optional[dict] = None,
        edge_template: Optional[Image.Image] = None,
        finish_job: Optional[dict] = None,
        gear: Optional[Tuple[Dict[str, Image.Image], List[str]]] = None,
    ):
        super().__init__()
        self.gear = gear  # (helmet / suit images to write, slot keys to remove) - see src/core/driver_gear.py
        self.gear_report: dict = {}
        self.car_folder = car_folder
        self.livery_id = livery_id
        self.team_name = team_name
        self.driver = driver
        self.texture_image = texture_image
        self.finish_type = finish_type
        self.custom_preview_image = custom_preview_image
        self.base_livery = base_livery
        self.extra_textures = extra_textures or {}
        self.install_kwargs = install_kwargs or {}  # keep_existing / body_alpha / ... (editing an installed livery)
        self.edge_template = edge_template  # template for game-only panel-edge padding (None = no padding)
        self.finish_job = finish_job  # layer finishes / special base -> alpha + chrome maps (None = gloss level only)
        self.report: dict = {}

    def run(self):
        try:
            self.texture_image, finish_textures = game_textures(self.texture_image, self.edge_template,
                                                                self.finish_job)
            if self.finish_job is not None:
                self.finish_type = "__preserve__"          # the alpha was just built from the layer finishes
                self.install_kwargs.pop("body_alpha", None)
            target_dir, backup = LiveryInstaller.install_livery(
                car_folder_name=self.car_folder,
                livery_id=self.livery_id,
                team_name=self.team_name,
                driver=self.driver,
                texture_image=self.texture_image,
                finish_type=self.finish_type,
                custom_preview_image=self.custom_preview_image,
                base_livery=self.base_livery,
                extra_textures=self.extra_textures,
                report=self.report,
                finish_textures=finish_textures or None,
                **self.install_kwargs,
            )
            if self.gear and (self.gear[0] or self.gear[1]):
                from src.core.driver_gear import install_gear
                self.gear_report = install_gear(self.car_folder, self.livery_id, self.gear[0], self.gear[1],
                                                folder=self.report.get("folder"), backup=False)
            self.success.emit(target_dir, backup)
        except Exception as e:
            self.error.emit(str(e))


class ExportWorker(QThread):
    """Background worker for ZIP package generation."""

    success = Signal(object)  # Path
    error = Signal(str)

    def __init__(
        self,
        car_folder: str,
        livery_id: int,
        team_name: str,
        driver: str,
        texture_image: Image.Image,
        output_zip_path: Path,
        finish_type: str,
        custom_preview_image: Optional[Image.Image] = None,
        base_livery: str = "Default",
        extra_textures: Optional[Dict[str, Image.Image]] = None,
        edge_template: Optional[Image.Image] = None,
        finish_job: Optional[dict] = None,
        gear_textures: Optional[Dict[str, Image.Image]] = None,
        export_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        self.export_kwargs = export_kwargs or {}  # raw_textures / body_alpha of a stock livery
        self.gear_textures = gear_textures or {}
        self.edge_template = edge_template
        self.finish_job = finish_job
        self.base_livery = base_livery
        self.extra_textures = extra_textures or {}
        self.car_folder = car_folder
        self.livery_id = livery_id
        self.team_name = team_name
        self.driver = driver
        self.texture_image = texture_image
        self.output_zip_path = output_zip_path
        self.finish_type = finish_type
        self.custom_preview_image = custom_preview_image

    def run(self):
        try:
            self.texture_image, finish_textures = game_textures(self.texture_image, self.edge_template,
                                                                self.finish_job)
            if self.finish_job is not None:
                self.finish_type = "__preserve__"
                self.export_kwargs.pop("body_alpha", None)
            out_path = LiveryExporter.export_to_zip(
                car_folder_name=self.car_folder,
                livery_id=self.livery_id,
                team_name=self.team_name,
                driver=self.driver,
                texture_image=self.texture_image,
                output_zip_path=self.output_zip_path,
                finish_type=self.finish_type,
                custom_preview_image=self.custom_preview_image,
                base_livery=self.base_livery,
                extra_textures=self.extra_textures,
                finish_textures=finish_textures or None,
                gear_textures=self.gear_textures,
                **self.export_kwargs,
            )
            self.success.emit(out_path)
        except Exception as e:
            self.error.emit(str(e))


class GearInstallWorker(QThread):
    """Installs only the helmet / suit textures into a livery slot (the livery itself is left alone)."""

    success = Signal(object)  # report dict
    error = Signal(str)

    def __init__(self, car_folder: str, livery_id: int, images: Dict[str, Image.Image], remove: List[str],
                 fallback_folder: str):
        super().__init__()
        self.car_folder, self.livery_id, self.images, self.remove = car_folder, livery_id, images, remove
        self.fallback_folder = fallback_folder

    def run(self):
        try:
            from src.core.driver_gear import install_gear
            self.success.emit(install_gear(self.car_folder, self.livery_id, self.images, self.remove,
                                           fallback_folder=self.fallback_folder))
        except Exception as e:
            self.error.emit(str(e))


class QuickInstallWorker(QThread):
    """Background worker for installing pre-made livery files directly without AI."""

    success = Signal(object, object)  # (Path, Optional[Path])
    error = Signal(str)

    def __init__(
        self,
        file_path: Path,
        car_folder: str,
        livery_id: int,
        team_name: str,
        driver: str,
        finish_type: str,
        custom_preview_image: Optional[Image.Image] = None,
        base_livery: str = "Default",
    ):
        super().__init__()
        self.base_livery = base_livery
        self.file_path = file_path
        self.car_folder = car_folder
        self.livery_id = livery_id
        self.team_name = team_name
        self.driver = driver
        self.finish_type = finish_type
        self.custom_preview_image = custom_preview_image

    def run(self):
        try:
            target_dir, backup = LiveryInstaller.install_livery_from_file(
                file_path=self.file_path,
                car_folder_name=self.car_folder,
                livery_id=self.livery_id,
                team_name=self.team_name,
                driver=self.driver,
                finish_type=self.finish_type,
                custom_preview_image=self.custom_preview_image,
                base_livery=self.base_livery,
            )
            self.success.emit(target_dir, backup)
        except Exception as e:
            self.error.emit(str(e))


# ==============================================================================
# Main Window Class
# ==============================================================================


class MainWindow(QMainWindow):
    """Main window for AMS2 AI Livery Studio."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.resize(1200, 820)
        self.setMinimumSize(950, 700)

        self.ai_engine = AIEngine()
        self._gen_worker: Optional[GenerationWorker] = None
        self._refine_worker: Optional[RefinementWorker] = None
        self._install_worker: Optional[InstallWorker] = None
        self._quick_install_worker: Optional[QuickInstallWorker] = None
        self._export_worker: Optional[ExportWorker] = None
        # Set when a livery is opened from AMS2: lets Install update it in place, rebuilding only what changed
        self._loaded_livery: Optional[LoadedLivery] = None
        self._gloss_changed_since_load = False

        self._build_menu()
        self._build_ui()
        self._check_initial_setup()

    def _build_menu(self):
        menu_bar = self.menuBar()

        # File Menu
        file_menu = menu_bar.addMenu("&File")

        action_open_livery = QAction("&Open Existing Livery...", self)
        action_open_livery.setToolTip("Load an existing livery from AMS2 Overrides or disk to edit and refine")
        action_open_livery.triggered.connect(self._open_load_livery_dialog)
        file_menu.addAction(action_open_livery)
        file_menu.addSeparator()

        # Paint Editor projects: all layers in one .ams2paint file. Window shortcuts, so they work on every tab.
        for text, key, slot in (("Open &Project...", "Ctrl+O", lambda: self._open_project()),
                                ("&Save Project", "Ctrl+S", lambda: self._save_project()),
                                ("Save Project &As...", "Ctrl+Shift+S", lambda: self._save_project(save_as=True))):
            act = QAction(text, self)
            act.setShortcut(QKeySequence(key))
            act.triggered.connect(lambda _=False, s=slot: s())
            file_menu.addAction(act)
        file_menu.addSeparator()

        action_pack = QAction("&Copy Prompt + Images for Other AI...", self)
        action_pack.setShortcut("Ctrl+Shift+C")
        action_pack.triggered.connect(self._on_create_prompt_pack)
        file_menu.addAction(action_pack)

        action_import_ext = QAction("&Import Result from Other AI...", self)
        action_import_ext.triggered.connect(lambda: self._import_external_result())
        file_menu.addAction(action_import_ext)
        file_menu.addSeparator()

        action_settings = QAction("Settings / API &Key...", self)
        action_settings.triggered.connect(self._open_settings)
        file_menu.addAction(action_settings)

        file_menu.addSeparator()

        action_exit = QAction("E&xit", self)
        action_exit.triggered.connect(self.close)
        file_menu.addAction(action_exit)

        # Tools Menu
        tools_menu = menu_bar.addMenu("&Tools")

        action_open_ams2 = QAction("Open &AMS2 Overrides Folder", self)
        action_open_ams2.triggered.connect(self._open_overrides_folder)
        tools_menu.addAction(action_open_ams2)

        action_paint = QAction("Open Current Version in &Paint Editor", self)
        action_paint.triggered.connect(self._open_paint_editor)
        tools_menu.addAction(action_paint)
        tools_menu.addSeparator()

        action_align = QAction("Re-&align Current Version to Template", self)
        action_align.setToolTip("Snap a drifted AI result back onto the template's panels")
        action_align.triggered.connect(self._realign_current)
        tools_menu.addAction(action_align)

        self.action_lock = QAction("&Lock AI Results to Template (auto-align)", self, checkable=True)
        self.action_lock.setChecked(config.get("lock_to_template", True))
        self.action_lock.toggled.connect(lambda v: config.set("lock_to_template", v))
        tools_menu.addAction(self.action_lock)

        self.action_clip = QAction("&Clip AI Paint to UV Islands", self, checkable=True)
        self.action_clip.setChecked(config.get("clip_to_islands", True))
        self.action_clip.toggled.connect(lambda v: config.set("clip_to_islands", v))
        tools_menu.addAction(self.action_clip)

        self.action_clean_edges = QAction("&Pad Panel Edges on Install (hides dark seams in game)", self,
                                          checkable=True)
        self.action_clean_edges.setToolTip(
            "When installing or exporting, spreads each panel's edge colours a few pixels into the empty background "
            "around it, so the game's texture filtering doesn't show a dark line along panel edges at a distance.\n"
            "Only the installed file gets this - the versions you see and edit keep clean edges, and the paint "
            "inside the panels is never changed.")
        self.action_clean_edges.setChecked(config.get("clean_panel_edges", True))
        self.action_clean_edges.toggled.connect(lambda v: config.set("clean_panel_edges", v))
        tools_menu.addAction(self.action_clean_edges)

        self.action_orient = QAction("&Fix Rotated Panels (extra AI call per rotated panel)", self, checkable=True)
        self.action_orient.setToolTip(
            "For templates whose placeholder numbers show a panel is stored sideways/upside-down (PSD), repaint that "
            "panel upright in a second pass and rotate it back into place")
        self.action_orient.setChecked(config.get("orientation_pass", True))
        self.action_orient.toggled.connect(lambda v: config.set("orientation_pass", v))
        tools_menu.addAction(self.action_orient)
        tools_menu.addSeparator()

        action_clear_cache = QAction("&Clear Template Cache", self)
        action_clear_cache.triggered.connect(self._clear_cache)
        tools_menu.addAction(action_clear_cache)

        # Go Menu: the main tabs
        go_menu = menu_bar.addMenu("&Go")
        self._tab_actions = []
        for i, name in enumerate(["&AI Generation", "&Paint Editor", "&Wheels / Rims", "&Helmet && Suit",
                                  "&Install && Export", "&Template Notes"]):
            act = QAction(name, self)
            act.setShortcut(QKeySequence(f"Alt+{i + 1}"))
            act.triggered.connect(lambda _=False, idx=i: self.tabs.setCurrentIndex(idx))
            go_menu.addAction(act)
            self._tab_actions.append(act)

        # Help Menu
        help_menu = menu_bar.addMenu("&Help")
        self._help_menu = help_menu
        action_wheels = QAction("How do &wheels / rims work?", self)
        action_wheels.triggered.connect(self._show_wheels_help)
        help_menu.addAction(action_wheels)
        action_gear = QAction("How do &helmets && suits work?", self)
        action_gear.triggered.connect(self._show_gear_help)
        help_menu.addAction(action_gear)
        action_about = QAction("&About", self)
        action_about.triggered.connect(self._show_about)
        help_menu.addAction(action_about)

    def _build_ui(self):
        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 4)
        main_layout.setSpacing(0)

        # Document-style tabs across the top, like Photoshop / GIMP
        self.tabs = QTabWidget()
        self.tabs.setObjectName("MainTabs")
        self.tabs.setDocumentMode(True)
        self.tabs.setStyleSheet(MAIN_TABS_QSS)
        main_layout.addWidget(self.tabs, 1)

        # ---------------------------------------------------------------- tab 1: AI Generation
        ai_tab = QWidget()
        ai_layout = QHBoxLayout(ai_tab)
        ai_layout.setContentsMargins(10, 10, 10, 6)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 4, 0)
        left_layout.setSpacing(8)

        self.wireframe_panel = WireframePanel(self)
        self.wireframe_panel.wireframeLoaded.connect(self._on_wireframe_loaded)
        left_layout.addWidget(self.wireframe_panel)

        self.reference_panel = ReferencePanel(self)
        self.reference_panel.openPromptEditorRequested.connect(self._open_prompt_editor)
        left_layout.addWidget(self.reference_panel, 1)
        splitter.addWidget(left_container)

        self.preview_panel = PreviewPanel(self)
        self.preview_panel.generateRequested.connect(self._on_generate_livery)
        self.preview_panel.promptPackRequested.connect(self._on_create_prompt_pack)
        self.preview_panel.refineRequested.connect(self._on_refine_livery)
        self.preview_panel.commitRequested.connect(self._on_commit_livery)
        self.preview_panel.loadLiveryRequested.connect(self._open_load_livery_dialog)
        self.preview_panel.paintEditorRequested.connect(self._open_paint_editor)
        self.preview_panel.revisionChanged.connect(self._on_revision_changed)
        self.preview_panel.finishChanged.connect(self._on_finish_changed_by_user)
        self.preview_panel.customPreviewChanged.connect(lambda _img: self._refresh_install_summary())
        splitter.addWidget(self.preview_panel)
        splitter.setSizes([480, 720])
        ai_layout.addWidget(splitter)
        self.tabs.addTab(ai_tab, "1 · AI Generation")

        # ---------------------------------------------------------------- tab 2: Paint Editor
        self.paint_editor = PaintEditorWidget(self, embedded=True)
        self.paint_editor.applied.connect(self._on_editor_applied)
        self.paint_editor.openLiveryRequested.connect(self._open_load_livery_dialog)
        self.paint_editor.useCurrentVersionRequested.connect(lambda: self._sync_editor(force=True))
        self.paint_editor.guide_provider = lambda: self.wireframe_panel.get_wireframe()
        self.paint_editor.aiEditRequested.connect(self._on_editor_ai_edit)
        self.paint_editor.aiStickersRequested.connect(self._on_editor_ai_stickers)
        self.paint_editor.set_ai_edit_available(True)
        self.tabs.addTab(self.paint_editor, "2 · Paint Editor")
        self._editor_menu_actions = [self.menuBar().insertMenu(self._help_menu.menuAction(), m)
                                     for m in self.paint_editor.menus()]
        self._applying_edit = False
        self._opening_project = False

        # ---------------------------------------------------------------- tab 3: Wheels
        self.wheels_panel = WheelsPanel(
            ai_engine=self.ai_engine,
            body_provider=self.preview_panel.get_generated_image,
            parent=self,
        )
        self.wheels_panel.statusMessage.connect(self.status_bar_message)
        self.wheels_panel.busyChanged.connect(self._on_wheels_busy)
        self.wheels_panel.paintEditorRequested.connect(self._open_wheel_editor)
        wheels_tab = QWidget()
        wl = QVBoxLayout(wheels_tab)
        wl.setContentsMargins(10, 10, 10, 6)
        wl.addWidget(self.wheels_panel)
        self.tabs.addTab(wheels_tab, "3 · Wheels / Rims")

        # ---------------------------------------------------------------- tab 4: Helmet & Suit
        self.gear_panel = DriverGearPanel(
            ai_engine=self.ai_engine,
            body_provider=self.preview_panel.get_generated_image,
            context_provider=lambda: (self.deployment_panel.get_team_name(), self.deployment_panel.get_driver()),
            parent=self,
        )
        self.gear_panel.statusMessage.connect(self.status_bar_message)
        self.gear_panel.busyChanged.connect(self._on_wheels_busy)
        self.gear_panel.paintEditorRequested.connect(self._open_gear_editor)
        self.gear_panel.installRequested.connect(self._on_install_gear)
        self.gear_panel.changed.connect(self._refresh_install_summary)
        gear_tab = QWidget()
        gl = QVBoxLayout(gear_tab)
        gl.setContentsMargins(10, 10, 10, 6)
        gl.addWidget(self.gear_panel)
        self.tabs.addTab(gear_tab, "4 · Helmet && Suit")
        self._gear_tab = gear_tab

        # ---------------------------------------------------------------- tab 4: Install & Export
        install_tab = QWidget()
        il = QHBoxLayout(install_tab)
        il.setContentsMargins(10, 10, 10, 6)
        il.setSpacing(10)
        left = QVBoxLayout()
        self.deployment_panel = DeploymentPanel(self)
        left.addWidget(self.deployment_panel)
        left.addStretch()
        il.addLayout(left, 1)
        right = QVBoxLayout()
        right.addWidget(self._build_install_summary())
        self.actions_panel = ActionsPanel(self)
        self.actions_panel.installRequested.connect(self._on_install_livery)
        self.actions_panel.quickInstallRequested.connect(self._on_quick_install)
        self.actions_panel.exportRequested.connect(self._on_export_zip)
        self.actions_panel.restoreRequested.connect(self._on_restore_backup)
        right.addWidget(self.actions_panel)
        right.addStretch()
        il.addLayout(right, 1)
        self.tabs.addTab(install_tab, "5 · Install && Export")
        self._install_tab = install_tab

        # ---------------------------------------------------------------- tab 5: Template Notes
        self.template_notes_panel = TemplateNotesPanel(self)
        self.template_notes_panel.statusMessage.connect(self.status_bar_message)
        self.template_notes_panel.notesChanged.connect(self._on_template_notes_changed)
        self.tabs.addTab(self.template_notes_panel, "6 · Template Notes")
        self.wireframe_panel.notesRequested.connect(
            lambda: self.tabs.setCurrentWidget(self.template_notes_panel))

        # Gloss level sits right under Base Livery: together they decide the in-game finish
        self.deployment_panel.add_finish_row(self.preview_panel.combo_finish, self.preview_panel.lbl_base_hint)

        # Keep the Gloss control's "on '<base>' base paint" hint in sync with the Base Livery
        self.deployment_panel.configChanged.connect(
            lambda: self.preview_panel.set_base_livery_hint(self.deployment_panel.get_base_livery())
        )
        self.deployment_panel.configChanged.connect(self._refresh_install_summary)
        self.deployment_panel.profileChanged.connect(
            lambda _p: self.preview_panel.set_base_livery_hint(self.deployment_panel.get_base_livery())
        )
        self.preview_panel.set_base_livery_hint(self.deployment_panel.get_base_livery())

        # Corner of the tab bar: current version + one-click install, visible from every tab
        corner = QWidget()
        cl = QHBoxLayout(corner)
        cl.setContentsMargins(0, 2, 8, 2)
        cl.setSpacing(8)
        cl.addWidget(self._build_car_chip())
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet("color: #3c404b;")
        cl.addWidget(sep)
        # Current-version text: shown in the Install button's tooltip (the AI tab already shows it), which keeps
        # the corner narrow enough for all four tabs at the default window size.
        self.lbl_corner_version = QLabel("No livery yet")
        self.btn_corner_install = QPushButton("💾 Install to AMS2")
        self.btn_corner_install.setToolTip("Nothing to install yet - generate, paint or load a livery first")
        self.btn_corner_install.setStyleSheet(
            "QPushButton { background-color: #2e7d32; color: white; font-weight: bold; border: none;"
            " border-radius: 3px; padding: 4px 12px; font-size: 11px; }"
            "QPushButton:hover { background-color: #388e3c; }"
            "QPushButton:disabled { background-color: #2a2c30; color: #5d6168; }")
        self.btn_corner_install.clicked.connect(self._on_install_livery)
        self.btn_corner_install.setEnabled(False)
        cl.addWidget(self.btn_corner_install)
        self.tabs.setCornerWidget(corner, Qt.Corner.TopRightCorner)

        self.tabs.currentChanged.connect(self._on_tab_changed)
        self._on_tab_changed(0)

        # Menu bar, top right: what the AI requests cost since the app was opened (visible from every tab)
        self.lbl_ai_cost = QLabel()
        self.lbl_ai_cost.setStyleSheet("font-size: 12px; padding: 2px 12px;")
        self.menuBar().setCornerWidget(self.lbl_ai_cost, Qt.Corner.TopRightCorner)
        self._cost_timer = QTimer(self)
        self._cost_timer.setInterval(1000)
        self._cost_timer.timeout.connect(self._refresh_ai_cost)
        self._cost_timer.start()
        self._refresh_ai_cost()

        # Bottom Custom Status Bar
        self.status_bar = CustomStatusBar(self)
        main_layout.addWidget(self.status_bar)

        self.deployment_panel.profileChanged.connect(self.wheels_panel.set_profile)
        self.wheels_panel.set_profile(self.deployment_panel.profile)
        self.deployment_panel.profileChanged.connect(self.gear_panel.set_profile)
        self.gear_panel.set_profile(self.deployment_panel.profile)
        self.deployment_panel.configChanged.connect(self._update_gear_target)
        self._update_gear_target()

    def _refresh_ai_cost(self) -> None:
        text = costs.summary()
        if text != self.lbl_ai_cost.text():
            self.lbl_ai_cost.setText(text)
            self.lbl_ai_cost.setToolTip(costs.details())
            self.lbl_ai_cost.adjustSize()
            bar = self.menuBar()                        # the corner only makes room again when it is set anew
            bar.setCornerWidget(self.lbl_ai_cost, Qt.Corner.TopRightCorner)
            self.lbl_ai_cost.show()

    def _build_car_chip(self) -> QWidget:
        """
        Car picker + slot summary in the tab-bar corner, visible from every tab. The car decides the template
        notes the AI gets, the wheels on offer and where the livery installs, so it should be picked first -
        not discovered on the last tab. Shares the Install & Export tab's car list and stays in sync with it.
        """
        dp = self.deployment_panel
        chip = QWidget()
        lay = QHBoxLayout(chip)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lbl = QLabel("🏎 Car")
        lbl.setStyleSheet("color: #8c9099; font-size: 11px;")
        lay.addWidget(lbl)

        self.combo_corner_car = QComboBox()
        self.combo_corner_car.setModel(dp.combo_car.model())
        self.combo_corner_car.setEditable(True)
        self.combo_corner_car.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.combo_corner_car.setMinimumWidth(170)
        self.combo_corner_car.setMaxVisibleItems(20)
        self.combo_corner_car.setToolTip("The AMS2 car this livery is for (type to search). Same setting as "
                                         "Car Folder on the Install & Export tab.")
        completer = QCompleter(self.combo_corner_car.model(), self.combo_corner_car)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.combo_corner_car.setCompleter(completer)
        self.combo_corner_car.setStyleSheet(
            "QComboBox { background-color: #1e2026; border: 1px solid #3c404b; border-radius: 3px;"
            " padding: 2px 6px; color: #ffffff; font-size: 11px; }"
            "QComboBox:focus { border-color: #0078d4; }")
        self.combo_corner_car.setCurrentText(dp.get_car_folder())
        self.combo_corner_car.textActivated.connect(self._on_corner_car_chosen)
        lay.addWidget(self.combo_corner_car)

        self.btn_corner_slot = QPushButton()
        self.btn_corner_slot.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_corner_slot.setToolTip("Livery slot, team, base livery and gloss - click to change them")
        self.btn_corner_slot.setStyleSheet(
            "QPushButton { background: transparent; border: none; color: #82b1ff; font-size: 11px;"
            " padding: 2px 4px; }"
            "QPushButton:hover { color: #ffffff; text-decoration: underline; }")
        self.btn_corner_slot.clicked.connect(lambda: self.tabs.setCurrentWidget(self._install_tab))
        lay.addWidget(self.btn_corner_slot)

        dp.combo_car.currentTextChanged.connect(self._sync_corner_car)
        dp.configChanged.connect(self._refresh_corner_slot)
        self._refresh_corner_slot()
        return chip

    def _on_corner_car_chosen(self, text: str) -> None:
        text = (text or "").strip()
        dp = self.deployment_panel
        if dp.combo_car.findText(text) == -1:
            # typed something that isn't a car folder - put the real choice back
            self.combo_corner_car.setCurrentText(dp.get_car_folder())
            self.status_bar_message(f"No car folder called '{text}' in your AMS2 Overrides.")
            return
        if text != dp.get_car_folder():
            dp.combo_car.setCurrentText(text)

    def _sync_corner_car(self, text: str) -> None:
        if not hasattr(self, "combo_corner_car") or self.combo_corner_car.currentText() == text:
            return
        self.combo_corner_car.blockSignals(True)
        self.combo_corner_car.setCurrentText(text)
        self.combo_corner_car.blockSignals(False)

    def _refresh_corner_slot(self) -> None:
        if not hasattr(self, "btn_corner_slot"):
            return
        dp = self.deployment_panel
        team = dp.get_team_name() or "no team"
        if len(team) > 18:
            team = team[:17] + "…"
        self.btn_corner_slot.setText(f"Slot #{dp.get_livery_id()} · {team} ⚙")

    def _build_install_summary(self) -> QGroupBox:
        box = QGroupBox("VERSION TO INSTALL")
        v = QHBoxLayout(box)
        v.setContentsMargins(12, 14, 12, 12)
        v.setSpacing(12)
        self.lbl_install_thumb = QLabel()
        self.lbl_install_thumb.setFixedSize(180, 180)
        self.lbl_install_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_install_thumb.setStyleSheet("background: #14161a; border: 1px solid #2e323b; border-radius: 4px;"
                                             " color: #555c68;")
        v.addWidget(self.lbl_install_thumb)
        self.lbl_install_info = QLabel()
        self.lbl_install_info.setWordWrap(True)
        self.lbl_install_info.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.lbl_install_info.setStyleSheet("color: #b8beca; font-size: 11px;")
        v.addWidget(self.lbl_install_info, 1)
        return box

    def _refresh_install_summary(self) -> None:
        if not hasattr(self, "lbl_install_thumb"):
            return
        rev = self.preview_panel.current_revision()
        if rev is None:
            self.lbl_install_thumb.setPixmap(QPixmap())
            self.lbl_install_thumb.setText("No livery")
            self.lbl_install_info.setText("Generate a livery (AI Generation tab), paint one (Paint Editor tab) or "
                                          "load an existing one first.")
            return
        thumb = rev.image.copy()
        thumb.thumbnail((178, 178))
        self.lbl_install_thumb.setPixmap(pil_to_qpixmap(thumb))
        dp = self.deployment_panel
        state = "✅ committed" if rev.committed else "draft (not committed yet)"
        edits = ""
        if getattr(self, "paint_editor", None) is not None and self.paint_editor.is_dirty():
            edits = "<br><span style='color:#ffb74d'>⚠ The Paint Editor has edits that aren't applied yet - " \
                    "you'll be asked to apply them before installing.</span>"
        wheels = " + custom rims" if self.wheels_panel.get_extra_textures() else ""
        g_images, g_remove = self.gear_panel.gear_to_install(dp.get_car_folder(), dp.get_livery_id())
        if g_images:
            wheels += " + helmet / suit"
        elif g_remove:
            wheels += " (helmet / suit back to default)"
        update = ""
        plan = self._existing_livery_plan()
        if plan is not None:
            update = f"<br><br><span style='color:#81c784'>♻ {plan['summary']}.</span>"
        self.lbl_install_info.setText(
            f"<b style='color:white; font-size:13px'>{rev.label}</b> &nbsp; <span>{state}</span><br><br>"
            f"Car: <b>{dp.get_car_folder() or '—'}</b><br>"
            f"Slot: <b>#{dp.get_livery_id()}</b> &nbsp; Team: <b>{dp.get_team_name() or '—'}</b><br>"
            f"Base livery: <b>{dp.get_base_livery()}</b> &nbsp; Gloss: <b>{self.preview_panel.get_finish()}</b>"
            f"<br>Texture: {rev.image.size[0]} × {rev.image.size[1]} px{wheels}{update}{edits}"
        )

    # ==========================================================================
    # Tabs + Paint Editor sync
    # ==========================================================================

    def _on_tab_changed(self, index: int) -> None:
        widget = self.tabs.widget(index)
        on_paint = widget is self.paint_editor
        for act in self._editor_menu_actions:
            act.setVisible(on_paint)
        if on_paint:
            if not self._opening_project:
                self._sync_editor()
        elif index == 2:
            self.wheels_panel.refresh_palette()
        elif widget is self._gear_tab:
            self.gear_panel.refresh_palette()
        if widget is self._install_tab:
            self._refresh_install_summary()

    def _on_revision_changed(self) -> None:
        rev = self.preview_panel.current_revision()
        self.lbl_corner_version.setText(f"Current: {rev.label}" if rev else "No livery yet")
        self.btn_corner_install.setEnabled(rev is not None)
        self.btn_corner_install.setToolTip(
            f"Install {rev.label} to the car and slot shown on the left (auto-backup first)" if rev
            else "Nothing to install yet - generate, paint or load a livery first")
        self.paint_editor.set_current_version_available(rev.label if rev else None)
        self._refresh_install_summary()
        if not self._applying_edit and self.tabs.currentWidget() is self.paint_editor:
            self._sync_editor()

    def _sync_editor(self, force: bool = False) -> None:
        """Opens the current version in the Paint tab unless it's already there (asks before dropping edits)."""
        pe = self.paint_editor
        rev = self.preview_panel.current_revision()
        pe.set_current_version_available(rev.label if rev else None)
        if rev is None:
            return
        if pe.source_key is rev and pe.has_content():
            return
        if pe.has_content() and not force and pe.source_key in ("blank", "project") and pe.is_dirty():
            return  # the user is painting something of their own - don't replace it
        if pe.is_dirty() and (pe.has_unsaved_changes() or not force):
            current = pe.source_key.label if isinstance(pe.source_key, LiveryRevision) else "your canvas"
            res = QMessageBox.question(
                self, "Unapplied paint edits",
                f"The Paint Editor still has unapplied edits on {current}.\n\n"
                f"Open {rev.label} instead and discard those edits?",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if res != QMessageBox.StandardButton.Discard:
                return
        guide = self.wireframe_panel.get_wireframe()
        pe.load(rev.image, guide_image=guide, project=rev.project, source_key=rev)
        if guide is None and rev.project is None:
            pe._flash("No template loaded - load the car's template in the AI Generation tab (or the Template "
                      "dock) to see and select its panels.")
        else:
            pe._flash(f"Editing {rev.label}. Press W and click panels to paint inside them.")

    def _open_project(self, path: str = "") -> None:
        """File > Open Project: a saved .ams2paint file, with all its layers, in the Paint Editor."""
        pe = self.paint_editor
        path = path or pe.ask_project_path()
        if not path:
            return
        self._opening_project = True     # don't load the current version first, only to replace it
        try:
            self.tabs.setCurrentWidget(pe)
            pe._open_project(path)
        finally:
            self._opening_project = False
        if not pe.has_content():         # it couldn't be opened: what the tab shows otherwise
            self._sync_editor()

    def _save_project(self, save_as: bool = False) -> None:
        """File > Save Project / Save Project As: what is open in the Paint Editor (shown first, so it's clear what)."""
        pe = self.paint_editor
        self.tabs.setCurrentWidget(pe)
        if pe.has_content():
            pe._save_project(save_as)
        else:
            QMessageBox.information(self, "Save Project", "There's nothing to save yet - generate, open or paint a "
                                                          "livery first.")

    def _on_editor_applied(self, img: Image.Image) -> None:
        pe = self.paint_editor
        pp = self.preview_panel
        src = pe.source_key
        if isinstance(src, LiveryRevision) and img.size != src.image.size:
            img = img.resize(src.image.size, Image.Resampling.LANCZOS)
        n = len(pp.revisions) + 1
        label = f"v{n} (Hand-painted)"
        self._applying_edit = True
        try:
            if pp.revisions:
                pp.add_revision(img, notes="Hand-painted in Paint Editor", label=label, project=pe.project_data())
            else:
                pp.reset_revisions(img, label=label)
                pp.revisions[0].project = pe.project_data()
        finally:
            self._applying_edit = False
        pe.mark_clean(source_key=pp.current_revision())
        self.wheels_panel.refresh_palette()
        self.gear_panel.refresh_palette()
        self._refresh_install_summary()
        pe._flash(f"Applied as {label} - it's now the current version. Keep painting, or install it from the "
                  "Install & Export tab.")
        self.status_bar.show_info(f"Hand-painted version {label} added.")

    def _confirm_editor_applied(self) -> bool:
        """Before install / export: offer to apply unapplied Paint Editor edits first."""
        pe = self.paint_editor
        if not pe.is_dirty():
            return True
        res = QMessageBox.question(
            self, "Unapplied paint edits",
            "The Paint Editor has edits that haven't been applied to a version yet.\n\n"
            "Apply them as a new version first? (No = use the current version without them)",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        if res == QMessageBox.StandardButton.Cancel:
            return False
        if res == QMessageBox.StandardButton.Yes:
            pe._apply()
        return True

    def status_bar_message(self, msg: str):
        self.status_bar.show_info(msg)

    def _on_wheels_busy(self, busy: bool, msg: str):
        self.actions_panel.set_busy(busy)
        if busy:
            self.status_bar.show_busy(msg)
        else:
            self.status_bar.show_info("Ready")

    def _check_initial_setup(self):
        """Notifies user if API key is needed."""
        if not self.ai_engine.is_configured():
            self.status_bar.show_info(
                "Gemini API key is not configured. Click Settings to set up your Google AI Studio key."
            )

    def _open_settings(self):
        dialog = SettingsDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.ai_engine.set_api_key(config.api_key)
            self.deployment_panel._populate_car_folders()
            self.status_bar.show_info("Settings updated successfully.")

    def _open_overrides_folder(self):
        path = config.ams2_overrides_path
        path.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(path))
        else:
            subprocess.run(["xdg-open", str(path)])

    def _clear_cache(self):
        cache_dir = get_cache_dir()
        cleanup_dir(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.status_bar.show_info("Template cache cleared.")
        QMessageBox.information(self, "Cache Cleared", "Offline template cache has been cleaned.")

    def _show_wheels_help(self):
        from src.ui.wheels_panel import HOW_IT_WORKS

        self.tabs.setCurrentIndex(2)
        QMessageBox.information(self, "Wheels & rims in AMS2", HOW_IT_WORKS)

    def _show_about(self):
        QMessageBox.about(
            self,
            f"About {APP_NAME}",
            f"<b>{APP_NAME}</b> v{APP_VERSION}<br><br>"
            "AI-Powered Livery Studio for Automobilista 2.<br>"
            "Generates 4K game-ready DDS textures (BC3/DXT5 + Mipmaps) with Alpha-channel reflectivity shaders "
            "and injects them into AMS2's XML override system with automatic backup and rollback.<br><br>"
            "Built with PySide6, Pillow, DirectXTex texconv, and Google Gemini image models.",
        )

    # ==========================================================================
    # Generation Workflow
    # ==========================================================================

    def _on_wireframe_loaded(self, img: Image.Image, name: str):
        """Passes loaded wireframe into the preview viewport (overlay) and the Paint Editor (panel guide)."""
        self.preview_panel.set_wireframe(img)
        self.paint_editor.set_guide_image(img)
        from src.core.template_fit import sheet_size

        self._remember_sheet_shape(self.deployment_panel.get_car_folder(), sheet_size(img.size))
        self.template_notes_panel.set_template(img, name)
        self._on_template_notes_changed()

    def _on_template_notes_changed(self) -> None:
        self.wireframe_panel.set_notes_summary(self.template_notes_panel.summary())

    def _assemble_current_prompts(self) -> Tuple[str, str]:
        """Synthesizes structured user prompt and system instruction strictly from references and style text."""
        ref_roles = [role for _, role in self.reference_panel.get_references()]
        user_prompt = AIEngine.build_default_user_prompt(
            car_name=self.deployment_panel.get_car_folder(),
            template_name=self.wireframe_panel.current_name,
            user_guidance=self.reference_panel.get_prompt(),
            reference_roles=ref_roles,
            finish=self.preview_panel.get_finish(),
        )
        sys_instruction = AIEngine.build_default_system_instruction()
        return user_prompt, sys_instruction

    def _open_prompt_editor(self):
        """Opens interactive dialog allowing the user to view and edit the model prompt and instructions."""
        custom = self.reference_panel.get_custom_prompt()
        if custom:
            user_prompt, sys_inst = custom
        else:
            user_prompt, sys_inst = self._assemble_current_prompts()

        dialog = PromptEditorDialog(
            current_user_prompt=user_prompt,
            current_system_instruction=sys_inst,
            template_name=self.wireframe_panel.current_name,
            wireframe=self.wireframe_panel.get_wireframe(),
            references=self.reference_panel.get_references(),
            regenerate_callback=self._assemble_current_prompts,
            parent=self,
        )
        dialog.promptApplied.connect(self._on_custom_prompt_applied)
        dialog.exec()

    def _on_custom_prompt_applied(self, user_prompt: str, sys_inst: str):
        self.reference_panel.set_custom_prompt(user_prompt, sys_inst)
        self.status_bar.show_info("Custom prompt applied and saved for generation.")

    def _on_generate_livery(self):
        wireframe = self.wireframe_panel.get_wireframe()
        references = self.reference_panel.get_references()
        guidance = self.reference_panel.get_prompt()

        if not wireframe and not guidance and not references:
            QMessageBox.warning(
                self,
                "Input Required",
                "Please load a wireframe template, enter a design prompt, or upload reference images before generating.",
            )
            return

        # Use customized prompt if the user edited it via the dialog, otherwise assemble automatically
        custom = self.reference_panel.get_custom_prompt()
        if custom:
            effective_user_prompt, effective_sys_instruction = custom
        else:
            effective_user_prompt, effective_sys_instruction = self._assemble_current_prompts()

        if not self.ai_engine.is_configured():
            res = QMessageBox.question(
                self,
                "API Key Required",
                "No Gemini API key is configured.\nWould you like to enter your Google AI Studio API key now?\n\n"
                "(Click 'No' to generate a mock test livery for preview testing)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
            )
            if res == QMessageBox.StandardButton.Yes:
                self._open_settings()
                if not self.ai_engine.is_configured():
                    return
            elif res == QMessageBox.StandardButton.No:
                # Generate Mock Texture for offline test
                self.status_bar.show_busy("Generating test livery pattern...")
                mock_img = AIEngine.generate_mock_livery(
                    wireframe=wireframe,
                    prompt=guidance,
                    finish=self.preview_panel.get_finish(),
                    team_name=self.deployment_panel.get_team_name(),
                    driver=self.deployment_panel.get_driver(),
                    livery_id=self.deployment_panel.get_livery_id(),
                    target_resolution=4096,
                )
                self._on_generation_finished(mock_img)
                return
            else:
                return

        active_model = config.get("ai_model", DEFAULT_AI_MODEL)
        finish = self.reference_panel.get_paint_finish()
        layer_finish = finish if finish in LAYERED_FINISHES else ""
        what = f"{finish} Livery (paint + stickers)" if layer_finish else "Livery Texture"
        self._set_busy(True, f"Generating 4K {what} with {active_model}...")

        self._gen_worker = GenerationWorker(
            ai_engine=self.ai_engine,
            wireframe=wireframe,
            references=references,
            prompt=effective_user_prompt,
            system_instruction=effective_sys_instruction,
            target_resolution=4096,
            layer_finish=layer_finish,
        )
        self._gen_worker.finished.connect(
            lambda img, rep, w=self._gen_worker: self._on_generation_finished(img, rep, w.interaction_id, w.layers))
        self._gen_worker.error.connect(self._on_generation_error)
        self._gen_worker.progress.connect(self.status_bar.show_busy)
        self._gen_worker.start()

    # ==========================================================================
    # Prompt Pack: use another AI website instead of the built-in Gemini call
    # ==========================================================================

    def _on_create_prompt_pack(self):
        """Saves prompt + template + references to a folder and copies them to the clipboard."""
        from src.core.prompt_pack import create_prompt_pack

        wireframe = self.wireframe_panel.get_wireframe()
        references = self.reference_panel.get_references()
        guidance = self.reference_panel.get_prompt()
        if not wireframe and not guidance and not references:
            QMessageBox.warning(
                self,
                "Input Required",
                "Please load a wireframe template, enter a design prompt, or upload reference images first.",
            )
            return

        custom = self.reference_panel.get_custom_prompt()
        user_prompt, sys_inst = custom if custom else self._assemble_current_prompts()
        root = config.get("prompt_pack_dir", "") or None
        name = self.deployment_panel.get_team_name() or self.deployment_panel.get_car_folder() or "livery"
        try:
            pack = create_prompt_pack(wireframe, references, user_prompt, sys_inst, root=root, name=name)
        except Exception as e:
            QMessageBox.critical(self, "Prompt Pack Failed", f"Could not create the prompt pack:\n\n{e}")
            return

        copy_pack_to_clipboard(pack, "all")
        self._last_pack_dir = pack.folder
        self.status_bar.show_info(
            f"Prompt + {len(pack.image_paths)} image(s) copied to clipboard — saved in {pack.folder}"
        )
        dialog = PromptPackDialog(pack, parent=self)
        dialog.importResultRequested.connect(lambda d: self._import_external_result(d, dialog))
        dialog.exec()

    def _import_external_result(self, start_dir: str = "", dialog: Optional[QDialog] = None):
        """Loads an image made by another AI, undoes the pack padding, aligns it to the template."""
        from src.core.image_io import load_any_image
        from src.core.prompt_pack import find_pack_info, normalize_external_result

        start = start_dir or str(getattr(self, "_last_pack_dir", "") or Path.home() / "Downloads")
        path, _ = QFileDialog.getOpenFileName(
            dialog or self, "Import Image from Other AI", start,
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tga *.dds)",
        )
        if not path:
            return
        try:
            raw = load_any_image(path)
            info = find_pack_info(Path(path))
            if info is None and start_dir:
                info = find_pack_info(Path(start_dir) / "_")
            img = normalize_external_result(raw, info)
            img, report = fit_to_template(img, self.wireframe_panel.get_wireframe())
        except Exception as e:
            QMessageBox.critical(dialog or self, "Import Failed", f"Could not import the image:\n\n{e}")
            return

        pp = self.preview_panel
        if pp.revisions:  # keep earlier versions; the import becomes the next one
            pp.add_revision(img, notes="Imported from other AI", label=f"v{len(pp.revisions) + 1} (Other AI)")
        else:
            pp.reset_revisions(img, label="v1 (Other AI)")
        self.wheels_panel.refresh_palette()
        self.gear_panel.refresh_palette()
        extra = f" — {report}" if report else ""
        self.status_bar.show_info(f"Imported {Path(path).name} ({img.size[0]} × {img.size[1]} px){extra}")
        if dialog is not None:
            dialog.accept()

    @staticmethod
    def _layers_project(layers: LiveryLayers):
        """Paint + stickers as Paint Editor layers: the paint carries the finish, the stickers stay normal gloss."""
        from src.ui.editor.layers import ImageLayer, ProjectData, RasterLayer, new_image
        from src.ui.qt_image import pil_to_qimage

        w, h = layers.paint.size
        base = RasterLayer("Base Livery", pil_to_qimage(layers.paint))
        base.finish = layers.finish
        out = [base, RasterLayer("Paint 1", new_image(w, h))]
        if layers.stickers is not None:
            from src.core.livery_layers import separate

            parts, pieces = separate(layers.stickers)
            if parts is not None:
                sheet = RasterLayer("Gloss parts (AI)", pil_to_qimage(parts))
                sheet.finish = "Sticker"
                out.append(sheet)
            for i, st in enumerate(pieces, 1):         # one layer per logo: move / scale each with V
                logo = ImageLayer(f"Sticker {i}", pil_to_qimage(st.image))
                logo.x, logo.y = st.x, st.y
                logo.sx = logo.sy = st.scale
                out.append(logo)
        return ProjectData(w, h, out)

    @staticmethod
    def _version_layers(rev: Optional[LiveryRevision]) -> Optional[LiveryLayers]:
        """The version's paint and stickers, when its base paint has a finish and it has stickers on top. Else None."""
        if rev is None or rev.project is None:
            return None
        from src.ui.editor.layers import composite, is_sticker
        from src.ui.qt_image import qimage_to_pil

        pr = rev.project
        shown = [x for x in pr.layers if x.visible]
        paint, stickers = [x for x in shown if not is_sticker(x)], [x for x in shown if is_sticker(x)]
        if not paint or not stickers or paint[0].finish not in LAYERED_FINISHES:
            return None
        return LiveryLayers(qimage_to_pil(composite(paint, pr.width, pr.height)).convert("RGBA"),
                            qimage_to_pil(composite(stickers, pr.width, pr.height)).convert("RGBA"), paint[0].finish)

    def _match_base_livery(self, layers: Optional[LiveryLayers]) -> str:
        """Picks the car's base livery that shows the finish; back to the earlier one for a gloss design. -> note"""
        from src.core.livery_layers import pick_base_livery

        dp = self.deployment_panel
        now = dp.get_base_livery()
        if layers is None:
            before, ours = getattr(self, "_auto_base", ("", ""))
            if ours and now == ours:
                dp.set_base_livery(before)
                self._auto_base = ("", "")
                return f"base livery back to '{before}'"
            return ""
        bases = list(dp.profile.base_liveries) if dp.profile else []
        base = pick_base_livery(layers.finish, bases, layers.paint)
        if base is None:
            return f"pick a {layers.finish} Base Livery in Install & Export - no fitting one found for this car"
        if base != now:
            before = getattr(self, "_auto_base", ("", ""))
            self._auto_base = (before[0] if before[1] == now and before[0] else now, base)
            dp.set_base_livery(base)
        return f"base livery '{base}'"

    def _on_generation_finished(self, image: Image.Image, report: str = "", interaction_id: Optional[str] = None,
                                layers: Optional[LiveryLayers] = None):
        self._set_busy(False)
        base_note = self._match_base_livery(layers)
        report = "; ".join(x for x in (report, base_note) if x)
        self.preview_panel.set_generated_image(image, is_refinement=False, interaction_id=interaction_id,
                                               project=self._layers_project(layers) if layers is not None else None)
        self.wheels_panel.refresh_palette()
        self.gear_panel.refresh_palette()
        w, h = image.size
        extra = f" — {report}" if report else ""
        self.status_bar.show_info(f"Livery generated ({w} × {h} px){extra}")

    def _on_generation_error(self, err_msg: str):
        self._set_busy(False)
        self.status_bar.show_error(err_msg)
        QMessageBox.critical(
            self,
            "Generation Failed",
            f"Failed to generate livery texture from AI:\n\n{err_msg}\n\n"
            "Tip: Ensure your API key is valid and has access to Gemini image models.",
        )

    # ==========================================================================
    # Refinement & Multi-Turn Iteration Workflow
    # ==========================================================================

    def _on_refine_livery(self, notes: str):
        curr_livery = self.preview_panel.get_generated_image()
        if curr_livery is None:
            QMessageBox.warning(
                self, "No Livery Loaded", "Please generate or load a livery first before refining."
            )
            return

        annotated_img = self.preview_panel.get_annotated_image()
        wireframe = self.wireframe_panel.get_wireframe()
        references = self.reference_panel.get_references()
        finish = self.preview_panel.get_finish()

        if not self.ai_engine.is_configured():
            res = QMessageBox.question(
                self,
                "API Key Required",
                "No Gemini API key is configured.\nWould you like to enter your Google AI Studio API key now?\n\n"
                "(Click 'No' to run offline mock refinement for preview testing)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
            )
            if res == QMessageBox.StandardButton.Yes:
                self._open_settings()
                if not self.ai_engine.is_configured():
                    return
            elif res == QMessageBox.StandardButton.No:
                # Mock refinement offline
                self.status_bar.show_busy("Running offline refinement pattern...")
                iteration = len(self.preview_panel.revisions) + 1
                mock_refined = AIEngine.refine_mock_livery(
                    current_livery=curr_livery,
                    annotated_livery=annotated_img,
                    notes=notes,
                    finish=finish,
                    iteration=iteration,
                )
                self._on_refinement_finished(mock_refined, notes)
                return
            else:
                return

        active_model = config.get("ai_model", DEFAULT_AI_MODEL)
        rev = self.preview_panel.current_revision()

        canvas = self.preview_panel.canvas
        if canvas.has_areas():
            if not notes.strip():
                QMessageBox.information(
                    self, "Describe the change",
                    "Write in the notes box what should change in the marked area(s).\n"
                    "With several areas, use their numbers, e.g. '1: change the number to 44   2: add a white star'.")
                return
            n = canvas.area_count()
            self._set_busy(True, f"Refining {n} area{'s' if n > 1 else ''} with {active_model}...")
            self._area_worker = AreaEditWorker(
                self.ai_engine, curr_livery, canvas.get_area_mask(), canvas.get_area_guide(), n, notes,
                previous_interaction_id=rev.interaction_id if rev is not None else None, references=references)
            self._area_worker.finished.connect(
                lambda img, rep, n=notes, w=self._area_worker, old=self._version_layers(rev):
                self._on_area_edit_finished(img, n, rep, w, old))
            self._area_worker.error.connect(self._on_refinement_error)
            self._area_worker.start()
            return

        self._set_busy(True, f"Refining Livery with {active_model}...")

        iteration = len(self.preview_panel.revisions) + 1
        version_layers = self._version_layers(rev)
        self._refine_worker = RefinementWorker(
            ai_engine=self.ai_engine,
            current_livery=curr_livery,
            annotated_livery=annotated_img,
            notes=notes,
            wireframe=wireframe,
            references=references,
            finish=finish,
            iteration=iteration,
            target_resolution=4096,
            previous_interaction_id=rev.interaction_id if rev is not None else None,
            layer_finish=version_layers.finish if version_layers is not None else "",
        )
        self._refine_worker.finished.connect(
            lambda img, rep, n=notes, w=self._refine_worker: self._on_refinement_finished(img, n, rep,
                                                                                         w.interaction_id, w.layers))
        self._refine_worker.error.connect(self._on_refinement_error)
        self._refine_worker.start()

    def _on_area_edit_finished(self, image: Image.Image, notes: str, report: str, worker: AreaEditWorker,
                               old: Optional[LiveryLayers]):
        """An area edit comes back flat: on a version with paint + stickers, put the change in the right layer."""
        layers = None
        if old is not None:
            from src.core.livery_layers import merge_area_edit

            try:
                layers = merge_area_edit(old, image, worker.mask)
                image = layers.composite()
            except Exception as e:  # never lose a paid-for edit
                print(f"[Layers] area edit kept flat: {e}")
                report += "; layers merged into one picture"
        self._on_refinement_finished(image, notes, report, worker.interaction_id, layers)

    def _on_refinement_finished(self, image: Image.Image, notes: str, report: str = "",
                                interaction_id: Optional[str] = None, layers: Optional[LiveryLayers] = None):
        self._set_busy(False)
        self.preview_panel.set_generated_image(image, is_refinement=True, notes=notes, interaction_id=interaction_id,
                                               project=self._layers_project(layers) if layers is not None else None)
        rev_count = len(self.preview_panel.revisions)
        extra = f" — {report}" if report else ""
        self.status_bar.show_info(f"Livery refined (Revision {rev_count}){extra}")

    def _realign_current(self):
        """Tools menu: snap the current version onto the template (fixes older, drifted results)."""
        rev = self.preview_panel.current_revision()
        wf = self.wireframe_panel.get_wireframe()
        if rev is None or wf is None:
            QMessageBox.information(self, "Re-align", "Load a template in the AI Generation tab and have a livery version open first.")
            return
        from src.core.template_fit import lock_to_template

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            out, report = lock_to_template(rev.image, wf, do_clip=config.get("clip_to_islands", True),
                                       do_clean_edges=False)
            if out.size != rev.image.size:
                out = out.resize(rev.image.size, Image.Resampling.LANCZOS)
        finally:
            QApplication.restoreOverrideCursor()
        if not report.aligned and not report.clipped:
            QMessageBox.information(self, "Re-align", "Nothing to fix: " + (report.summary() or "no change needed."))
            return
        n = len(self.preview_panel.revisions) + 1
        self.preview_panel.add_revision(out, notes="Re-aligned to template", label=f"v{n} (Aligned)")
        self.preview_panel.check_overlay.setChecked(True)
        self.status_bar.show_info(f"v{n}: {report.summary()}")

    def _on_refinement_error(self, err_msg: str):
        self._set_busy(False)
        self.status_bar.show_error(err_msg)
        QMessageBox.critical(
            self,
            "Refinement Failed",
            f"Failed to refine livery texture from AI:\n\n{err_msg}\n\n"
            "Tip: Ensure your API key is valid and has quota for Gemini image models.",
        )

    def _on_commit_livery(self):
        curr_idx = self.preview_panel.current_rev_idx + 1
        self.status_bar.show_info(f"✅ Livery version {curr_idx} committed! Ready to install or export.")
        QMessageBox.information(
            self,
            "Livery Committed",
            f"Livery Revision {curr_idx} has been committed as approved!\n\n"
            "You can now install it to Automobilista 2 or export it as a shareable ZIP package.",
        )

    # ==========================================================================
    # Existing Livery Editing Workflow
    # ==========================================================================

    def _open_load_livery_dialog(self):
        current_car = self.deployment_panel.get_car_folder()
        dialog = LoadLiveryDialog(initial_car=current_car, parent=self)
        dialog.liverySelected.connect(self._on_existing_livery_loaded)
        dialog.projectSelected.connect(self._open_project)
        dialog.exec()

    def _on_existing_livery_loaded(
        self,
        texture_img: Image.Image,
        preview_img: Optional[Image.Image],
        car_folder: str,
        livery_id: int,
        team_name: str,
        meta: Optional[dict] = None,
    ):
        meta = meta or {}
        label = f"v1 (Loaded: {team_name[:18]})" if team_name else "v1 (Loaded)"
        # The body's alpha is its matte / gloss mask, not transparency: show and edit the colour opaque, keep the
        # mask for install (a matte livery used to open as an empty canvas with only its glossy stickers).
        shown = opaque_body(texture_img)
        # The game file is square (4096 x 4096); a car with a 2:3 template is edited at 4096 x 6143. Open it in that
        # shape, or everything looks squashed against the template. Install squares it again.
        shape = self._sheet_shape_for(car_folder)
        if shape and abs(shape[0] / shape[1] - shown.width / shown.height) > 0.01:
            shown = ImageProcessor.resize_keep_colour(shown, shape)
        # Remember what was loaded (before the panels below trigger a summary refresh)
        self._loaded_livery = LoadedLivery.from_meta(meta, shown, preview_img, body_mask=texture_img)
        self._gloss_changed_since_load = False
        self.preview_panel.reset_revisions(shown, label=label)
        self.preview_panel.revisions[0].project = self._split_loaded_layers(shown, texture_img)
        self._loaded_labels = self._current_label_map()   # untouched layers -> keep the installed body as is
        self.preview_panel.set_custom_preview_image(preview_img)

        if car_folder:
            if self.deployment_panel.combo_car.findText(car_folder) == -1:
                self.deployment_panel.combo_car.addItem(car_folder)
            self.deployment_panel.combo_car.setCurrentText(car_folder)

        if livery_id:
            self.deployment_panel.spin_id.setValue(livery_id)

        if team_name:
            # strip the " #51" suffix the installer adds, so re-installing doesn't produce "Team #51 #51"
            clean = team_name
            suffix = f" #{livery_id}" if livery_id else ""
            if suffix and clean.endswith(suffix):
                clean = clean[: -len(suffix)]
            self.deployment_panel.edit_team.setText(clean)

        if meta.get("base_livery"):
            self.deployment_panel.set_base_livery(meta["base_livery"])

        extras = meta.get("extra_images") or {}
        self.wheels_panel.load_existing(extras)
        self.gear_panel.load_existing(meta.get("gear") or {}, (car_folder, int(livery_id)) if car_folder else None)
        self.wheels_panel.refresh_palette()
        self.gear_panel.refresh_palette()

        self.deployment_panel.check_id_collision()
        self._refresh_install_summary()
        wheel_note = " (incl. custom rims)" if extras else ""
        if self._loaded_livery is not None and self._loaded_livery.stock:
            self.status_bar.show_info(f"Opened the stock livery '{meta.get('name') or team_name}'{wheel_note}. Edit it, "
                                      f"then Install puts it in slot #{livery_id} as your own livery.")
        elif self._loaded_livery is not None:
            self.status_bar.show_info(
                f"Loaded '{team_name}'{wheel_note}. Change anything (preview, rims, paint) and Install - only the "
                "files you changed are rewritten."
            )
        else:
            self.status_bar.show_info(f"Loaded existing livery '{team_name}'{wheel_note} into editor")

    @staticmethod
    def _split_loaded_layers(shown: Image.Image, body_mask: Image.Image):
        """
        Opens an installed livery as layers again: the whole body as 'Base Livery' (BASE PAINT, gets the base's
        matte / metallic effect) plus its stickers - read back from the BODY alpha - as a Sticker layer in
        STICKERS & DECALS. None when the alpha has no stickers to separate (the editor then opens the plain image).
        """
        from src.core.livery_edit import sticker_mask
        from src.ui.editor.layers import ProjectData, RasterLayer, new_image
        from src.ui.qt_image import pil_to_qimage

        mask = sticker_mask(body_mask)
        if mask is None:
            return None
        w, h = shown.size
        if mask.size != (w, h):
            mask = mask.resize((w, h), Image.Resampling.NEAREST)   # body opened in the template's shape
        stickers = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        stickers.paste(shown, (0, 0), mask)
        sticker_layer = RasterLayer("Stickers (from livery)", pil_to_qimage(stickers))
        sticker_layer.finish = "Sticker"
        return ProjectData(w, h, [RasterLayer("Base Livery", pil_to_qimage(shown)),
                                  RasterLayer("Paint 1", new_image(w, h)), sticker_layer])

    @staticmethod
    def _remember_sheet_shape(car: str, size) -> None:
        """Per car, the working sheet's size (template shape) - used to open installed liveries un-squashed."""
        if not car or not size:
            return
        shapes = dict(config.get("sheet_shapes", {}) or {})
        val = [int(size[0]), int(size[1])]
        if shapes.get(car) != val:
            shapes[car] = val
            config.set("sheet_shapes", shapes)

    def _sheet_shape_for(self, car: str):
        """Working-sheet size for `car`: remembered from its last install / template, else the loaded template."""
        s = (config.get("sheet_shapes", {}) or {}).get(car or "")
        if s:
            return int(s[0]), int(s[1])
        wf = self.wireframe_panel.get_wireframe()
        if wf is not None:
            from src.core.template_fit import sheet_size

            return sheet_size(wf.size)
        return None

    def _current_label_map(self):
        """Per-pixel finish labels of the current version's layers (None = all Paint / no layers)."""
        from src.ui.editor.layers import finish_label_map

        rev = self.preview_panel.current_revision()
        if rev is None or rev.project is None:
            return None
        pr = rev.project
        return finish_label_map(pr.layers, pr.width, pr.height)

    def _on_finish_changed_by_user(self, _name: str) -> None:
        """Picking a Gloss level after loading means: rebuild the body alpha with it (not the original mask)."""
        if self._loaded_livery is not None:
            self._gloss_changed_since_load = True
        self._refresh_install_summary()

    def _confirm_slot_overwrite(self, car: str, livery_id: int, allow_same_loaded: bool = True) -> bool:
        """
        Asks before an install replaces a DIFFERENT livery in the chosen slot. True = go ahead.
        No question when the slot is free, or when you're updating the livery you opened from that slot.
        """
        try:
            existing = XMLManager.check_collision(LiveryInstaller.get_car_xml_path(car), livery_id)
        except Exception:
            return True
        if not existing:
            return True
        loaded = self._loaded_livery
        if allow_same_loaded and loaded is not None and loaded.is_same_slot(car, livery_id):
            return True
        name = existing.get("name") or f"livery #{livery_id}"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Replace existing livery?")
        box.setText(f"Slot #{livery_id} on <b>{car}</b> already has the livery <b>{name}</b>.")
        box.setInformativeText(
            "Installing replaces it in the game - that livery won't show any more.\n\n"
            "The car XML is backed up first, so 'Restore Previous Backup' can bring it back.\n"
            "To keep it, choose another Livery ID instead.")
        replace = box.addButton("Replace it", QMessageBox.ButtonRole.DestructiveRole)
        other = box.addButton("Choose another slot", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(other)
        box.exec()
        if box.clickedButton() is replace:
            return True
        self.tabs.setCurrentWidget(self._install_tab)
        self.deployment_panel.spin_id.setFocus()
        self.deployment_panel.spin_id.selectAll()
        self.status_bar_message(f"Pick a different Livery ID - slot #{livery_id} has '{name}'.")
        return False

    def _finish_job(self, plan: Optional[dict] = None):
        """
        What the installer needs for the in-game finish, or None for the plain gloss-level path.
        Returns False when the user cancelled after a warning.
          labels       per-pixel finish from the Paint Editor layers of the current version (None = all Paint)
          paint_alpha  Gloss Level for Paint pixels on a normal base
          special      Matte / Metallic base -> Paint pixels get alpha 0 so the base's effect actually shows
        """
        from src.core.finish_maps import CHROME, is_chrome_base, is_special_base
        from src.ui.editor.layers import finish_label_map
        from src.utils.constants import FINISH_ALPHA_MAP, normalize_finish

        rev = self.preview_panel.current_revision()
        base = self.deployment_panel.get_base_livery()
        special = is_special_base(base)
        labels = None
        if rev is not None and rev.project is not None:
            pr = rev.project
            labels = finish_label_map(pr.layers, pr.width, pr.height)
        keeps_alpha = bool(plan) and plan.get("kwargs", {}).get("body_alpha") is not None
        loaded = getattr(self, "_loaded_labels", None)
        if keeps_alpha and labels is not None and loaded is not None and labels.shape == loaded.shape \
                and np.array_equal(labels, loaded):
            # an opened livery whose layer finishes weren't touched (its stickers were split out on load): the
            # installed mask already says the same - keep it (and reuse the body file when nothing else changed)
            labels = None
        has_chrome = labels is not None and bool((labels == CHROME).any())
        if has_chrome and not is_chrome_base(base):
            profile = self.deployment_panel.profile
            chrome_name = next((b for b in (profile.base_liveries if profile else []) if is_chrome_base(b)), None)
            if chrome_name:
                box = QMessageBox(self)
                box.setIcon(QMessageBox.Icon.Question)
                box.setWindowTitle("Use the Chrome base livery?")
                box.setText(f"This livery has Chrome layers, but the Base Livery is '{base}'.")
                box.setInformativeText(
                    "AMS2 only shows chrome maps on the car's 'Chrome' base livery - on other bases the chrome "
                    "areas come out as plain grey paint.")
                switch = box.addButton(f"Switch to '{chrome_name}'", QMessageBox.ButtonRole.AcceptRole)
                keep = box.addButton(f"Keep '{base}'", QMessageBox.ButtonRole.NoRole)
                box.addButton(QMessageBox.StandardButton.Cancel)
                box.setDefaultButton(switch)
                box.exec()
                clicked = box.clickedButton()
                if clicked is switch:
                    self.deployment_panel.set_base_livery(chrome_name)
                    base = chrome_name
                    special = False
                elif clicked is not keep:
                    return False
            else:
                QMessageBox.warning(self, "No Chrome base livery",
                                    f"'{self.deployment_panel.get_car_folder()}' has no 'Chrome' base livery, so the "
                                    "chrome areas will most likely install as plain grey paint.")
        chrome_base = is_chrome_base(base)
        if labels is None and not chrome_base and (not special or keeps_alpha):
            return None  # plain gloss level, or an opened livery whose own paint-fx mask is kept
        if has_chrome:
            profile = self.deployment_panel.profile
            if profile is not None and not profile.supports("FRESNEL"):
                QMessageBox.warning(self, "Chrome not supported",
                                    f"'{self.deployment_panel.get_car_folder()}' doesn't list SPEC / FRESNEL maps in "
                                    "its _dist.xml, so the chrome areas will install as plain grey paint.")
        return {"labels": labels, "special": special, "chrome_base": chrome_base,
                "paint_alpha": FINISH_ALPHA_MAP[normalize_finish(self.preview_panel.get_finish())],
                # opened from AMS2 and not re-glossed: plain paint keeps the livery's own mask
                "base_alpha": plan["kwargs"]["body_alpha"] if keeps_alpha else None}

    def _existing_livery_plan(self) -> Optional[dict]:
        """What an install would keep / rebuild for the livery opened from AMS2 (None if nothing was opened)."""
        loaded = self._loaded_livery
        texture = self.preview_panel.get_generated_image()
        if loaded is None or texture is None or not self.preview_panel.revisions:
            return None
        car = self.deployment_panel.get_car_folder()
        livery_id = self.deployment_panel.get_livery_id()
        folder = None
        if loaded.is_same_slot(car, livery_id):
            try:
                folder = LiveryInstaller.reusable_folder(car, livery_id, loaded.paths.get("BODY", ""))
            except Exception:
                folder = None
        return loaded.plan(
            car=car,
            livery_id=livery_id,
            body=texture,
            body_root=self.preview_panel.current_revision().root,
            preview=self.preview_panel.get_custom_preview_image(),
            wheels=self.wheels_panel.get_extra_textures(),
            gloss_changed=self._gloss_changed_since_load,
            reusable_folder=folder,
            current_stamp=lambda rel: LiveryInstaller.file_stamp(car, rel),
        )

    # ==========================================================================
    # Paint Editor
    # ==========================================================================

    def _open_paint_editor(self):
        """The Paint Editor lives in its own tab now. Asked for by name, the current version also replaces an opened
        project or canvas (just switching to the tab leaves those alone)."""
        self._opening_project = True
        try:
            self.tabs.setCurrentWidget(self.paint_editor)
        finally:
            self._opening_project = False
        self._sync_editor(force=True)

    def _open_wheel_editor(self, slot: str):
        img = self.wheels_panel.get_slot_image(slot)
        if img is None:
            QMessageBox.information(
                self, "Wheels",
                "Load the rim texture from your car's template pack first (📂 Load texture…).",
            )
            return
        guide = self.wheels_panel.get_slot_template(slot)
        editor = LiveryPaintEditor(
            base_image=img,
            guide_image=guide,
            title=f"Wheel Paint Editor — {TEXTURE_SPECS[slot]['label']}",
            parent=self,
        )
        editor.doc.guide_opacity = 0.0 if guide is None else 0.25
        editor.sl_guide.setValue(int(editor.doc.guide_opacity * 100))
        editor.showMaximized()
        if editor.exec() == QDialog.DialogCode.Accepted and editor.result_image() is not None:
            self.wheels_panel.set_slot_result(slot, editor.result_image())
            self.status_bar.show_info(f"{TEXTURE_SPECS[slot]['label']} updated from the Paint Editor.")

    # ==========================================================================
    # Helmet & Suit (driver gear)
    # ==========================================================================

    def _update_gear_target(self) -> None:
        dp = self.deployment_panel
        self.gear_panel.set_target(dp.get_car_folder(), dp.get_livery_id())

    def _show_gear_help(self):
        from src.ui.driver_gear_panel import HOW_IT_WORKS

        self.tabs.setCurrentWidget(self._gear_tab)
        QMessageBox.information(self, "Helmets & suits in AMS2", HOW_IT_WORKS)

    def _open_gear_editor(self, key: str):
        from src.core.driver_gear import GEAR_BY_KEY

        img = self.gear_panel.get_slot_image(key)
        if img is None:
            return
        guide = self.gear_panel.get_slot_original(key)
        editor = LiveryPaintEditor(
            base_image=img,
            guide_image=guide,
            title=f"Helmet & Suit Paint Editor — {GEAR_BY_KEY[key].label}",
            parent=self,
        )
        editor.doc.guide_opacity = 0.0 if guide is None else 0.25
        editor.sl_guide.setValue(int(editor.doc.guide_opacity * 100))
        editor.showMaximized()
        if editor.exec() == QDialog.DialogCode.Accepted and editor.result_image() is not None:
            self.gear_panel.set_slot_image(key, editor.result_image())
            self.status_bar.show_info(f"{GEAR_BY_KEY[key].label} updated from the Paint Editor.")

    @staticmethod
    def _gear_report_text(report: dict) -> str:
        from src.core.driver_gear import GEAR_BY_KEY

        parts = []
        if report.get("built"):
            parts.append("Helmet / suit installed: " + ", ".join(GEAR_BY_KEY[k].label for k in report["built"]))
        if report.get("removed"):
            parts.append("Back to the default: " + ", ".join(GEAR_BY_KEY[k].label for k in report["removed"]))
        return "\n".join(parts)

    def _after_gear_install(self, report: dict) -> None:
        from src.core.driver_gear import GEAR_BY_KEY

        folder = report.get("folder", "")
        rel = {k: f"{folder}\\{GEAR_BY_KEY[k].file}.dds" for k in report.get("built", [])}
        dp = self.deployment_panel
        self.gear_panel.mark_installed(dp.get_car_folder(), dp.get_livery_id(), rel)

    def _on_install_gear(self):
        dp = self.deployment_panel
        car, livery_id = dp.get_car_folder(), dp.get_livery_id()
        if not car:
            QMessageBox.warning(self, "Helmet & Suit", "Pick the car first (top right, or the Install & Export tab).")
            return
        images, remove = self.gear_panel.gear_to_install(car, livery_id)
        if not images and not remove:
            QMessageBox.information(self, "Helmet & Suit", "Nothing to install - load or edit a texture first.")
            return
        xml_path = LiveryInstaller.get_car_xml_path(car)
        entry = XMLManager.check_collision(xml_path, livery_id)
        if entry is None:
            res = QMessageBox.question(
                self, "Helmet & Suit",
                f"There is no custom livery in slot #{livery_id} of {car} yet.\n\n"
                "AMS2 shows custom helmets and suits with a custom livery in the same slot. Install them anyway? "
                "(Installing your livery into this slot later keeps them.)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if res != QMessageBox.StandardButton.Yes:
                return
        name = (entry or {}).get("name") or dp.get_team_name()
        self._set_busy(True, f"Installing helmet / suit into {car} #{livery_id}...")
        self._gear_install_worker = GearInstallWorker(
            car, livery_id, images, remove, slugify(f"{dp.get_team_name()}_{dp.get_driver()}_{livery_id}"))
        self._gear_install_worker.success.connect(lambda rep, n=name: self._on_gear_install_success(rep, n))
        self._gear_install_worker.error.connect(self._on_install_error)
        self._gear_install_worker.start()

    def _on_gear_install_success(self, report: dict, name: str):
        self._set_busy(False)
        self._after_gear_install(report)
        dp = self.deployment_panel
        msg = (f"{self._gear_report_text(report)}\n\nSlot #{dp.get_livery_id()} ({name}) of {dp.get_car_folder()}, "
               f"folder {report.get('folder')}.\n")
        if report.get("backup"):
            msg += f"Backup created: {report['backup'].name}\n"
        msg += "\nIf AMS2 is running, restart it - it keeps the old textures until then."
        self.status_bar.show_info("Helmet / suit installed.")
        QMessageBox.information(self, "Helmet & Suit installed", msg)

    # ==========================================================================
    # Installation Workflow
    # ==========================================================================

    def _on_install_livery(self):
        if not self._confirm_editor_applied():
            return
        texture = self.preview_panel.get_generated_image()
        if texture is None:
            QMessageBox.warning(
                self, "No Livery Available", "Please generate or load a livery first before installing."
            )
            return

        car_folder = self.deployment_panel.get_car_folder()
        livery_id = self.deployment_panel.get_livery_id()
        team_name = self.deployment_panel.get_team_name()
        driver = self.deployment_panel.get_driver()
        finish = self.preview_panel.get_finish()
        custom_preview = self.preview_panel.get_custom_preview_image()

        if not car_folder:
            QMessageBox.warning(self, "Invalid Car Folder",
                                "Pick the car at the top right of the window (or Car Folder on the Install & Export tab).")
            self.tabs.setCurrentWidget(self._install_tab)
            return
        if not self._confirm_slot_overwrite(car_folder, livery_id):
            return
        wf = self.wireframe_panel.get_wireframe()
        if wf is not None:   # the template you work with on this car decides how its liveries open again
            from src.core.template_fit import sheet_size

            self._remember_sheet_shape(car_folder, sheet_size(wf.size))

        wheels = self.wheels_panel.get_extra_textures()
        wheel_txt = " + custom rims" if wheels else ""
        gear = self.gear_panel.gear_to_install(car_folder, livery_id)
        if gear[0]:
            wheel_txt += " + helmet / suit"
        plan = self._existing_livery_plan()
        install_kwargs = dict(plan["kwargs"]) if plan else {}
        finish_job = self._finish_job(plan)
        if finish_job is False:
            return
        if plan is None:
            # fresh install over a slot: drop chrome maps left by whatever livery used the slot before
            install_kwargs["remove_textures"] = sorted(set(install_kwargs.get("remove_textures") or ()) |
                                                       {"SPEC", "FRESNEL"})
        if finish_job is not None and install_kwargs.get("keep_existing"):
            # the body alpha (and maybe the chrome maps) change with the layer finishes - rebuild them
            install_kwargs["keep_existing"] = {k: v for k, v in install_kwargs["keep_existing"].items()
                                               if k.upper() not in ("BODY", "SPEC", "FRESNEL")}
        if plan and plan["in_place"] and not plan["rebuilt"] and not plan["removed"]:
            busy_msg = f"Updating '{team_name}' #{livery_id} in AMS2 (no texture changes)..."
        elif plan:
            busy_msg = f"{plan['summary']}..."
        else:
            busy_msg = f"Installing '{team_name}' #{livery_id}{wheel_txt} to AMS2 ({finish} finish)..."
        self._set_busy(True, busy_msg)

        self._install_worker = InstallWorker(
            car_folder=car_folder,
            livery_id=livery_id,
            team_name=team_name,
            driver=driver,
            texture_image=texture,
            finish_type=finish,
            custom_preview_image=custom_preview,
            base_livery=self.deployment_panel.get_base_livery(),
            extra_textures=wheels,
            install_kwargs=install_kwargs,
            edge_template=self.wireframe_panel.get_wireframe(),
            finish_job=finish_job,
            gear=gear,
        )
        self._install_worker.success.connect(self._on_install_success)
        self._install_worker.error.connect(self._on_install_error)
        self._install_worker.start()

    def _on_install_success(self, target_dir: Path, backup_path: Optional[Path]):
        self._set_busy(False)
        self.deployment_panel.check_id_collision()
        msg = f"Livery successfully installed to:\n{target_dir}\n\n"
        report = getattr(self.sender(), "report", None) or {}
        names = {"BODY": "body", "PREVIEW": "preview", "WHEELDIFF": "rim", "WHEELBLURDIFF": "blur rim",
                 "TIREDIFF": "tyre", "SPEC": "spec map", "FRESNEL": "chrome map"}
        if report.get("kept"):
            msg += "Rewritten: " + (", ".join(names.get(n, n) for n in report.get("built", [])) or "nothing") + "\n"
            msg += "Kept as-is: " + ", ".join(names.get(n, n) for n in report["kept"]) + "\n"
            if report.get("removed"):
                msg += "Removed (back to base livery): " + ", ".join(names.get(n, n) for n in report["removed"]) + "\n"
            msg += "\n"
        elif any(target_dir.glob("wheel_*.dds")) or (target_dir / "tire_diff.dds").exists():
            msg += "Custom wheels / tyres installed too.\n\n"
        if "FRESNEL" in report.get("built", []):
            msg += "Chrome maps written (body_spec.dds + body_fresnel.dds).\n\n"
        gear_report = getattr(self.sender(), "gear_report", None) or {}
        if gear_report:
            msg += self._gear_report_text(gear_report) + "\n\n"
            self._after_gear_install(gear_report)
        if backup_path:
            msg += f"Backup created:\n{backup_path.name}"
        else:
            msg += "Created new car XML configuration."
        msg += "\n\nIf AMS2 is running, restart it - it keeps the old textures until then."

        self.status_bar.show_info(f"Livery installed to AMS2 successfully ({target_dir.name})")
        QMessageBox.information(self, "Installation Complete", msg)

    def _on_install_error(self, err: str):
        self._set_busy(False)
        self.status_bar.show_error(err)
        QMessageBox.critical(self, "Installation Error", f"Failed to install livery:\n{err}")

    # ==========================================================================
    # Quick Livery File Installation Workflow (Direct File Install, No AI)
    # ==========================================================================

    def _on_quick_install(self):
        car_folder = self.deployment_panel.get_car_folder()
        if not car_folder:
            QMessageBox.warning(self, "Invalid Car Folder", "Please select or enter a target car folder.")
            return

        livery_id = self.deployment_panel.get_livery_id()
        team_name = self.deployment_panel.get_team_name()
        driver = self.deployment_panel.get_driver()
        finish = self.preview_panel.get_finish()
        if not self._confirm_slot_overwrite(car_folder, livery_id, allow_same_loaded=False):
            return

        # 1. File picker for livery texture file
        file_filter = "Livery Images (*.dds *.png *.jpg *.jpeg *.bmp *.tga *.webp);;DDS Textures (*.dds);;All Files (*.*)"
        chosen_file, _ = QFileDialog.getOpenFileName(
            self,
            "Select Livery Texture File to Install",
            "",
            file_filter,
        )
        if not chosen_file:
            return

        texture_path = Path(chosen_file)
        if not texture_path.exists():
            QMessageBox.warning(self, "File Not Found", f"The selected file does not exist:\n{texture_path}")
            return

        # 2. Optional custom preview thumbnail
        custom_preview = None
        reply = QMessageBox.question(
            self,
            "Preview Thumbnail",
            "Would you like to select a custom in-game preview image (2048x768, e.g. a PNG made with\n"
            "'From Screenshot' in the preview box)?\n\n"
            "• Click 'Yes' to choose an image file\n"
            "• Click 'No' to auto-generate thumbnail from the livery texture",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Cancel:
            return
        elif reply == QMessageBox.StandardButton.Yes:
            prev_filter = "Image Files (*.png *.jpg *.jpeg *.bmp *.tga *.webp);;All Files (*.*)"
            prev_file, _ = QFileDialog.getOpenFileName(
                self,
                "Select Preview Image (2048x768)",
                "",
                prev_filter,
            )
            if prev_file:
                try:
                    with Image.open(prev_file) as pimg:
                        custom_preview = pimg.convert("RGBA").copy()
                except Exception as e:
                    QMessageBox.warning(
                        self,
                        "Preview Load Failed",
                        f"Could not load custom preview image ({e}). Auto-generating fallback thumbnail instead.",
                    )
                    custom_preview = None

        ext_label = texture_path.suffix.upper()
        finish_desc = "preserving original alpha" if texture_path.suffix.lower() == ".dds" else f"{finish} finish"
        self._set_busy(True, f"Quick-installing {ext_label} livery '{team_name}' #{livery_id} ({finish_desc})...")

        self._quick_install_worker = QuickInstallWorker(
            file_path=texture_path,
            car_folder=car_folder,
            livery_id=livery_id,
            team_name=team_name,
            driver=driver,
            finish_type=finish,
            custom_preview_image=custom_preview,
            base_livery=self.deployment_panel.get_base_livery(),
        )
        self._quick_install_worker.success.connect(self._on_install_success)
        self._quick_install_worker.error.connect(self._on_install_error)
        self._quick_install_worker.start()

    # ==========================================================================
    # ZIP Export Workflow
    # ==========================================================================


    def _on_export_zip(self):
        if not self._confirm_editor_applied():
            return
        texture = self.preview_panel.get_generated_image()
        if texture is None:
            QMessageBox.warning(
                self, "No Livery Available", "Please generate or load a livery first before exporting."
            )
            return

        car_folder = self.deployment_panel.get_car_folder()
        livery_id = self.deployment_panel.get_livery_id()
        team_name = self.deployment_panel.get_team_name()
        driver = self.deployment_panel.get_driver()
        finish = self.preview_panel.get_finish()
        custom_preview = self.preview_panel.get_custom_preview_image()

        plan = self._existing_livery_plan() if self._loaded_livery is not None and self._loaded_livery.stock else None
        export_kwargs = {k: v for k, v in (plan or {}).get("kwargs", {}).items() if k in ("raw_textures", "body_alpha")}
        finish_job = self._finish_job(plan)
        if finish_job is False:
            return
        default_zip_name = f"{slugify(team_name)}_{car_folder}_{livery_id}_livery.zip"
        save_path, _ = QFileDialog.getSaveFileName(
            self, "Export Shareable Livery ZIP", default_zip_name, "ZIP Archives (*.zip)"
        )
        if not save_path:
            return

        self._set_busy(True, "Packaging 4K DDS, preview thumbnail, and XML into ZIP...")

        self._export_worker = ExportWorker(
            car_folder=car_folder,
            livery_id=livery_id,
            team_name=team_name,
            driver=driver,
            texture_image=texture,
            output_zip_path=Path(save_path),
            finish_type=finish,
            custom_preview_image=custom_preview,
            base_livery=self.deployment_panel.get_base_livery(),
            extra_textures=self.wheels_panel.get_extra_textures(),
            edge_template=self.wireframe_panel.get_wireframe(),
            finish_job=finish_job,
            gear_textures=self.gear_panel.gear_to_install("", 0)[0],
            export_kwargs=export_kwargs,
        )
        self._export_worker.success.connect(self._on_export_success)
        self._export_worker.error.connect(self._on_export_error)
        self._export_worker.start()

    def _on_export_success(self, zip_path: Path):
        self._set_busy(False)
        self.status_bar.show_info(f"Exported shareable ZIP: {zip_path.name}")
        QMessageBox.information(
            self,
            "Export Complete",
            f"Shareable ZIP package successfully created at:\n{zip_path}\n\n"
            "Ready to upload to Overtake.gg or share with friends!",
        )

    def _on_export_error(self, err: str):
        self._set_busy(False)
        self.status_bar.show_error(err)
        QMessageBox.critical(self, "Export Error", f"Failed to export ZIP:\n{err}")

    # ==========================================================================
    # Rollback / Restore Backup Workflow
    # ==========================================================================

    def _on_restore_backup(self):
        car_folder = self.deployment_panel.get_car_folder()
        if not car_folder:
            QMessageBox.warning(self, "Select Car", "Please select a car folder to restore backups.")
            return

        dialog = BackupRestoreDialog(car_folder, self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.selected_backup:
            try:
                restored = LiveryInstaller.restore_backup(dialog.selected_backup, car_folder)
                self.deployment_panel.check_id_collision()
                self.status_bar.show_info(f"Restored backup: {dialog.selected_backup.name}")
                QMessageBox.information(
                    self,
                    "Restore Successful",
                    f"Successfully restored XML configuration from:\n{dialog.selected_backup.name}",
                )
            except Exception as e:
                self.status_bar.show_error(str(e))
                QMessageBox.critical(self, "Restore Failed", f"Failed to restore backup:\n{e}")

    def closeEvent(self, event):
        if self.paint_editor.has_unsaved_changes():
            res = QMessageBox.question(
                self, "Unsaved paint edits",
                "The Paint Editor has edits that haven't been saved. Quit and discard them?\n\n"
                "To keep them, cancel and use File > Save Project (Ctrl+S).",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if res != QMessageBox.StandardButton.Discard:
                event.ignore()
                return
        self.paint_editor.save_workspace()
        workers = [self._gen_worker, self._refine_worker, self._install_worker,
                   self._quick_install_worker, self._export_worker, getattr(self.wheels_panel, "_worker", None),
                   getattr(self.gear_panel, "_worker", None), getattr(self, "_gear_install_worker", None)]
        running = [w for w in workers if w is not None and w.isRunning()]
        if running:
            res = QMessageBox.question(
                self, "Work in progress",
                "A generation / install is still running. Quit anyway?\n"
                "(An install interrupted half-way can leave files incomplete.)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if res != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            for w in running:
                w.wait(3000)
        super().closeEvent(event)

    def _on_editor_ai_edit(self, base: Image.Image, mask, notes: str, references=None) -> None:
        """Paint Editor AI Edit: a Nano Banana 3 mask edit of the selected areas; the editor adds it as a layer.
        references: (image, label) pairs attached in the AI Edit panel."""
        from src.core.ai_engine import AIEngine as _Engine

        if not self.ai_engine.is_configured():
            self.paint_editor.ai_edit_failed("no Gemini API key - add it in Settings.")
            return
        guide, n = _Engine.mask_area_guide(base, mask)
        mask_img = Image.fromarray(np.where(np.asarray(mask) > 0, 255, 0).astype(np.uint8), "L")
        active_model = config.get("ai_model", DEFAULT_AI_MODEL)
        self.status_bar.show_busy(f"Paint Editor: AI editing {n} area{'s' if n != 1 else ''} with {active_model}...")
        self._editor_ai_worker = AreaEditWorker(self.ai_engine, base, mask_img, guide, max(1, n), notes,
                                                references=references)
        self._editor_ai_worker.finished.connect(self._on_editor_ai_done)
        self._editor_ai_worker.error.connect(self._on_editor_ai_error)
        self._editor_ai_worker.start()

    def _on_editor_ai_stickers(self, base: Image.Image, mask, notes: str, references=None) -> None:
        """Paint Editor AI Edit > Stickers: transparent stickers for the selected areas, each added as its own layer."""
        if not self.ai_engine.is_configured():
            self.paint_editor.ai_edit_failed("no Gemini API key - add it in Settings.")
            return
        mask_img = Image.fromarray(np.where(np.asarray(mask) > 0, 255, 0).astype(np.uint8), "L")
        self.status_bar.show_busy("Paint Editor: making transparent stickers for the selection...")
        self._editor_ai_worker = StickerWorker(self.ai_engine, base, mask_img, notes, references=references,
                                               template=self.wireframe_panel.get_wireframe())
        self._editor_ai_worker.finished.connect(self._on_editor_stickers_done)
        self._editor_ai_worker.error.connect(self._on_editor_ai_error)
        self._editor_ai_worker.start()

    def _on_editor_stickers_done(self, stickers: list, note: str) -> None:
        n = len(stickers)
        self.status_bar.show_info(f"Paint Editor: {n} sticker{'s' if n != 1 else ''} added" if n else
                                  "Paint Editor: the AI made no stickers")
        self.paint_editor.ai_stickers_finished(stickers, note)

    def _on_editor_ai_done(self, img: Image.Image, note: str) -> None:
        self.status_bar.show_info("Paint Editor: AI edit added as a new layer")
        self.paint_editor.ai_edit_finished(img, note)

    def _on_editor_ai_error(self, message: str) -> None:
        self.status_bar.show_error(f"Paint Editor AI failed: {message}")
        self.paint_editor.ai_edit_failed(message)

    def _set_busy(self, is_busy: bool, message: str = ""):
        self.preview_panel.set_busy(is_busy, message)
        self.actions_panel.set_busy(is_busy)
        if is_busy:
            self.status_bar.show_busy(message)
        else:
            self.status_bar.show_info("Ready")
