"""
In-Game UI Menu Preview Widget (AMS2 PREVIEWIMAGE, 2048x768 px, transparent background allowed).
Displays either auto-generated flatpack thumbnail or user-uploaded custom preview image.
"""

from pathlib import Path
from typing import Optional
from PIL import Image

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QImage, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.core.dds_converter import DDSConverter
from src.core.image_processor import ImageProcessor
from src.utils.constants import PREVIEW_HEIGHT, PREVIEW_WIDTH, SUPPORTED_IMAGE_EXTS


class PreviewThumbnailBox(QFrame):
    """
    Widget allowing user to preview and upload a custom 2048x768 UI menu preview image
    (or build one from an in-game screenshot),
    or default to auto-generating it from the livery texture.
    """

    customPreviewChanged = Signal(object)  # Optional[Image.Image]

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setStyleSheet(
            """
            PreviewThumbnailBox {
                background-color: #1a1c22;
                border: 1px solid #2e323b;
                border-radius: 6px;
                padding: 4px;
            }
            """
        )

        self._current_texture: Optional[Image.Image] = None
        self._custom_preview: Optional[Image.Image] = None
        self._thumb_cache: Optional[Image.Image] = None

        self._build_ui()
        self._update_display()

    def _build_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(10)

        # 1. Preview display label (scaled-down preview, same 8:3 aspect as in game)
        self.thumb_label = QLabel()
        self.thumb_label.setFixedSize(168, round(168 * PREVIEW_HEIGHT / PREVIEW_WIDTH))
        self.thumb_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb_label.setStyleSheet(
            """
            QLabel {
                background-color: #121418;
                border: 1px solid #3c404b;
                border-radius: 4px;
            }
            """
        )
        layout.addWidget(self.thumb_label)

        # 2. Status Badge & Description
        info_col = QVBoxLayout()
        info_col.setSpacing(2)
        info_col.setContentsMargins(0, 0, 0, 0)

        self.title_label = QLabel(f"In-Game Menu Preview ({PREVIEW_WIDTH}×{PREVIEW_HEIGHT}):")
        self.title_label.setStyleSheet("color: #b0b0b0; font-size: 11px; font-weight: bold;")
        info_col.addWidget(self.title_label)

        self.badge_label = QLabel("Auto (Flatpack)")
        self.badge_label.setStyleSheet(
            """
            QLabel {
                color: #8c96a5;
                font-size: 10px;
                font-weight: 500;
            }
            """
        )
        info_col.addWidget(self.badge_label)
        layout.addLayout(info_col, 1)

        # 3. Action Buttons
        btn_col = QHBoxLayout()
        btn_col.setSpacing(6)

        self.btn_from_shot = QPushButton("✨ From Screenshot...")
        self.btn_from_shot.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_from_shot.setToolTip(
            "Build the preview from an AMS2 screenshot of this livery: the car is found, cut out,\n"
            f"levelled and placed on a transparent {PREVIEW_WIDTH}x{PREVIEW_HEIGHT} canvas (AI-assisted)."
        )
        self.btn_from_shot.setStyleSheet(
            """
            QPushButton {
                background-color: #2f3b2c;
                border: 1px solid #4b6b3f;
                border-radius: 4px;
                color: #a5d6a7;
                padding: 4px 8px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #3d5236;
                color: #ffffff;
            }
            """
        )
        self.btn_from_shot.clicked.connect(lambda: self.open_screenshot_dialog())
        btn_col.addWidget(self.btn_from_shot)

        self.btn_upload = QPushButton("📁 Upload...")
        self.btn_upload.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_upload.setToolTip(
            f"Use an image as-is for the in-game menu (centre-cropped to {PREVIEW_WIDTH}x{PREVIEW_HEIGHT}, never stretched).\n"
            "Use 'From Screenshot' to cut the car out of a game screenshot instead."
        )
        self.btn_upload.setStyleSheet(
            """
            QPushButton {
                background-color: #2b3547;
                border: 1px solid #3d5070;
                border-radius: 4px;
                color: #82b1ff;
                padding: 4px 8px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #374763;
                color: #ffffff;
            }
            """
        )
        self.btn_upload.clicked.connect(self._choose_custom_file)
        btn_col.addWidget(self.btn_upload)

        self.btn_reset = QPushButton("✕ Reset")
        self.btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset.setToolTip("Revert back to auto-generated flatpack thumbnail")
        self.btn_reset.setStyleSheet(
            """
            QPushButton {
                background-color: #2e2626;
                border: 1px solid #5a3535;
                border-radius: 4px;
                color: #ff8a80;
                padding: 4px 8px;
                font-size: 11px;
            }
            QPushButton:hover {
                background-color: #3d2b2b;
                color: #ffffff;
            }
            """
        )
        self.btn_reset.clicked.connect(self.clear_custom_preview)
        self.btn_reset.hide()
        btn_col.addWidget(self.btn_reset)

        layout.addLayout(btn_col)

    def set_auto_texture(self, texture_img: Optional[Image.Image]) -> None:
        """Called when a new livery texture is generated or loaded."""
        self._current_texture = texture_img
        self._update_display()

    def set_custom_preview(self, preview_img: Optional[Image.Image]) -> None:
        """Sets a user-provided custom preview image."""
        self._custom_preview = preview_img
        self._update_display()
        self.customPreviewChanged.emit(self._custom_preview)

    def clear_custom_preview(self) -> None:
        """Resets to auto flatpack mode."""
        self._custom_preview = None
        self._update_display()
        self.customPreviewChanged.emit(None)

    def get_custom_preview(self) -> Optional[Image.Image]:
        return self._custom_preview

    def get_effective_preview_thumbnail(self) -> Optional[Image.Image]:
        """Returns the full-size (PREVIEW_WIDTH x PREVIEW_HEIGHT) preview image ready for DDS compression."""
        if self._custom_preview is not None:
            return ImageProcessor.generate_preview_thumbnail(self._custom_preview)
        elif self._current_texture is not None:
            # body alpha = gloss mask, not transparency
            return ImageProcessor.generate_preview_thumbnail(self._current_texture.convert("RGB"))
        return None

    def open_screenshot_dialog(self, screenshot_path: Optional[Path] = None) -> None:
        """Opens the 'Preview from Screenshot' tool; its result becomes the custom preview."""
        from src.ui.preview_screenshot_dialog import PreviewFromScreenshotDialog

        # the car (its reference preview is remembered per car) and the livery sheet (shows the AI redraw the
        # paint on sides the screenshot doesn't)
        car = ""
        panel = getattr(self.window(), "deployment_panel", None)
        if panel is not None and hasattr(panel, "get_car_folder"):
            try:
                car = panel.get_car_folder() or ""
            except Exception:
                car = ""
        dlg = PreviewFromScreenshotDialog(self.window(), screenshot_path=screenshot_path,
                                          car_folder=car, livery_sheet=self._current_texture)
        if dlg.exec() and dlg.result_image is not None:
            self.set_custom_preview(dlg.result_image)

    def _choose_custom_file(self) -> None:
        filter_str = "Image Files (*.png *.jpg *.jpeg *.bmp *.dds *.webp);;All Files (*.*)"
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Custom Livery Preview Image", "", filter_str
        )
        if file_path:
            self.load_custom_file(Path(file_path))

    def load_custom_file(self, path: Path) -> None:
        try:
            if path.suffix.lower() == ".dds":
                img = DDSConverter.load_dds_image(path)
            else:
                img = Image.open(path).copy()

            self.set_custom_preview(img)
        except Exception as e:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Load Error", f"Failed to load preview image:\n{e}")

    def _update_display(self) -> None:
        src = self._custom_preview if self._custom_preview is not None else self._current_texture
        if src is not None and src is self._current_texture:
            src = src.convert("RGB")  # body alpha is the gloss mask, not transparency
        thumb = (
            ImageProcessor.generate_preview_thumbnail(src, 336, round(336 * PREVIEW_HEIGHT / PREVIEW_WIDTH))
            if src is not None else None
        )
        if thumb is not None:
            self.thumb_label.setStyleSheet(
                "QLabel { background-color: #121418; border: 1px solid #3c404b; border-radius: 4px; }"
            )
            rgb = ImageProcessor.flatten_on(thumb, (18, 20, 24)).convert("RGB")
            data = rgb.tobytes("raw", "RGB")
            qimg = QImage(data, rgb.width, rgb.height, QImage.Format.Format_RGB888)
            pix = QPixmap.fromImage(qimg).scaled(
                self.thumb_label.width(),
                self.thumb_label.height(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.thumb_label.setPixmap(pix)
        else:
            self.thumb_label.clear()
            self.thumb_label.setText("No Preview")
            self.thumb_label.setStyleSheet(
                "background-color: #121418; color: #555c68; font-size: 10px; border: 1px dashed #2d313b;"
            )

        if self._custom_preview is not None:
            self.badge_label.setText("🌟 Custom Preview Active")
            self.badge_label.setStyleSheet("color: #81c784; font-size: 10px; font-weight: bold;")
            self.btn_reset.show()
        else:
            self.badge_label.setText("Auto (Flatpack Crop)")
            self.badge_label.setStyleSheet("color: #8c96a5; font-size: 10px; font-style: italic;")
            self.btn_reset.hide()

    # ==========================================================================
    # Drag & Drop Support
    # ==========================================================================

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                ext = Path(url.toLocalFile()).suffix.lower()
                if ext in SUPPORTED_IMAGE_EXTS or ext == ".dds":
                    event.acceptProposedAction()
                    return
        super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            fpath = Path(url.toLocalFile())
            if fpath.is_file():
                self.load_custom_file(fpath)
                event.acceptProposedAction()
                return
