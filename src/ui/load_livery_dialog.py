"""
Dialog for loading existing liveries: installed in AMS2 Overrides, from a file, or the game's own (stock) liveries.
"""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from PIL import Image

from PySide6.QtCore import QSize, Qt, QThread, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.core.dds_converter import DDSConverter
from src.core.image_io import load_any_image
from src.core.installer import LiveryInstaller
from src.core.stock_liveries import StockLivery, stock_library, suggest_slot
from src.core.xml_manager import XMLManager
from src.ui.editor.layers import PROJECT_EXT
from src.ui.qt_image import pil_to_qimage
from src.utils.constants import SUPPORTED_IMAGE_EXTS


THUMB = QSize(240, 90)      # the game's menu pictures are 2048 x 768


class StockCarsWorker(QThread):
    """Finds which cars have stock liveries in the game files (about a second, the first time only)."""

    ready = Signal(object)      # [car folder, ...]
    error = Signal(str)

    def run(self):
        try:
            library = stock_library()
            cars = []
            for car in LiveryInstaller.list_car_folders():
                if self.isInterruptionRequested():
                    return
                if library.liveries(car):
                    cars.append(car)
            self.ready.emit(cars)
        except Exception as e:
            self.error.emit(str(e))


class StockPicturesWorker(QThread):
    """Reads one car's menu pictures, one at a time."""

    picture = Signal(str, int, object)      # car, livery ID, QImage

    def __init__(self, car: str, livery_ids: List[int]):
        super().__init__()
        self.car, self.livery_ids = car, livery_ids

    def run(self):
        for lid in self.livery_ids:
            if self.isInterruptionRequested():
                return
            try:
                img = stock_library().preview(self.car, lid)
                if img is not None:
                    img.thumbnail((THUMB.width(), THUMB.height()), Image.Resampling.LANCZOS)
                    self.picture.emit(self.car, lid, pil_to_qimage(img))
            except Exception as e:
                print(f"[LoadLiveryDialog] no picture for {self.car} #{lid}: {e}")


class LoadLiveryDialog(QDialog):
    """
    Modal dialog allowing users to browse and load an existing livery into the studio, from AMS2 Overrides car
    XMLs, from DDS/PNG/JPG files, or from the game's own stock liveries.
    """

    # (texture, preview, car, id, team_name, meta)
    # meta: {"base_livery": str, "extra_images": {NAME: Image}, "source": {car, livery_id, paths, stamps} or None}
    liverySelected = Signal(object, object, str, int, str, object)
    projectSelected = Signal(str)       # a saved Paint Editor project (.ams2paint) was picked instead of an image

    def __init__(self, initial_car: str = "", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Load Existing Livery to Edit")
        self.resize(840, 600)
        self.setStyleSheet("background-color: #1e2026; color: #ffffff;")

        self.initial_car = initial_car
        self.selected_texture: Optional[Image.Image] = None
        self.selected_preview: Optional[Image.Image] = None
        self.selected_car: str = initial_car
        self.selected_id: int = 51
        self.selected_team: str = "Loaded Livery"
        self._stock_workers: List[QThread] = []
        self._stock_started = False
        self._stock_pictures: Dict[Tuple[str, int], QIcon] = {}

        self._build_ui()
        self._populate_cars()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(
            """
            QTabWidget::pane {
                border: 1px solid #3c404b;
                border-radius: 6px;
                background-color: #14161a;
            }
            QTabBar::tab {
                background-color: #232730;
                color: #b0b8c6;
                padding: 6px 16px;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
            }
            QTabBar::tab:selected {
                background-color: #14161a;
                color: #ffffff;
                font-weight: bold;
            }
            """
        )

        # Tab 1: AMS2 Overrides
        tab_ams2 = QWidget()
        ams2_layout = QVBoxLayout(tab_ams2)
        ams2_layout.setContentsMargins(10, 10, 10, 10)
        ams2_layout.setSpacing(8)

        car_row = QHBoxLayout()
        car_row.addWidget(QLabel("Select Car Model:"))
        self.combo_cars = QComboBox()
        self.combo_cars.setStyleSheet(
            "background-color: #1e2026; border: 1px solid #3c404b; padding: 4px; border-radius: 4px; color: #fff;"
        )
        self.combo_cars.currentTextChanged.connect(self._on_car_selected)
        car_row.addWidget(self.combo_cars, 1)
        ams2_layout.addLayout(car_row)

        ams2_layout.addWidget(QLabel("Configured Liveries for this Vehicle:"))
        self.list_liveries = QListWidget()
        self.list_liveries.setStyleSheet(
            """
            QListWidget {
                background-color: #181a20;
                border: 1px solid #2e323b;
                border-radius: 6px;
                padding: 4px;
                color: #e0e0e0;
            }
            QListWidget::item {
                padding: 8px;
                border-bottom: 1px solid #232730;
            }
            QListWidget::item:selected {
                background-color: #0078d4;
                color: #ffffff;
                border-radius: 4px;
            }
            """
        )
        ams2_layout.addWidget(self.list_liveries)

        self.tabs.addTab(tab_ams2, "Installed in AMS2")

        # Tab 2: Open File
        tab_file = QWidget()
        file_layout = QVBoxLayout(tab_file)
        file_layout.setContentsMargins(10, 10, 10, 10)
        file_layout.setSpacing(10)

        file_prompt = QLabel("Load any raw 2D livery file (.dds, .png, .jpg, .tga) or a saved project (.ams2paint):")
        file_prompt.setStyleSheet("color: #b0b8c6; font-size: 11px;")
        file_layout.addWidget(file_prompt)

        pick_row = QHBoxLayout()
        self.edit_file_path = QLineEdit()
        self.edit_file_path.setPlaceholderText("Path to livery image or DDS file...")
        self.edit_file_path.setStyleSheet(
            "background-color: #181a20; border: 1px solid #3c404b; padding: 6px; border-radius: 4px;"
        )
        pick_row.addWidget(self.edit_file_path, 1)

        btn_browse = QPushButton("Browse...")
        btn_browse.setStyleSheet(
            "background-color: #2b303c; border: 1px solid #3c404b; padding: 6px 14px; border-radius: 4px;"
        )
        btn_browse.clicked.connect(self._browse_file)
        pick_row.addWidget(btn_browse)
        file_layout.addLayout(pick_row)

        # File preview label
        self.lbl_file_info = QLabel("No file selected")
        self.lbl_file_info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_file_info.setStyleSheet("color: #606674; font-style: italic; padding: 20px;")
        file_layout.addWidget(self.lbl_file_info, 1)

        self.tabs.addTab(tab_file, "From Image / DDS File")
        self.tab_stock = self._build_stock_tab()
        self.tabs.addTab(self.tab_stock, "Stock AMS2 livery")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        layout.addWidget(self.tabs, 1)

        # Dialog Buttons
        btn_box = QHBoxLayout()
        btn_box.addStretch()

        btn_cancel = QPushButton("Cancel")
        btn_cancel.setStyleSheet(
            "background-color: #2b303c; border: 1px solid #3c404b; padding: 6px 14px; border-radius: 4px;"
        )
        btn_cancel.clicked.connect(self.reject)
        btn_box.addWidget(btn_cancel)

        self.btn_load = QPushButton("📂 Load into Livery Studio")
        self.btn_load.setStyleSheet(
            """
            QPushButton {
                background-color: #0078d4;
                color: #ffffff;
                font-weight: bold;
                border: none;
                border-radius: 4px;
                padding: 6px 16px;
            }
            QPushButton:hover {
                background-color: #1084e0;
            }
            """
        )
        self.btn_load.clicked.connect(self._on_load_clicked)
        btn_box.addWidget(self.btn_load)

        layout.addLayout(btn_box)

    # ------------------------------------------------------------------ stock AMS2 liveries

    def _build_stock_tab(self) -> QWidget:
        tab = QWidget()
        col = QVBoxLayout(tab)
        col.setContentsMargins(10, 10, 10, 10)
        col.setSpacing(8)
        row = QHBoxLayout()
        row.addWidget(QLabel("Select Car Model:"))
        self.combo_stock_cars = QComboBox()
        self.combo_stock_cars.setStyleSheet(self.combo_cars.styleSheet())
        self.combo_stock_cars.currentTextChanged.connect(self._on_stock_car_selected)
        row.addWidget(self.combo_stock_cars, 1)
        col.addLayout(row)

        self.list_stock = QListWidget()
        self.list_stock.setViewMode(QListWidget.ViewMode.IconMode)
        self.list_stock.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.list_stock.setMovement(QListWidget.Movement.Static)
        self.list_stock.setIconSize(THUMB)
        self.list_stock.setGridSize(QSize(THUMB.width() + 14, THUMB.height() + 40))
        self.list_stock.setWordWrap(True)
        self.list_stock.setStyleSheet(
            """
            QListWidget { background-color: #181a20; border: 1px solid #2e323b; border-radius: 6px; color: #e0e0e0; }
            QListWidget::item { padding: 4px; border-radius: 4px; }
            QListWidget::item:selected { background-color: #0078d4; color: #ffffff; }
            """
        )
        self.list_stock.currentItemChanged.connect(lambda item, _old: self._show_stock_note(item))
        self.list_stock.itemDoubleClicked.connect(lambda _item: self._load_stock())
        col.addWidget(self.list_stock, 1)

        self.lbl_stock = QLabel("")
        self.lbl_stock.setWordWrap(True)
        self.lbl_stock.setStyleSheet("color: #b0b8c6; font-size: 11px;")
        col.addWidget(self.lbl_stock)
        return tab

    def _on_tab_changed(self, _index: int):
        if self.tabs.currentWidget() is not self.tab_stock or self._stock_started:
            return
        self._stock_started = True
        self.lbl_stock.setText("Reading the game's liveries...")
        worker = StockCarsWorker()
        worker.ready.connect(self._on_stock_cars)
        worker.error.connect(self._on_stock_error)
        self._run_stock_worker(worker)

    def _run_stock_worker(self, worker: QThread):
        for old in self._stock_workers:
            old.requestInterruption()
        self._stock_workers = [w for w in self._stock_workers if w.isRunning()] + [worker]
        worker.start()

    def _on_stock_error(self, message: str):
        self._stock_started = False         # try again next time the tab is opened (e.g. after fixing the path)
        self.lbl_stock.setText(f"❌ {message}")

    def _on_stock_cars(self, cars: List[str]):
        self.lbl_stock.setText("" if cars else "No stock liveries were found in the game files.")
        wanted = self.combo_cars.currentText()
        self.combo_stock_cars.blockSignals(True)
        self.combo_stock_cars.clear()
        self.combo_stock_cars.addItems(cars)
        if wanted in cars:
            self.combo_stock_cars.setCurrentText(wanted)
        self.combo_stock_cars.blockSignals(False)
        self._on_stock_car_selected(self.combo_stock_cars.currentText())
        if cars and wanted and wanted not in cars:
            self.lbl_stock.setText(f"'{wanted}' has no stock liveries in your game files. Showing "
                                   f"'{self.combo_stock_cars.currentText()}' instead.")

    def _on_stock_car_selected(self, car: str):
        self.list_stock.clear()
        self.lbl_stock.setText("")
        if not car:
            return
        try:
            liveries = stock_library().liveries(car)
        except Exception as e:
            self.lbl_stock.setText(f"❌ {e}")
            return
        blank = QPixmap(THUMB)
        blank.fill(Qt.GlobalColor.transparent)
        for s in liveries:
            item = QListWidgetItem(self._stock_pictures.get((car, s.livery_id)) or QIcon(blank),
                                   f"#{s.livery_id} — {s.name}")
            item.setData(Qt.ItemDataRole.UserRole, s)
            self.list_stock.addItem(item)
        todo = [s.livery_id for s in liveries if (car, s.livery_id) not in self._stock_pictures]
        if todo:
            worker = StockPicturesWorker(car, todo)
            worker.picture.connect(self._on_stock_picture)
            self._run_stock_worker(worker)

    def _on_stock_picture(self, car: str, livery_id: int, image: QImage):
        pixmap = QPixmap.fromImage(image)
        icon = QIcon(pixmap)
        icon.addPixmap(pixmap, QIcon.Mode.Selected)     # no blue tint over the picked car
        self._stock_pictures[(car, livery_id)] = icon
        if car != self.combo_stock_cars.currentText():
            return
        for i in range(self.list_stock.count()):
            item = self.list_stock.item(i)
            if item.data(Qt.ItemDataRole.UserRole).livery_id == livery_id:
                item.setIcon(icon)

    def _show_stock_note(self, item: Optional[QListWidgetItem]):
        """What will and won't come along for the picked livery."""
        if item is None:
            return
        s: StockLivery = item.data(Qt.ItemDataRole.UserRole)
        note = f"Base livery: {s.base_livery}."
        if not s.base_exact:
            note += " Its special paint isn't offered for custom liveries, so the finish will look a bit different."
        try:
            missing = stock_library().missing_parts(self.combo_stock_cars.currentText(), s)
        except Exception:
            missing = []
        if missing:
            note += f" Can't come along: {', '.join(missing)}."
        self.lbl_stock.setText(note)

    def _load_stock(self):
        item = self.list_stock.currentItem()
        if item is None:
            QMessageBox.warning(self, "Select Livery", "Please select a stock livery first.")
            return
        s: StockLivery = item.data(Qt.ItemDataRole.UserRole)
        car = self.combo_stock_cars.currentText()
        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                tex_img, prev_img, meta = stock_library().load(car, s)
                used = {int(e["livery_id"]) for e in LiveryInstaller.list_installed_liveries(car)
                        if str(e.get("livery_id", "")).isdigit()}
                slot = suggest_slot(s.livery_id, [x.livery_id for x in stock_library().liveries(car)], used)
            finally:
                QApplication.restoreOverrideCursor()
        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Failed to open the stock livery:\n{e}")
            return
        # the game's names end in the car number ("Ginetta G40 Cup #66"); Install adds the slot's own " #70"
        team = re.sub(r"\s*#\s*\d+\s*$", "", s.name) or s.name
        self.selected_texture, self.selected_preview = tex_img, prev_img
        self.selected_car, self.selected_id, self.selected_team = car, slot, team
        self.liverySelected.emit(tex_img, prev_img, car, slot, team, meta)
        self.accept()

    def done(self, result: int):
        for w in self._stock_workers:
            w.requestInterruption()
        for w in self._stock_workers:
            w.wait()
        super().done(result)

    def _populate_cars(self):
        cars = LiveryInstaller.list_car_folders()
        self.combo_cars.clear()
        for c in cars:
            self.combo_cars.addItem(c)

        if self.initial_car and self.initial_car in cars:
            self.combo_cars.setCurrentText(self.initial_car)
        elif cars:
            self.combo_cars.setCurrentIndex(0)

    def _on_car_selected(self, car_folder: str):
        self.list_liveries.clear()
        if not car_folder:
            return

        entries = LiveryInstaller.list_installed_liveries(car_folder)
        if not entries:
            item = QListWidgetItem("No custom liveries configured for this car yet.")
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.list_liveries.addItem(item)
            return

        car_dir = LiveryInstaller.get_overrides_path() / car_folder

        for entry in entries:
            lid = entry.get("livery_id", "?")
            name = entry.get("name", "Unnamed")
            tex_path = entry.get("texture_path", "")
            prev_path = entry.get("preview_path", "")

            label = f"#{lid} — {name} ({tex_path})"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, entry)

            # Try loading preview thumbnail for list icon
            if prev_path:
                full_prev = car_dir / prev_path.replace("/", "\\")
                if full_prev.exists():
                    try:
                        prev_img = DDSConverter.load_dds_image(full_prev)
                        rgb = prev_img.convert("RGB")
                        qimg = QImage(rgb.tobytes("raw", "RGB"), rgb.width, rgb.height, QImage.Format.Format_RGB888)
                        item.setIcon(QIcon(QPixmap.fromImage(qimg)))
                    except Exception:
                        pass

            self.list_liveries.addItem(item)

        if self.list_liveries.count() > 0:
            self.list_liveries.setCurrentRow(0)

    def _browse_file(self):
        filter_str = (f"Livery Files (*.dds *.png *.jpg *.jpeg *.tga *.bmp *.webp *.psd *{PROJECT_EXT});;"
                      "All Files (*.*)")
        fpath, _ = QFileDialog.getOpenFileName(self, "Open Existing Livery Texture", "", filter_str)
        if fpath:
            self.edit_file_path.setText(fpath)
            self.selected_texture = None
            if fpath.lower().endswith(PROJECT_EXT):
                self.lbl_file_info.setText(f"✅ {Path(fpath).name} - opens in the Paint Editor with all its layers")
                self.lbl_file_info.setStyleSheet("color: #81c784; font-weight: bold; padding: 20px;")
                return
            try:
                p = Path(fpath)
                img = load_any_image(p)
                self.selected_texture = img
                w, h = img.size
                self.lbl_file_info.setText(f"✅ Loaded {p.name} ({w} × {h} px)")
                self.lbl_file_info.setStyleSheet("color: #81c784; font-weight: bold; padding: 20px;")
            except Exception as e:
                self.lbl_file_info.setText(f"❌ Error loading file:\n{e}")
                self.lbl_file_info.setStyleSheet("color: #ff8a80; padding: 20px;")

    def _on_load_clicked(self):
        if self.tabs.currentWidget() is self.tab_stock:
            self._load_stock()
            return
        current_tab = self.tabs.currentIndex()

        if current_tab == 0:
            # Installed livery from AMS2
            item = self.list_liveries.currentItem()
            if not item:
                QMessageBox.warning(self, "Select Livery", "Please select a livery from the list.")
                return

            entry = item.data(Qt.ItemDataRole.UserRole)
            if not entry:
                return

            car = self.combo_cars.currentText()
            try:
                lid = int(entry.get("livery_id", 51))
            except ValueError:
                lid = 51
            team = entry.get("name", "Custom Team")

            try:
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                try:
                    tex_img, prev_img, meta = LiveryInstaller.load_installed_livery(car, lid)
                finally:
                    QApplication.restoreOverrideCursor()
                self.selected_texture = tex_img
                self.selected_preview = prev_img
                self.selected_car = car
                self.selected_id = lid
                self.selected_team = team
                extras = meta.get("extra_images") or {}
                self.liverySelected.emit(
                    tex_img, prev_img, car, lid, team,
                    # "source" = where each file lives, so Install can update this livery in place
                    {"base_livery": meta.get("base_livery", ""), "extra_images": extras,
                     "source": meta.get("source")},
                )
                self.accept()
            except Exception as e:
                QMessageBox.critical(self, "Load Error", f"Failed to load installed livery:\n{e}")
        else:
            # From file
            if self.edit_file_path.text().strip().lower().endswith(PROJECT_EXT):
                self.accept()
                self.projectSelected.emit(self.edit_file_path.text().strip())
                return
            if self.selected_texture is None:
                path_str = self.edit_file_path.text().strip()
                if not path_str:
                    QMessageBox.warning(self, "No File", "Please select an image or DDS file.")
                    return
                p = Path(path_str)
                try:
                    self.selected_texture = load_any_image(p)
                except Exception as e:
                    QMessageBox.critical(self, "Load Error", f"Could not open file:\n{e}")
                    return

            self.liverySelected.emit(
                self.selected_texture, None, "", 0, Path(self.edit_file_path.text()).stem, {}
            )
            self.accept()
