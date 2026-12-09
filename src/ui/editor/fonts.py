"""
Installed-font helpers for the paint editor's Text tool.

Qt already lists the fonts installed for all users. Fonts installed "for me only" on Windows
(%LOCALAPPDATA%\\Microsoft\\Windows\\Fonts), fonts installed while the app is running and font files the user
points us at (a folder of downloaded fonts) are registered here with QFontDatabase.addApplicationFont, so every
font the user has shows up in the Font list.

Font *styles* (Light, Medium, Black, Condensed Bold, ...) are exposed separately: Qt groups e.g. "Montserrat
Black" under the family "Montserrat" with the style "Black", so without a Style picker those weights could
never be chosen.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Set

from PySide6.QtGui import QFont, QFontDatabase, QGuiApplication

FONT_EXTS = {".ttf", ".otf", ".ttc", ".otc"}
CONFIG_KEY_FOLDERS = "editor_font_folders"
CONFIG_KEY_DEFAULT = "editor_text_font"

_registered: Set[str] = set()     # normalised paths we've registered
_system_seen: Optional[Set[str]] = None  # system font files present when the app started (already in Qt's DB)
_loaded_once = False


def _norm(p) -> str:
    return os.path.normcase(os.path.abspath(str(p)))


def system_font_dirs() -> List[Path]:
    if sys.platform == "win32":
        return [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"]
    if sys.platform == "darwin":
        return [Path("/Library/Fonts"), Path("/System/Library/Fonts")]
    return [Path("/usr/share/fonts"), Path("/usr/local/share/fonts")]


def user_font_dirs() -> List[Path]:
    if sys.platform == "win32":
        la = os.environ.get("LOCALAPPDATA")
        return [Path(la) / "Microsoft" / "Windows" / "Fonts"] if la else []
    if sys.platform == "darwin":
        return [Path.home() / "Library" / "Fonts"]
    return [Path.home() / ".fonts", Path.home() / ".local" / "share" / "fonts"]


def _font_files(folder: Path, recursive: bool = True) -> List[Path]:
    """Font files in a folder (or [folder] if it is itself a font file)."""
    out: List[Path] = []
    if folder.suffix.lower() in FONT_EXTS:
        return [folder] if folder.is_file() else []
    try:
        it = folder.rglob("*") if recursive else folder.iterdir()
        for f in it:
            if f.suffix.lower() in FONT_EXTS and f.is_file():
                out.append(f)
    except OSError:
        pass
    return out


def _saved_folders() -> List[str]:
    try:
        from src.core.config import config

        v = config.get(CONFIG_KEY_FOLDERS, []) or []
        return [str(x) for x in v if x]
    except Exception:
        return []


def _save_folders(folders: List[str]) -> None:
    try:
        from src.core.config import config

        config.set(CONFIG_KEY_FOLDERS, folders)
    except Exception:
        pass


def register_files(paths: Iterable, quiet: bool = True) -> List[str]:
    """Registers font files with Qt. Returns the new family names. quiet=True batches the
    fontDatabaseChanged notifications into one (each one makes every QFontComboBox rebuild its list)."""
    app = QGuiApplication.instance()
    blocked = False
    if quiet and app is not None:
        blocked = app.blockSignals(True)
    families: List[str] = []
    try:
        for p in paths:
            key = _norm(p)
            if key in _registered:
                continue
            _registered.add(key)
            fid = QFontDatabase.addApplicationFont(str(p))
            if fid >= 0:
                families.extend(QFontDatabase.applicationFontFamilies(fid))
    finally:
        if quiet and app is not None:
            app.blockSignals(blocked)
    return sorted(set(families))


def ensure_loaded() -> None:
    """Called once when the editor is built: per-user fonts + folders the user added earlier."""
    global _loaded_once, _system_seen
    if _loaded_once:
        return
    _loaded_once = True
    _system_seen = {_norm(f) for d in system_font_dirs() for f in _font_files(d, recursive=False)}
    files: List[Path] = []
    for d in user_font_dirs():
        files += _font_files(d)
    for d in _saved_folders():
        files += _font_files(Path(d))
    register_files(files)


def refresh_installed() -> List[str]:
    """Picks up fonts installed since the app started. Returns the new family names."""
    if _system_seen is None:
        ensure_loaded()
    files: List[Path] = []
    for d in system_font_dirs():
        for f in _font_files(d, recursive=False):
            if _norm(f) not in (_system_seen or set()):
                files.append(f)
    for d in user_font_dirs():
        files += _font_files(d)
    for d in _saved_folders():
        files += _font_files(Path(d))
    return register_files(files)


def _remember(paths: List[str]) -> None:
    saved = _saved_folders()
    known = {_norm(s) for s in saved}
    new = [str(p) for p in paths if _norm(p) not in known]
    if new:
        _save_folders(saved + new)


def add_folder(folder: str, remember: bool = True) -> List[str]:
    """Registers every font file in a folder (sub-folders too); remembered for next time."""
    fams = register_files(_font_files(Path(folder)))
    if remember:
        _remember([folder])
    return fams


def add_files(paths: List[str], remember: bool = True) -> List[str]:
    fams = register_files([Path(p) for p in paths if Path(p).suffix.lower() in FONT_EXTS])
    if remember:
        _remember(paths)
    return fams


def remembered_folders() -> List[str]:
    return _saved_folders()


def forget_folders() -> None:
    _save_folders([])


# ------------------------------------------------------------------------------------------ styles
def styles(family: str) -> List[str]:
    return list(QFontDatabase.styles(family)) if family else []


def style_flags(family: str, style: str):
    """(bold, italic) for a family's style - kept on the layer so it still renders sensibly on a PC that
    doesn't have the font."""
    try:
        return QFontDatabase.weight(family, style) >= 600, QFontDatabase.italic(family, style)
    except Exception:
        s = style.lower()
        return ("bold" in s or "black" in s or "heavy" in s), ("italic" in s or "oblique" in s)


def best_style(family: str, bold: bool = False, italic: bool = False, prefer: str = "") -> str:
    """The family's style that best matches `prefer` (same name) or the bold / italic flags."""
    st = styles(family)
    if not st:
        return ""
    if prefer and prefer in st:
        return prefer
    want_w = 700 if bold else 400
    best, best_score = st[0], None
    for s in st:
        try:
            w = QFontDatabase.weight(family, s)
            it = QFontDatabase.italic(family, s)
        except Exception:
            w, it = 400, False
        score = abs(w - want_w) + (0 if it == italic else 1000)
        low = s.lower()
        if "condensed" in low or "narrow" in low or "expanded" in low or "wide" in low:
            score += 50  # prefer the normal width
        if best_score is None or score < best_score:
            best, best_score = s, score
    return best


def make_font(family: str, style: str, bold: bool, italic: bool, pixel_size: int) -> QFont:
    if style and style in styles(family):
        f = QFontDatabase.font(family, style, 12)
        f.setStyleName(style)
    else:
        f = QFont(family)
        f.setBold(bold)
        f.setItalic(italic)
    f.setPixelSize(max(4, int(pixel_size)))
    return f


# ------------------------------------------------------------------------------------------ defaults
def load_default() -> dict:
    try:
        from src.core.config import config

        d = config.get(CONFIG_KEY_DEFAULT, None)
        if isinstance(d, dict) and d.get("family"):
            return {"family": str(d["family"]), "style": str(d.get("style", ""))}
    except Exception:
        pass
    return {"family": "Arial", "style": "Bold"}


def save_default(family: str, style: str) -> None:
    try:
        from src.core.config import config

        config.set(CONFIG_KEY_DEFAULT, {"family": family, "style": style})
    except Exception:
        pass
