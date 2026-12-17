"""
Lossless copies of installed body textures.

The game's body.dds is BC3 / DXT5: every 4x4 pixel block keeps at most 4 colours. That is fine at the distance the
game shows it, but a livery opened again from the DDS showed the blocks as pixelation and every re-install compressed
the already-compressed picture once more. So each install also keeps the exact image that went into the DDS as a PNG
(by default in the app's settings folder, %APPDATA%\\AMS2 AI Livery Studio\\livery_masters; Settings can
point it elsewhere, but never inside the AMS2 install), and loading an installed livery uses it while the DDS is still
the file that install wrote (same size and modified time). If anything else replaced the DDS since, it is ignored.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image

from src.core.config import config


def default_masters_dir() -> Path:
    return Path(config.config_dir) / "livery_masters"


def game_root() -> Optional[Path]:
    """The AMS2 install folder (the one holding Vehicles\\), found from the Overrides path; else that path itself."""
    try:
        overrides = Path(config.ams2_overrides_path).resolve()
    except Exception:
        return None
    for p in [overrides, *overrides.parents]:
        if (p / "Vehicles").is_dir() or p.name.lower() == "automobilista 2":
            return p
    return overrides


def inside_game(folder) -> bool:
    """True when `folder` is in (or is) the AMS2 install folder - lossless copies must never go there."""
    root = game_root()
    if root is None or not str(folder or "").strip():
        return False
    try:
        f = Path(folder).resolve()
    except Exception:
        return False
    return f == root or root in f.parents


def masters_dir() -> Path:
    """Settings > "Lossless copies folder" (config livery_masters_dir), else default_masters_dir().
    A folder inside the AMS2 install is never used."""
    chosen = str(config.get("livery_masters_dir", "") or "").strip()
    d = Path(chosen) if chosen and not inside_game(chosen) else default_masters_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d


def move_masters(old: Path, new: Path) -> int:
    """Moves every lossless copy from `old` to `new` (the folder setting changed). Returns how many moved."""
    import shutil

    old, new = Path(old), Path(new)
    if not old.is_dir() or old.resolve() == new.resolve():
        return 0
    new.mkdir(parents=True, exist_ok=True)
    moved = 0
    for meta_file in old.glob("*.json"):
        png = old / f"{meta_file.stem}.png"
        if not png.exists():
            continue
        shutil.move(str(png), str(new / png.name))
        shutil.move(str(meta_file), str(new / meta_file.name))
        moved += 1
    return moved


def _key(dds_path: Path) -> str:
    norm = os.path.normcase(os.path.abspath(str(dds_path)))
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:20]


def _stamp(path: Path) -> Optional[Tuple[int, int]]:
    try:
        st = Path(path).stat()
        return st.st_size, st.st_mtime_ns
    except OSError:
        return None


def save_master(dds_path: Path, image: Image.Image) -> Optional[Path]:
    """Keeps `image` (exactly what was compressed into `dds_path`, alpha included) as the DDS's lossless copy."""
    try:
        stamp = _stamp(dds_path)
        if stamp is None:
            return None
        d = masters_dir()
        key = _key(dds_path)
        png = d / f"{key}.png"
        tmp = d / f"{key}.tmp.png"
        img = image if image.mode in ("RGBA", "RGB") else image.convert("RGBA")
        img.save(tmp, "PNG", compress_level=3)
        os.replace(tmp, png)
        (d / f"{key}.json").write_text(json.dumps(
            {"dds": os.path.abspath(str(dds_path)), "stamp": list(stamp), "size": list(img.size)}), "utf-8")
        _prune(d)
        return png
    except Exception as e:  # never fail an install over the lossless copy
        print(f"[LiveryMasters] couldn't keep a lossless copy of {dds_path}: {e}")
        return None


def load_master(dds_path: Path) -> Optional[Image.Image]:
    """The lossless copy of `dds_path`, or None when there is none or the DDS has changed since it was made."""
    try:
        d = masters_dir()
        key = _key(dds_path)
        meta_file, png = d / f"{key}.json", d / f"{key}.png"
        if not (meta_file.exists() and png.exists()):
            return None
        meta = json.loads(meta_file.read_text("utf-8"))
        stamp = _stamp(dds_path)
        if stamp is None or list(stamp) != list(meta.get("stamp") or []):
            return None
        with Image.open(png) as im:
            return im.convert("RGBA").copy()
    except Exception as e:
        print(f"[LiveryMasters] lossless copy of {dds_path} unreadable ({e}) - using the DDS")
        return None


def _prune(d: Path) -> None:
    """Drops copies whose DDS was deleted or replaced since (they can never be used again)."""
    for meta_file in d.glob("*.json"):
        try:
            meta = json.loads(meta_file.read_text("utf-8"))
            stamp = _stamp(Path(meta.get("dds", "")))
            if stamp is None or list(stamp) != list(meta.get("stamp") or []):
                meta_file.unlink(missing_ok=True)
                (d / f"{meta_file.stem}.png").unlink(missing_ok=True)
        except Exception:
            continue
