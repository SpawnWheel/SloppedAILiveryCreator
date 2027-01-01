"""
AMS2 Livery Installer with auto-discovery, timestamped backups, and one-click rollback.
"""

import datetime
import os
import re
import shutil
from pathlib import Path, PureWindowsPath
from typing import Dict, Iterable, List, Optional, Tuple
from PIL import Image

from src.core.config import config
from src.core.dds_converter import DDSConverter
from src.core.image_processor import ImageProcessor
from src.core.rims import has_holes
from src.core.xml_manager import XMLManager
from src.core.car_profile import CarProfile, load_car_profile
from src.utils.constants import (
    DEFAULT_BASE_LIVERY,
    FINISH_TEXTURE_SPECS,
    PREVIEW_DDS_FORMAT,
    TEXTURE_SPECS,
    get_default_ams2_path,
)
from src.utils.file_helpers import slugify

# Built-in car folder suggestions when Overrides folder is empty / not yet created
POPULAR_AMS2_CARS = [
    "bmw_m4_gt3",
    "porsche_992_gt3_r",
    "mercedes_amg_gt3_evo",
    "mclaren_720s_gt3_evo",
    "audi_r8_lms_gt3",
    "aston_martin_vantage_gt3",
    "corvette_c8r_gte",
    "formula_ultimate_gen2",
    "formula_v10_g1",
    "formula_v12",
    "stockcar_2024_corolla",
    "stockcar_2024_cruze",
    "porsche_gt3_cup",
    "kart_125cc",
]


class LiveryInstaller:
    """Handles discovery, backup, installation, and rollback of AMS2 liveries."""

    @staticmethod
    def get_overrides_path() -> Path:
        """Returns the active AMS2 Overrides path from config or default."""
        return config.ams2_overrides_path

    @staticmethod
    def is_ams2_installed() -> bool:
        """Checks if the AMS2 overrides folder exists."""
        return LiveryInstaller.get_overrides_path().exists()

    @staticmethod
    def list_car_folders() -> List[str]:
        """
        Discovers all available car model folders in the AMS2 Overrides directory.
        Falls back to a curated list if the directory is empty or not created yet.
        """
        overrides = LiveryInstaller.get_overrides_path()
        found_cars = set()

        if overrides.exists():
            for entry in overrides.iterdir():
                if entry.is_dir() and not entry.name.startswith("."):
                    found_cars.add(entry.name.lower())
                elif entry.is_file() and entry.suffix.lower() == ".xml":
                    stem = entry.stem.lower().replace("_dist", "")
                    if stem and stem != "customliveries":
                        found_cars.add(stem)

        # Merge with curated car list and sort
        all_cars = sorted(list(found_cars | set(POPULAR_AMS2_CARS)))
        return all_cars

    @staticmethod
    def get_car_xml_path(car_folder_name: str) -> Path:
        """
        Returns the primary XML path for a car model.
        In AMS2, it is located at: Overrides/[car_folder_name]/[car_folder_name].xml
        """
        car_dir = LiveryInstaller.get_overrides_path() / car_folder_name
        return car_dir / f"{car_folder_name}.xml"

    @staticmethod
    def get_car_profile(car_folder_name: str) -> CarProfile:
        """Reads the car's _dist.xml to learn its base liveries and overridable textures (e.g. wheels)."""
        return load_car_profile(LiveryInstaller.get_overrides_path(), car_folder_name)

    @staticmethod
    def build_livery_assets(
        skin_dir: Path,
        texture_image: Image.Image,
        finish_type: str = "Gloss",
        custom_preview_image: Optional[Image.Image] = None,
        extra_textures: Optional[Dict[str, Image.Image]] = None,
        skip: Iterable[str] = (),
        body_alpha: Optional[Image.Image] = None,
        finish_textures: Optional[Dict[str, Image.Image]] = None,
        raw_textures: Optional[Dict[str, bytes]] = None,
    ) -> Dict[str, Path]:
        """
        Builds every DDS for one livery into `skin_dir` and returns {TEXTURE_NAME or 'PREVIEW': path}.
          BODY          -> body.dds (4096, BC3/DXT5 + mips, alpha = finish / paint fx)
          PREVIEW       -> preview.dds (2048x768, BC3/DXT5 - transparent background kept)
          WHEELDIFF     -> wheel_diff.dds (1024, BC3/DXT5 + mips with see-through spoke holes, else BC1/DXT1)
          WHEELBLURDIFF -> wheel_blur_diff.dds (1024, BC3/DXT5 + mips)
        finish_type "__preserve__" keeps the incoming alpha channel untouched.
        body_alpha: take the BODY alpha (paint fx mask) from this image instead of the gloss level - used
            when editing an installed livery, so its original gloss / matte / chrome areas survive the edit.
        skip: asset names ('BODY', 'PREVIEW', 'WHEELDIFF', ...) not to build - their existing files are reused.
        finish_textures: {'SPEC': img, 'FRESNEL': img} chrome / sticker maps (src/core/finish_maps.py)
          SPEC          -> body_spec.dds (4096, BC3/DXT5 + mips)
          FRESNEL       -> body_fresnel.dds (4096, BC1/DXT1 + mips, black = chrome)
        raw_textures: {NAME: DDS bytes} written unchanged (extras of a stock livery) unless built above
        """
        skin_dir.mkdir(parents=True, exist_ok=True)
        out: Dict[str, Path] = {}
        skip = {n.upper() for n in skip}

        if "BODY" not in skip:
            if body_alpha is not None:
                processed = LiveryInstaller.merge_body_alpha(texture_image, body_alpha)
            elif finish_type == "__preserve__":
                processed = texture_image.convert("RGBA")
            else:
                processed = ImageProcessor.apply_finish(texture_image, finish_type)
            master = processed   # in the sheet's own shape (a 2:3 template stays 2:3), before squaring
            processed = ImageProcessor.resize_texture(processed, TEXTURE_SPECS["BODY"]["size"])
            out["BODY"] = DDSConverter.convert_image_to_dds(
                image=processed, output_dir=skin_dir, base_filename="body",
                format_type="BC3_UNORM", generate_mipmaps=True,
            )
            # DXT5 keeps 4 colours per 4x4 block: keep the exact picture so reopening it isn't blocky
            from src.core.livery_masters import save_master
            save_master(out["BODY"], master)

        if "PREVIEW" not in skip:
            # the body texture's alpha is the gloss mask, not transparency -> auto previews are opaque
            preview_src = custom_preview_image if custom_preview_image is not None else texture_image.convert("RGB")
            out["PREVIEW"] = DDSConverter.convert_image_to_dds(
                image=ImageProcessor.generate_preview_thumbnail(preview_src), output_dir=skin_dir,
                base_filename="preview", format_type=PREVIEW_DDS_FORMAT, generate_mipmaps=False,
            )

        for name, img in (extra_textures or {}).items():
            if img is None or name.upper() in skip:
                continue
            spec = TEXTURE_SPECS.get(name.upper())
            if spec is None:
                continue
            tex = ImageProcessor.resize_texture(img.convert("RGBA"), spec["size"])
            fmt = spec["format"]
            if fmt.startswith("BC1"):
                if has_holes(tex):
                    fmt = "BC3_UNORM"   # see-through spoke holes need real alpha, like Reiza's own rim textures
                else:
                    tex = ImageProcessor.flatten_on(tex)
            out[name.upper()] = DDSConverter.convert_image_to_dds(
                image=tex, output_dir=skin_dir, base_filename=spec["file"],
                format_type=fmt, generate_mipmaps=True,
            )

        for name, img in (finish_textures or {}).items():
            spec = FINISH_TEXTURE_SPECS.get(name.upper())
            if img is None or spec is None or name.upper() in skip:
                continue
            tex = ImageProcessor.resize_texture(img.convert("RGBA"), spec["size"])
            if spec["format"].startswith("BC1"):
                tex = tex.convert("RGB").convert("RGBA")  # fresnel has no alpha
            out[name.upper()] = DDSConverter.convert_image_to_dds(
                image=tex, output_dir=skin_dir, base_filename=spec["file"],
                format_type=spec["format"], generate_mipmaps=True,
            )

        for name, data in (raw_textures or {}).items():
            name = name.upper()
            if name in out or name in skip or not re.fullmatch(r"[A-Z0-9_]+", name):
                continue
            path = skin_dir / f"{FINISH_TEXTURE_SPECS.get(name, {}).get('file', name.lower())}.dds"
            path.write_bytes(data)
            out[name] = path
        return out

    @staticmethod
    def stale_paint_entry(xml_path: Path, livery_id: int) -> bool:
        """
        True when the slot has a PAINT texture pointing at its own BODY file - written by an earlier build of this
        app. Verified in game (ginetta_g40_cup, 2026-11-26): on the Matte base, PAINT = body.dds made the car turn
        dark with triangle artefacts from a distance; BODY alone works at every distance. Never write PAINT.
        """
        try:
            tex = (XMLManager.check_collision(xml_path, livery_id) or {}).get("textures") or {}
            tex = {k.upper(): (v or "").replace("/", "\\").lower() for k, v in tex.items()}
            return bool(tex.get("PAINT")) and tex.get("PAINT") == tex.get("BODY")
        except Exception:
            return False

    @staticmethod
    def merge_body_alpha(texture_image: Image.Image, alpha_source: Image.Image) -> Image.Image:
        """RGB from `texture_image` + alpha (paint fx mask) from `alpha_source`, resized to match."""
        rgba = texture_image.convert("RGBA")
        src = alpha_source if alpha_source.mode in ("RGBA", "LA", "L") else alpha_source.convert("RGBA")
        alpha = src.getchannel("A") if src.mode in ("RGBA", "LA") else src
        if alpha.size != rgba.size:
            alpha = alpha.resize(rgba.size, Image.Resampling.LANCZOS)
        rgba.putalpha(alpha)
        return rgba

    @staticmethod
    def file_stamp(car_folder_name: str, rel_path: str) -> Optional[Tuple[int, int]]:
        """(size, mtime_ns) of a file referenced from the car XML, or None if it doesn't exist."""
        if not rel_path:
            return None
        f = LiveryInstaller.get_overrides_path() / car_folder_name / rel_path.replace("\\", "/").lstrip("/")
        try:
            st = f.stat()
            return (st.st_size, st.st_mtime_ns)
        except OSError:
            return None

    @staticmethod
    def reusable_folder(car_folder_name: str, livery_id: int, rel_path: str) -> Optional[str]:
        """
        The sub-folder (relative to the car folder) that holds `rel_path`, if changed files for this livery
        can safely be written there: it must be a real sub-folder inside the car folder and no OTHER livery
        slot may use files from it (otherwise editing this one would change that one too).
        """
        if not rel_path:
            return None
        parent = PureWindowsPath(rel_path.replace("/", "\\").lstrip("\\")).parent
        parts = [p for p in parent.parts if p not in ("", ".")]
        if not parts or ".." in parts or parent.is_absolute() or parent.drive:
            return None
        folder = "\\".join(parts)
        key = folder.lower()
        xml_path = LiveryInstaller.get_car_xml_path(car_folder_name)
        for entry in XMLManager.parse_overrides(xml_path):
            if entry["livery_id"] == str(livery_id).strip():
                continue
            used = [entry.get("preview_path", "")] + list((entry.get("textures") or {}).values())
            for p in used:
                p_parent = str(PureWindowsPath(p.replace("/", "\\").lstrip("\\")).parent).lower()
                if p and p_parent == key:
                    return None
        return folder

    @staticmethod
    def create_backup(xml_path: Path) -> Optional[Path]:
        """
        Creates a timestamped backup before modifying an XML file:
        e.g. bmw_m4_gt3_backup_20260901_193000.xml.bak
        """
        if not xml_path.exists() or xml_path.stat().st_size == 0:
            return None

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = f"{xml_path.stem}_backup_{timestamp}.xml.bak"
        backup_path = xml_path.parent / backup_name

        shutil.copy2(xml_path, backup_path)
        print(f"[LiveryInstaller] Created backup at {backup_path}")
        return backup_path

    @staticmethod
    def list_backups(car_folder_name: str) -> List[Tuple[Path, str]]:
        """
        Lists all available .bak files for a car folder, sorted newest first.
        Returns a list of tuples: (backup_file_path, formatted_timestamp_string).
        """
        car_dir = LiveryInstaller.get_overrides_path() / car_folder_name
        if not car_dir.exists():
            return []

        backups = []
        for file in car_dir.glob("*.xml.bak"):
            mtime = file.stat().st_mtime
            dt = datetime.datetime.fromtimestamp(mtime)
            formatted = dt.strftime("%Y-%m-%d %H:%M:%S")
            backups.append((file, f"{file.name} ({formatted})"))

        # Sort newest first
        backups.sort(key=lambda x: x[0].stat().st_mtime, reverse=True)
        return backups

    @staticmethod
    def restore_backup(backup_path: Path, car_folder_name: str) -> Path:
        """Restores a selected backup file over the active car XML."""
        if not backup_path.exists():
            raise FileNotFoundError(f"Backup file not found: {backup_path}")

        target_xml = LiveryInstaller.get_car_xml_path(car_folder_name)
        target_xml.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(backup_path, target_xml)
        print(f"[LiveryInstaller] Restored {backup_path} -> {target_xml}")
        return target_xml

    @staticmethod
    def list_installed_liveries(car_folder_name: str) -> List[dict]:
        """Returns all installed livery overrides parsed from the car XML."""
        xml_path = LiveryInstaller.get_car_xml_path(car_folder_name)
        return XMLManager.parse_overrides(xml_path)

    @staticmethod
    def load_installed_livery(
        car_folder_name: str,
        livery_id: int,
    ) -> Tuple[Image.Image, Optional[Image.Image], dict]:
        """
        Loads an installed livery from the AMS2 Overrides folder.
        Returns: (texture_image, preview_image_or_none, metadata_dict)
        """
        xml_path = LiveryInstaller.get_car_xml_path(car_folder_name)
        if not xml_path.exists():
            raise FileNotFoundError(f"Configuration XML not found for '{car_folder_name}' at {xml_path}")

        meta = XMLManager.check_collision(xml_path, livery_id)
        if not meta:
            raise ValueError(f"Livery slot #{livery_id} not found in {xml_path.name}")

        car_dir = LiveryInstaller.get_overrides_path() / car_folder_name
        rel_texture = meta.get("texture_path", "").replace("\\", "/").lstrip("/")
        texture_file = car_dir / rel_texture

        if not texture_file.exists():
            raise FileNotFoundError(f"Livery texture file '{texture_file}' does not exist.")

        # the lossless copy kept at install (livery_masters) - the DDS itself is DXT5 and opens blocky
        from src.core.livery_masters import load_master
        texture_image = load_master(texture_file)
        if texture_image is None:
            texture_image = DDSConverter.load_dds_image(texture_file)
        else:
            print(f"[LiveryInstaller] opened the lossless copy of {texture_file.name} ({texture_image.size})")

        preview_image = None
        rel_preview = meta.get("preview_path", "").replace("\\", "/").lstrip("/")
        if rel_preview:
            preview_file = car_dir / rel_preview
            if preview_file.exists():
                try:
                    preview_image = DDSConverter.load_dds_image(preview_file)
                except Exception as e:
                    print(f"[LiveryInstaller] Could not load preview DDS: {e}")

        # Wheels & other textures the studio can edit
        extra_images: Dict[str, Image.Image] = {}
        for name, rel in (meta.get("textures") or {}).items():
            if name == "BODY" or name not in TEXTURE_SPECS or not rel:
                continue
            f = car_dir / rel.replace("\\", "/").lstrip("/")
            if f.exists():
                try:
                    extra_images[name] = DDSConverter.load_dds_image(f)
                except Exception as e:
                    print(f"[LiveryInstaller] Could not load {name} texture: {e}")
        meta["extra_images"] = extra_images

        # Helmet / suit (HELMET_OVERRIDE / OUTFIT_OVERRIDE blocks with the same id) - see src/core/driver_gear.py
        try:
            from src.core.driver_gear import load_livery_gear
            meta["gear"] = load_livery_gear(car_folder_name, livery_id)
        except Exception as e:
            print(f"[LiveryInstaller] Could not load helmet / suit textures: {e}")
            meta["gear"] = {}

        # Where every loaded file came from, so a later install can reuse the ones the user didn't touch
        source_paths: Dict[str, str] = {"BODY": meta.get("texture_path", "")}
        if preview_image is not None:
            source_paths["PREVIEW"] = meta.get("preview_path", "")
        for name in extra_images:
            source_paths[name] = (meta.get("textures") or {}).get(name, "")
        meta["source"] = {
            "car": car_folder_name,
            "livery_id": int(livery_id),
            "paths": source_paths,
            "stamps": {n: LiveryInstaller.file_stamp(car_folder_name, p) for n, p in source_paths.items()},
        }

        return texture_image, preview_image, meta

    @staticmethod
    def install_livery(
        car_folder_name: str,
        livery_id: int,
        team_name: str,
        driver: str,
        texture_image: Image.Image,
        finish_type: str = "Gloss",
        base_livery: str = DEFAULT_BASE_LIVERY,
        custom_preview_image: Optional[Image.Image] = None,
        extra_textures: Optional[Dict[str, Image.Image]] = None,
        keep_existing: Optional[Dict[str, str]] = None,
        body_alpha: Optional[Image.Image] = None,
        remove_textures: Optional[Iterable[str]] = None,
        skin_folder: Optional[str] = None,
        report: Optional[dict] = None,
        finish_textures: Optional[Dict[str, Image.Image]] = None,
        raw_textures: Optional[Dict[str, bytes]] = None,
    ) -> Tuple[Path, Optional[Path]]:
        """
        Full installation:
        1. Builds body.dds (alpha finish, 4K, DXT5+mips), preview.dds (2048x768) and any extra
           textures such as wheel rims (see build_livery_assets).
        2. Creates a timestamped backup of the car XML.
        3. Surgically inserts/updates the LIVERY_OVERRIDE (creating the XML from _dist.xml if needed).

        Editing an installed livery (all optional):
          keep_existing   {asset: relative path} - files the user didn't change. They are NOT rebuilt or
                          re-compressed; the XML keeps pointing at them ('BODY', 'PREVIEW', 'WHEELDIFF', ...).
          body_alpha      original BODY, whose alpha (paint fx mask) is kept when the body is rebuilt.
          remove_textures texture names to drop from the XML block (e.g. rims the user cleared).
          skin_folder     sub-folder (relative to the car folder) to write rebuilt files into - normally the
                          livery's own folder, see reusable_folder(). Default: <team>_<driver>_<id>.
          report          if given, filled with {"built": [...], "kept": [...], "removed": [...]}.
        finish_textures   {'SPEC': img, 'FRESNEL': img} for chrome liveries (see build_livery_assets).
        raw_textures      {NAME: DDS bytes} written unchanged - extras of a stock livery (spec map, banner, ...).

        Returns: (installed_dir_path, backup_path_or_none)
        """
        car_dir = LiveryInstaller.get_overrides_path() / car_folder_name
        car_dir.mkdir(parents=True, exist_ok=True)
        keep = {k.upper(): v for k, v in (keep_existing or {}).items() if v}

        folder = skin_folder or slugify(f"{team_name}_{driver}_{livery_id}")
        if skin_folder:
            # never overwrite a file we're keeping for a different asset (e.g. someone's BODY named preview.dds)
            to_build = {"BODY", "PREVIEW", *[n.upper() for n, img in (extra_textures or {}).items() if img is not None],
                        *[n.upper() for n, img in (finish_textures or {}).items() if img is not None]}
            to_build -= set(keep)
            kept_lower = {v.replace("/", "\\").lstrip("\\").lower() for v in keep.values()}
            for name in to_build:
                fname = "preview" if name == "PREVIEW" else                     {**TEXTURE_SPECS, **FINISH_TEXTURE_SPECS}.get(name, {}).get("file")
                if fname and f"{folder}\\{fname}.dds".lower() in kept_lower:
                    folder = slugify(f"{team_name}_{driver}_{livery_id}")
                    break
        target_skin_dir = car_dir / Path(*folder.split("\\"))

        built = LiveryInstaller.build_livery_assets(
            skin_dir=target_skin_dir,
            texture_image=texture_image,
            finish_type=finish_type,
            custom_preview_image=custom_preview_image,
            extra_textures=extra_textures,
            skip=keep.keys(),
            body_alpha=body_alpha,
            finish_textures=finish_textures,
            raw_textures=raw_textures,
        )

        xml_path = LiveryInstaller.get_car_xml_path(car_folder_name)
        backup_path = LiveryInstaller.create_backup(xml_path)

        rel = {name: f"{folder}\\{path.name}" for name, path in built.items()}
        for name, path in keep.items():
            rel.setdefault(name, path)
        extra_rel = {name: p for name, p in rel.items() if name not in ("BODY", "PREVIEW")}
        remove_set = {n.upper() for n in (remove_textures or ())}
        if LiveryInstaller.stale_paint_entry(xml_path, livery_id):
            remove_set.add("PAINT")   # left by an earlier build - it breaks the Matte base from a distance
        removed = sorted(remove_set - set(extra_rel))
        display_title = f"{team_name} #{livery_id}" if str(livery_id) not in team_name else team_name

        XMLManager.upsert_livery(
            xml_path=xml_path,
            livery_id=livery_id,
            team_name=display_title,
            rel_body_path=rel["BODY"],
            rel_preview_path=rel["PREVIEW"],
            base_livery=base_livery,
            extra_textures=extra_rel,
            remove_textures=removed,
        )

        if report is not None:
            report["built"] = sorted(built)
            report["kept"] = sorted(n for n in keep if n not in built)
            report["removed"] = removed
            report["folder"] = folder

        return target_skin_dir, backup_path

    @staticmethod
    def install_livery_from_file(
        file_path: Path,
        car_folder_name: str,
        livery_id: int,
        team_name: str,
        driver: str,
        finish_type: str = "Gloss",
        base_livery: str = "Default",
        custom_preview_image: Optional[Image.Image] = None,
    ) -> Tuple[Path, Optional[Path]]:
        """
        Installs a pre-made livery file (DDS, PNG, JPG, TGA, BMP, etc.) directly without AI:
        - If DDS: loads via DDSConverter.load_dds_image and preserves the original alpha channel
        - If other image format: loads via PIL and applies selected finish_type
        - Generates preview thumbnail (custom or auto-generated)
        - Converts to DDS and surgically updates the car XML override

        Returns: (installed_dir_path, backup_path_or_none)
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Livery file not found: {file_path}")

        ext = file_path.suffix.lower()
        if ext == ".dds":
            texture_img = DDSConverter.load_dds_image(file_path)
            effective_finish = "__preserve__"
        else:
            with Image.open(file_path) as img:
                texture_img = img.convert("RGBA").copy()
            effective_finish = finish_type

        return LiveryInstaller.install_livery(
            car_folder_name=car_folder_name,
            livery_id=livery_id,
            team_name=team_name,
            driver=driver,
            texture_image=texture_img,
            finish_type=effective_finish,
            base_livery=base_livery,
            custom_preview_image=custom_preview_image,
            remove_textures=("SPEC", "FRESNEL"),  # a new body: chrome maps left in the slot would no longer match
        )

