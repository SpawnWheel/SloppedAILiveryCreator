"""
Driver gear: the helmet and race suit (outfit) a livery slot uses in AMS2.

How it works in the game (from every car's <car>_dist.xml, HELMETS / OUTFITS sections)
-------------------------------------------------------------------------------------
A livery slot can also replace the driver's helmet and suit. They are separate blocks in the same car XML,
tied to the livery by the same LIVERY id:

    <HELMET_OVERRIDE LIVERY="59" BASEHELMET="DEFAULT">
        <TEXTURE NAME="BODY" PATH="team\\helmet.dds" />          helmet shell   2048 x 2048, DXT1
        <TEXTURE NAME="VISOR" PATH="team\\helmet_visor.dds" />   visor          2048 x 2048, DXT5
    </HELMET_OVERRIDE>
    <OUTFIT_OVERRIDE LIVERY="59" BASEOUTFIT="DEFAULT">
        <TEXTURE NAME="BODY_DIFF" PATH="team\\suit_body.dds" />  torso          2048 x 2048, DXT1
        <TEXTURE NAME="ARMS_DIFF" ... />  LEGS_DIFF  GLOVES_DIFF  SEATBELTS_DIFF
    </OUTFIT_OVERRIDE>

Helmet texture names: 253 cars' _dist.xml say BODY / VISOR, 24 newer ones (and published skin packs such as the
F1 2024 pack) say BODY_DIFF / VISOR_DIFF. Not tested in game which one each car reads, so the helmet is written
under both names pointing at the same file - the game ignores a name it doesn't use.

The UV layout of a helmet / suit depends on the driver model of the car's class (the F-Ultimate helmet sheet looks
nothing like the MCR 2000 one), so painting always starts from a texture for that car: a template, a skin pack,
or gear another installed livery already uses (find_installed_gear).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Dict, Iterable, List, Optional, Tuple

from PIL import Image

from src.core.xml_manager import XMLManager


@dataclass(frozen=True)
class GearSlot:
    key: str            # our id for the slot
    kind: str           # "HELMET" or "OUTFIT" (which XML block)
    texture: str        # TEXTURE NAME written to the XML
    aliases: Tuple[str, ...]  # other names meaning the same texture (also written / read)
    file: str           # DDS file name (without .dds)
    format: str         # texconv format
    label: str
    hint: str           # what the file is usually called in template packs / skin packs


GEAR_SLOTS: List[GearSlot] = [
    GearSlot("HELMET", "HELMET", "BODY", ("BODY_DIFF",), "helmet", "BC1_UNORM", "Helmet",
             "helmet / casco / *_helmet_diff"),
    GearSlot("VISOR", "HELMET", "VISOR", ("VISOR_DIFF",), "helmet_visor", "BC3_UNORM", "Visor",
             "visor / *_visor_diff"),
    GearSlot("SUIT_BODY", "OUTFIT", "BODY_DIFF", (), "suit_body", "BC1_UNORM", "Suit · Torso",
             "body / torso / suit / mono"),
    GearSlot("SUIT_ARMS", "OUTFIT", "ARMS_DIFF", (), "suit_arms", "BC1_UNORM", "Suit · Arms",
             "arms / brazos"),
    GearSlot("SUIT_LEGS", "OUTFIT", "LEGS_DIFF", (), "suit_legs", "BC1_UNORM", "Suit · Legs",
             "legs / piernas"),
    GearSlot("GLOVES", "OUTFIT", "GLOVES_DIFF", (), "gloves", "BC1_UNORM", "Gloves",
             "gloves / guantes"),
    GearSlot("SEATBELTS", "OUTFIT", "SEATBELTS_DIFF", (), "seatbelts", "BC1_UNORM", "Seatbelts",
             "seatbelts / belts / harness"),
]
GEAR_BY_KEY: Dict[str, GearSlot] = {s.key: s for s in GEAR_SLOTS}
HELMET_KEYS = [s.key for s in GEAR_SLOTS if s.kind == "HELMET"]
OUTFIT_KEYS = [s.key for s in GEAR_SLOTS if s.kind == "OUTFIT"]
GEAR_MAX_SIZE = 2048


def xml_names(slot: GearSlot) -> List[str]:
    return [slot.texture, *slot.aliases]


def slot_for_name(kind: str, name: str) -> Optional[GearSlot]:
    """Which slot an XML TEXTURE NAME in a HELMET / OUTFIT block fills (None for spec maps etc.)."""
    name = name.upper()
    for s in GEAR_SLOTS:
        if s.kind == kind.upper() and name in xml_names(s):
            return s
    return None


def _pow2(n: int) -> int:
    p = 256
    while p < n and p < GEAR_MAX_SIZE:
        p *= 2
    # nearest of p and p/2
    return p if p == 256 or (n - p // 2) > (p - n) else p // 2


def output_size(img: Image.Image) -> Tuple[int, int]:
    """Game texture size for a gear image: each side the nearest power of two, 256..2048 (2:1 sheets stay 2:1)."""
    return _pow2(img.width), _pow2(img.height)


def prepare_texture(slot: GearSlot, img: Image.Image) -> Image.Image:
    """Resizes to a power-of-two game size; DXT1 slots get a solid alpha."""
    from src.core.image_processor import ImageProcessor

    rgba = img.convert("RGBA")
    size = output_size(rgba)
    if rgba.size != size:
        rgba = ImageProcessor.resize_keep_colour(rgba, size)
    if slot.format.startswith("BC1"):
        rgba = ImageProcessor.flatten_on(rgba)
    return rgba


def build_gear_assets(skin_dir: Path, images: Dict[str, Image.Image], keep_masters: bool = True) -> Dict[str, Path]:
    """Writes one DDS per gear slot into skin_dir. Returns {slot key: dds path}. keep_masters: also keep the
    lossless copy (livery_masters) so the texture reopens sharp - not for ZIP exports in a temp folder."""
    from src.core.dds_converter import DDSConverter
    from src.core.livery_masters import save_master

    skin_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Path] = {}
    for key, img in images.items():
        slot = GEAR_BY_KEY.get(key)
        if slot is None or img is None:
            continue
        tex = prepare_texture(slot, img)
        out[key] = DDSConverter.convert_image_to_dds(
            image=tex, output_dir=skin_dir, base_filename=slot.file, format_type=slot.format, generate_mipmaps=True,
        )
        if keep_masters:
            save_master(out[key], tex)   # reopening a DXT1 file is blocky - keep the exact picture
    return out


def write_gear_xml(xml_path: Path, livery_id: int, rel_paths: Dict[str, str],
                   remove: Iterable[str] = ()) -> None:
    """Upserts the HELMET_OVERRIDE / OUTFIT_OVERRIDE blocks for rel_paths {slot key: relative path}."""
    remove = set(remove) - set(rel_paths)
    for kind in ("HELMET", "OUTFIT"):
        tex: Dict[str, str] = {}
        drop: List[str] = []
        for s in GEAR_SLOTS:
            if s.kind != kind:
                continue
            if s.key in rel_paths:
                for n in xml_names(s):
                    tex[n] = rel_paths[s.key]
            elif s.key in remove:
                drop += xml_names(s)
        if tex or drop:
            XMLManager.upsert_gear_override(xml_path, kind, livery_id, tex, drop)


def gear_folder(car_folder: str, livery_id: int, fallback: str) -> str:
    """
    The sub-folder (relative to the car folder) for this slot's gear files: the livery's own folder when only this
    slot uses it, otherwise `fallback`.
    """
    from src.core.installer import LiveryInstaller

    xml_path = LiveryInstaller.get_car_xml_path(car_folder)
    entry = XMLManager.check_collision(xml_path, livery_id) or {}
    body = entry.get("texture_path", "")
    if body:
        folder = LiveryInstaller.reusable_folder(car_folder, livery_id, body)
        if folder:
            return folder
    return fallback


def install_gear(
    car_folder: str,
    livery_id: int,
    images: Dict[str, Image.Image],
    remove: Iterable[str] = (),
    folder: Optional[str] = None,
    fallback_folder: Optional[str] = None,
    backup: bool = True,
) -> dict:
    """
    Installs helmet / suit textures for a livery slot: DDS files into the car's folder + the XML blocks.
    images  {slot key: image} to (re)write.   remove: slot keys to take out of the XML (back to the default gear).
    folder  sub-folder to write to (the livery's folder from the install just done); default: gear_folder().
    Returns {"built": [keys], "removed": [keys], "folder": str, "backup": Optional[Path]}.
    """
    from src.core.installer import LiveryInstaller

    car_dir = LiveryInstaller.get_overrides_path() / car_folder
    car_dir.mkdir(parents=True, exist_ok=True)
    xml_path = LiveryInstaller.get_car_xml_path(car_folder)
    folder = folder or gear_folder(car_folder, livery_id, fallback_folder or f"driver_gear_{livery_id}")
    built = build_gear_assets(car_dir / Path(*folder.split("\\")), images) if images else {}
    backup_path = LiveryInstaller.create_backup(xml_path) if backup else None
    rel = {k: f"{folder}\\{p.name}" for k, p in built.items()}
    removed = sorted(set(remove) - set(rel))
    write_gear_xml(xml_path, livery_id, rel, removed)
    return {"built": sorted(built), "removed": removed, "folder": folder, "backup": backup_path}


def _load_texture(path: Path) -> Optional[Image.Image]:
    from src.core.dds_converter import DDSConverter
    from src.core.image_io import load_any_image
    from src.core.livery_masters import load_master

    if not path.exists():
        return None
    try:
        if path.suffix.lower() == ".dds":
            img = load_master(path)
            return img if img is not None else DDSConverter.load_dds_image(path)
        return load_any_image(str(path))
    except Exception as e:
        print(f"[DriverGear] could not load {path}: {e}")
        return None


def gear_paths(car_dir: Path, blocks: Dict[str, Dict[str, str]]) -> Dict[str, Tuple[str, Path]]:
    """{slot key: (relative path, absolute path)} from one livery's parsed HELMET / OUTFIT blocks."""
    out: Dict[str, Tuple[str, Path]] = {}
    for kind, tex in blocks.items():
        for name, rel in tex.items():
            slot = slot_for_name(kind, name)
            if slot is None or not rel or slot.key in out:
                continue
            parts = PureWindowsPath(rel.replace("/", "\\").lstrip("\\")).parts
            if ".." in parts:
                continue
            p = car_dir.joinpath(*parts)
            if p.exists() and p.stat().st_size > 0:
                out[slot.key] = (rel, p)
    return out


def load_livery_gear(car_folder: str, livery_id: int) -> Dict[str, Tuple[Image.Image, str]]:
    """The helmet / suit textures an installed livery slot uses: {slot key: (image, relative path)}."""
    from src.core.installer import LiveryInstaller

    car_dir = LiveryInstaller.get_overrides_path() / car_folder
    blocks = XMLManager.parse_gear_overrides(LiveryInstaller.get_car_xml_path(car_folder)).get(
        str(livery_id).strip(), {})
    out: Dict[str, Tuple[Image.Image, str]] = {}
    for key, (rel, path) in gear_paths(car_dir, blocks).items():
        img = _load_texture(path)
        if img is not None:
            out[key] = (img, rel)
    return out


@dataclass
class InstalledGear:
    car: str
    livery_id: str
    livery_name: str
    xml_file: str
    files: Dict[str, Path]   # slot key -> texture file

    @property
    def summary(self) -> str:
        return ", ".join(GEAR_BY_KEY[k].label for k in GEAR_BY_KEY if k in self.files)

    def load(self) -> Dict[str, Image.Image]:
        out = {}
        for key, path in self.files.items():
            img = _load_texture(path)
            if img is not None:
                out[key] = img
        return out


def find_installed_gear(overrides_root: Path, car_first: Optional[str] = None) -> List[InstalledGear]:
    """
    Every helmet / suit set any installed livery uses (all car XMLs in the Overrides folder, _dist.xml excluded),
    only listing files that exist. The car `car_first` comes first - other cars may use a different driver model.
    """
    root = Path(overrides_root)
    found: List[InstalledGear] = []
    if not root.exists():
        return found
    seen = set()
    for car_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for xml in sorted(car_dir.glob("*.xml")):
            if xml.stem.lower().endswith("_dist"):
                continue
            gear = XMLManager.parse_gear_overrides(xml)
            if not gear:
                continue
            names = {e["livery_id"]: e["name"] for e in XMLManager.parse_overrides(xml)}
            for lid, blocks in gear.items():
                files = {k: p for k, (_, p) in gear_paths(car_dir, blocks).items()}
                if not files:
                    continue
                sig = tuple(sorted(str(p).lower() for p in files.values()))
                if sig in seen:   # same files reused by several slots / XMLs
                    continue
                seen.add(sig)
                found.append(InstalledGear(car_dir.name, lid, names.get(lid, ""), xml.name, files))
    if car_first:
        found.sort(key=lambda g: g.car.lower() != car_first.lower())
    return found
