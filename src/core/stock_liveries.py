"""
Reads AMS2's own (stock) liveries straight from the installed game, so one can be opened as a starting point.

Everything here is READ-ONLY: the game's archives are opened, never written.

Where things live (AMS2 install folder, checked Dec 2026):
  Pakfiles/Vehicles/vehiclespersistent.bff   the .rcf config of every car: livery names, which texture each livery ID
                                             uses, and what each BASELIVERY is made of
  Pakfiles/Vehicles/<car>_Livery.bff         the textures (some sit in <car>.bff or CommonVehicleTextures.bff)
  Pakfiles/GUIVEHICLEIMAGES.bff              the 2048 x 768 menu pictures, <car>_livery_<ID>.dds

The texture number is NOT the livery order (Ginetta G40 Cup: ID 70 = texture 22), so the .rcf is always asked.

Archive format worked out by the PCarsTools project (MIT, https://github.com/Nenkai/PCarsTools): RC4 for the table of
contents and each file, an RC6-style cipher for the file names, zlib for the data.
"""

from __future__ import annotations

import html
import io
import re
import struct
import tempfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image

from src.utils.constants import DEFAULT_BASE_LIVERY, TEXTURE_SPECS


class StockLiveryError(Exception):
    """A stock livery can't be read (game files missing, moved or in a new format)."""


# ------------------------------------------------------------------------------------------------ .bff archives

# one per archive family: car archives, vehiclespersistent, GUIVEHICLEIMAGES, CommonVehicleTextures
_KEYS = [bytes.fromhex(k) for k in (
    "4f64636572785174514a4962786f4c424b5637705065",
    "35427b374e55457e29512d652b385625484132342a69",
    "574b3877515852715770537747595a4353787849766f",
    "45566a6f3646467b365164705b777c5f2c66604b5624",
)]
_NAME_KEY = bytes.fromhex("cbbbf59ffab29896cbdddb9ce396f2c2dc93f3e8bcba99dbcdcc899abcaa98e9a8a8c5f9fbb6d0d8a8c688ce")
_HEADER, _TOC_ENTRY, _NAMES_HEADER = 0x130, 42, 0x308
_ENC_RC4 = 2


def _rc4(key: bytes, data: bytes) -> bytes:
    s = list(range(256))
    j = 0
    for i in range(256):
        j = (j + s[i] + key[i % len(key)]) & 255
        s[i], s[j] = s[j], s[i]
    out = bytearray(len(data))
    a = j = 0
    for i, c in enumerate(data):
        a = (a + 1) & 255
        x = s[a]
        j = (j + x) & 255
        y = s[j]
        s[a], s[j] = y, x
        out[i] = c ^ s[(x + y) & 255]
    return bytes(out)


def _name_schedule() -> np.ndarray:
    mask = 0xFFFFFFFF

    def rol(v: int, n: int) -> int:
        n &= 31
        return ((v << n) | (v >> (32 - n))) & mask if n else v

    k = list(_NAME_KEY)
    s = [0xB7E15163]
    for _ in range(63):
        s.append((s[-1] + 0x9E3779B9) & mask)
    a = b = i = j = 0
    for x in range(1, 193):
        a = s[i] = rol((s[i] + a + b) & mask, 3)
        kr = k[j] ^ ((0xAEB3F79A >> (j % 4 * 8)) & 255) if x <= 44 else k[j]
        b = k[j] = rol((kr + a + b) & mask, a + b)
        i, j = (i + 1) % 64, (j + 1) % 44
    return np.array(s, dtype=np.uint32)


_SCHEDULE = _name_schedule()


def _decrypt_names(data: bytes) -> bytes:
    """The file-name table, all 16-byte blocks at once."""
    w = np.frombuffer(data, "<u4").reshape(-1, 4)
    k0, k1, k2, k3 = (w[:, i].copy() for i in range(4))
    s = _SCHEDULE

    def ror(v, n):
        return np.where(n == 0, v, (v >> n) | (v << ((32 - n) & 31)))

    k2, k0 = k2 - s[63], k0 - s[62]
    for i in range(30, 0, -1):
        k0, k1, k2, k3 = k3, k0, k1, k2
        a = k3 * (k3 * 2 + 1)
        a = (a << 2) | (a >> 30)
        b = k1 * (k1 * 2 + 1)
        b = (b << 2) | (b >> 30)
        k2 = ror(k2 - s[2 * i + 1], b & 31) ^ a
        k0 = ror(k0 - s[2 * i], a & 31) ^ b
    return np.stack([k0, k1 - s[0], k2, k3 - s[1]], 1).astype("<u4").tobytes()


class PakArchive:
    """One .bff archive. Only its table of contents is kept; files are read when asked for."""

    def __init__(self, path: Path):
        self.path = Path(path)
        try:
            size = self.path.stat().st_size
            with open(self.path, "rb") as f:
                head = f.read(_HEADER)
                count = struct.unpack_from("<I", head, 8)[0]
                toc_size, _, names_size = struct.unpack_from("<III", head, 0x118)
                if head[:4] != b" KAP" or head[0x12D] != _ENC_RC4 or toc_size < count * _TOC_ENTRY:
                    raise ValueError("unexpected header")
                toc = f.read(toc_size)
                f.seek(_NAMES_HEADER, 1)
                names = f.read((names_size - _NAMES_HEADER + 15) & ~15)
            self._key = self._find_key(toc, size)
            toc = _rc4(self._key, toc)
            names = _decrypt_names(names[:len(names) // 16 * 16])
            base = _HEADER + toc_size + _NAMES_HEADER
            self.files: Dict[str, Tuple[int, int, int, int]] = {}
            for i in range(count):
                pos, packed, full = struct.unpack_from("<QII", toc, i * _TOC_ENTRY + 8)
                kind = toc[i * _TOC_ENTRY + 32]
                at = struct.unpack_from("<Q", names, i * 16)[0] - base
                name = names[at + 1:at + 1 + names[at]].decode("latin-1").lower()
                self.files[name] = (pos, packed, full, kind)
        except StockLiveryError:
            raise
        except Exception as e:
            raise StockLiveryError(f"{self.path.name} can't be read ({e}). A game update may have changed the "
                                   "file format.") from e

    @staticmethod
    def _find_key(toc: bytes, archive_size: int) -> bytes:
        for key in _KEYS:
            pos, packed = struct.unpack_from("<QI", _rc4(key, toc[:_TOC_ENTRY]), 8)
            if 0 < pos and pos + packed <= archive_size:
                return key
        raise ValueError("unknown key")

    def read(self, name: str) -> bytes:
        try:
            pos, packed, full, kind = self.files[name.lower()]
            with open(self.path, "rb") as f:
                f.seek(pos)
                data = _rc4(self._key, f.read(packed))
            if kind == 1:
                data = zlib.decompress(data, 15 if data[:1] == b"\x78" else -15)
            elif kind != 0:
                raise ValueError(f"compression type {kind}")
            if len(data) != full:
                raise ValueError("wrong size")
            return data
        except Exception as e:
            raise StockLiveryError(f"'{name}' can't be read from {self.path.name} ({e}).") from e


# ------------------------------------------------------------------------------------------------ .rcf configs

_COMMENT = re.compile(r"<!--.*?-->", re.S)
_ATTR = re.compile(r'(\w+)\s*=\s*"([^"]*)"')
_REPLACE = re.compile(r"<REPLACE\s+([^>]*?)/?>", re.I)
_BASE = re.compile(r'<BASELIVERY\s+NAME\s*=\s*"([^"]+)"\s*>(.*?)</BASELIVERY>', re.S | re.I)
_CONDITION = re.compile(r'<CONDITION\s+LIVERY\s*=\s*"(\d+)"\s*>(.*?)</CONDITION>', re.S | re.I)
_NAME = re.compile(r'<NAME\s+LIVERY\s*=\s*"(\d+)"\s+NAME\s*=\s*"([^"]*)"', re.I)
_OVERRIDES_FILE = re.compile(r'<USEROVERRIDESFILE\s+VALUE\s*=\s*"([^"]+)"', re.I)
_COLOURS = ("purple", "orange", "yellow", "silver", "green", "white", "black", "gold", "grey", "blue", "red")


def _norm(path: str) -> str:
    return path.replace("/", "\\").lower()


def _stem(path: str) -> str:
    return path.rsplit("\\", 1)[-1].rsplit(".", 1)[0]


@dataclass
class StockLivery:
    livery_id: int
    name: str
    base_livery: str                    # BASELIVERY to install it on
    base_exact: bool                    # False: its paint material isn't offered as a base, this is the closest one
    body: str                           # texture path inside the archives ("" = not found in the config)
    textures: Dict[str, str] = field(default_factory=dict)   # other overridable TEXTURE names -> path
    lost: List[str] = field(default_factory=list)            # replaced parts a custom livery has no name for


@dataclass
class _Base:
    name: str
    textures: Dict[str, str]            # original texture path -> TEXTURE name
    defaults: Dict[str, str]            # TEXTURE name -> the base's own texture
    materials: Set[str]                 # paint material(s) this base switches to
    replaces: Set[str]                  # stems of the car's paint materials


OTHER = "small details"
_PARTS = (("tyres", ("tire", "tyre", "tread")), ("rims", ("rim", "wheel")), ("banner", ("banner",)),
          ("windows", ("window", "windscreen", "glass", "rearwin")), ("spec map", ("spec",)),
          ("number plate", ("plate",)))


def part_name(texture: str) -> str:
    """What a texture file is, in plain words, from its name."""
    stem = _stem(texture)
    return next((label for label, words in _PARTS if any(w in stem for w in words)), OTHER)


def _replacements(block: str) -> List[Dict[str, str]]:
    return [{k.upper(): _norm(v) for k, v in _ATTR.findall(r)} for r in _REPLACE.findall(block)]


def _closest_base(bases: List[_Base], materials: Set[str]) -> str:
    """Base livery for a paint material no base offers: by what its name says, else the car's normal paint."""
    words = " ".join(_stem(m) for m in materials)
    by_name = {b.name.lower(): b.name for b in bases}
    if "chrome" in words and "chrome" in by_name:
        return by_name["chrome"]
    if "matte" in words and "matte" in by_name:
        return by_name["matte"]
    if re.search(r"met(al|alic|allic)?(_|\b)", words):
        for colour in _COLOURS:
            for low, name in by_name.items():
                if colour in words and colour in low and "met" in low:
                    return name
    return by_name.get(DEFAULT_BASE_LIVERY.lower(), bases[0].name if bases else DEFAULT_BASE_LIVERY)


def parse_rcf(text: str) -> List[StockLivery]:
    """All stock liveries in a car's .rcf, with the base livery that gives the same paint."""
    text = _COMMENT.sub("", text)
    bases: List[_Base] = []
    for name, block in _BASE.findall(text):
        base = _Base(name, {}, {}, set(), set())
        for r in _replacements(block):
            if "MATERIAL" in r:
                base.materials.add(r.get("NEWMATERIAL", ""))
                base.replaces.add(_stem(r["MATERIAL"]))
            elif "TEXTURE" in r and r.get("NAME"):
                base.textures.setdefault(r["TEXTURE"], r["NAME"].upper())
                base.defaults.setdefault(r["NAME"].upper(), r.get("NEWTEXTURE", ""))
        bases.append(base)
    paint_stems = set().union(*(b.replaces for b in bases)) if bases else set()
    paint_materials = set().union(*(b.materials for b in bases)) if bases else set()
    body_slots = {t for b in bases for t, n in b.textures.items() if n == "BODY"}
    names = {int(i): html.unescape(n).strip() for i, n in _NAME.findall(text)}

    out: List[StockLivery] = []
    for lid, block in _CONDITION.findall(text):
        reps = _replacements(block)
        # only the paint decides the base - a livery may also swap e.g. the seat fabric
        paint = {r.get("NEWMATERIAL", "") for r in reps if "MATERIAL" in r and (
            _stem(r["MATERIAL"]) in paint_stems or r.get("NEWMATERIAL") in paint_materials
            or re.search(r"livery|paint", _stem(r.get("NEWMATERIAL", ""))))}
        swaps = {r["TEXTURE"]: r.get("NEWTEXTURE", "") for r in reps if "TEXTURE" in r}

        def body_of(base: _Base) -> str:
            return next((new for old, new in swaps.items() if base.textures.get(old) == "BODY"), "")

        base = next((b for b in bases if body_of(b) and (paint & b.materials if paint else not b.materials)), None)
        exact = base is not None
        if base is None:
            wanted = _closest_base(bases, paint)
            base = next((b for b in bases if b.name == wanted), _Base(wanted, {}, {}, set(), set()))
        body = body_of(base) or next((new for old, new in swaps.items() if old in body_slots), "") or next(
            (new for old, new in swaps.items() if _stem(old) in ("common_paint", "common_paint_alpha")), "")
        if not body:       # its own texture name for the paint: only sure when nothing else could be it
            rest = [new for old, new in swaps.items() if new and old not in base.textures and part_name(new) == OTHER]
            body = rest[0] if len(rest) == 1 else ""

        textures: Dict[str, str] = {}
        lost: List[str] = []
        for old, new in swaps.items():
            name = base.textures.get(old)
            if new == body or not new:
                continue
            if name and name != "BODY":
                if new != base.defaults.get(name):
                    textures.setdefault(name, new)
            elif new != old:
                lost.append(new)
        out.append(StockLivery(int(lid), names.get(int(lid), f"Livery {lid}"), base.name, exact, body, textures, lost))
    return sorted(out, key=lambda s: s.livery_id)


# ------------------------------------------------------------------------------------------------ the library

def _decode_dds(data: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as im:
            return im.convert("RGBA")
    except Exception:
        from src.core.dds_converter import DDSConverter     # formats Pillow can't read: texconv

        with tempfile.TemporaryDirectory(prefix="stock_livery_") as tmp:
            f = Path(tmp) / "texture.dds"
            f.write_bytes(data)
            return DDSConverter.load_dds_image(f)


class StockLibrary:
    """The stock liveries of one AMS2 install. Opening it is quick (one archive); the rest is read when needed."""

    def __init__(self, game_root: Path):
        self.pakfiles = Path(game_root) / "Pakfiles"
        self._archives: Dict[Path, PakArchive] = {}
        self._parsed: Dict[str, List[StockLivery]] = {}
        folder = self.pakfiles / "Vehicles"
        if not folder.is_dir():
            raise StockLiveryError(f"The game's Pakfiles folder wasn't found in {game_root}. Check the AMS2 path in "
                                   "Settings.")
        self._files = {p.stem.lower(): p for p in folder.glob("*.bff")}
        if "vehiclespersistent" not in self._files:
            raise StockLiveryError("vehiclespersistent.bff wasn't found in the game's Pakfiles\\Vehicles folder.")
        index = self._archive(self._files["vehiclespersistent"])
        self._rcf: Dict[str, str] = {}
        self._links: List[Tuple[str, str, str]] = []     # (car, overrides folder, overrides xml name)
        for name in index.files:
            if not name.endswith(".rcf") or name.endswith("_hr.rcf"):
                continue
            text = index.read(name).decode("utf-8-sig", "replace")
            m = _OVERRIDES_FILE.search(_COMMENT.sub("", text))
            if not m:
                continue
            parts = _norm(m.group(1)).split("\\")
            self._rcf[_stem(name)] = text
            self._links.append((_stem(name), parts[-2] if len(parts) > 1 else "", _stem(parts[-1])))

    def _archive(self, path: Path) -> PakArchive:
        if path not in self._archives:
            self._archives[path] = PakArchive(path)
        return self._archives[path]

    def game_car(self, car_folder: str) -> Optional[str]:
        """
        The game's own name for an Overrides folder (corvette_c8r -> chevrolet_corvette_c8r), or None when the game
        has no such car or its textures aren't installed. Variants (_ld, _sw, ...) share a folder: shortest wins.
        """
        c = car_folder.lower()
        hits = [(car != c, xml != c, folder != c, len(car), car) for car, folder, xml in self._links
                if c in (car, folder, xml) and (car in self._files or f"{car}_livery" in self._files)]
        return min(hits)[-1] if hits else None

    def liveries(self, car_folder: str) -> List[StockLivery]:
        """Stock liveries whose body texture is really in the game files."""
        car = self.game_car(car_folder)
        if car is None:
            return []
        if car not in self._parsed:
            self._parsed[car] = [s for s in parse_rcf(self._rcf[car]) if s.body and self._find(car, s.body)]
        return self._parsed[car]

    def _find(self, car: str, texture: str) -> Optional[PakArchive]:
        paths = [self._files.get(f"{car}_livery"), self._files.get(car),
                 self.pakfiles / "CommonVehicleTextures.bff"]
        for p in paths:
            if p is not None and p.exists() and texture in self._archive(p).files:
                return self._archive(p)
        return None

    def preview(self, car_folder: str, livery_id: int) -> Optional[Image.Image]:
        """The game's menu picture (2048 x 768, transparent background), or None."""
        path = self.pakfiles / "GUIVEHICLEIMAGES.bff"
        car = self.game_car(car_folder)
        if car is None or not path.exists():
            return None
        try:
            archive = self._archive(path)
            for c in dict.fromkeys([car, car_folder.lower()]):
                name = f"gui\\vehicleimages\\vehicleimages_{c}\\{c}_livery_{livery_id}.dds"
                if name in archive.files:
                    return _decode_dds(archive.read(name))
        except Exception as e:
            print(f"[StockLiveries] no menu picture for {car} #{livery_id}: {e}")
        return None

    def missing_parts(self, car_folder: str, livery: StockLivery) -> List[str]:
        """Parts (plain words) that can't come along: custom liveries have no name for them, or no file was found."""
        car = self.game_car(car_folder) or ""
        gone = livery.lost + [t for t in livery.textures.values() if not self._find(car, t)]
        return sorted({part_name(t) for t in gone}, key=lambda p: (p == OTHER, p))

    def load(self, car_folder: str, livery: StockLivery) -> Tuple[Image.Image, Optional[Image.Image], dict]:
        """
        (body, preview, meta) in the shape LiveryInstaller.load_installed_livery uses. The body keeps its alpha
        (paint-fx mask). meta["source"]["stock"] marks it as a new livery: it never counts as "already installed".
        """
        car = self.game_car(car_folder)
        where = self._find(car, livery.body) if car else None
        if where is None:
            raise StockLiveryError(f"The texture of '{livery.name}' isn't in the game files.")
        body = _decode_dds(where.read(livery.body))
        if max(body.size) < 1024:           # plain road-car paint is a tiny colour swatch: make it a sheet to paint on
            from src.core.image_processor import ImageProcessor

            side = TEXTURE_SPECS["BODY"]["size"]
            body = ImageProcessor.resize_keep_colour(body, (side, side))
        images: Dict[str, Image.Image] = {}
        raw: Dict[str, bytes] = {}
        for name, texture in livery.textures.items():
            found = self._find(car, texture)
            if found is None:
                continue
            data = found.read(texture)
            if name in TEXTURE_SPECS:
                images[name] = _decode_dds(data)       # rims / tyres: editable in the Wheels tab
            else:
                raw[name] = data                       # spec map, windscreen banner, ...: installed unchanged
        return body, self.preview(car_folder, livery.livery_id), {
            "name": livery.name,
            "base_livery": livery.base_livery,
            "extra_images": images,
            "source": {"car": car_folder, "livery_id": livery.livery_id, "paths": {}, "stock": True,
                       "raw_textures": raw},
        }


_library: Optional[StockLibrary] = None
_library_root: Optional[Path] = None


def stock_library() -> StockLibrary:
    """The library of the AMS2 install the app is set to (kept open between uses)."""
    global _library, _library_root
    from src.core.livery_masters import game_root

    root = game_root()
    if root is None:
        raise StockLiveryError("The AMS2 folder isn't set. Check the AMS2 path in Settings.")
    if _library is None or _library_root != root:
        _library, _library_root = StockLibrary(root), root
    return _library


def suggest_slot(stock_id: int, stock_ids: List[int], used: Set[int]) -> int:
    """The stock livery's own ID when that slot is free, else the car's first free one (else its own ID)."""
    if stock_id not in used:
        return stock_id
    return next((i for i in sorted(stock_ids) if i not in used), stock_id)
