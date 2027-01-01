"""
Editing an installed livery in place.

When a livery is opened from AMS2 (File > Open Existing Livery...) we remember what was loaded. At install
time `LoadedLivery.plan()` compares the current state with it and decides, per file:

  * unchanged  -> keep the existing DDS (no re-compression, no quality loss, XML keeps pointing at it)
  * changed    -> rebuild it, written into the livery's own folder
  * cleared    -> (rims) drop the TEXTURE entry so the base livery's stock rim is used again

and, when the body itself changed, keeps the original paint-fx mask (BODY alpha) instead of stamping one
flat gloss level over it - unless the user picked a Gloss level after loading.

A stock AMS2 livery (src/core/stock_liveries.py) is opened the same way but is never "in place": it isn't installed yet,
so every file is built and any slot it goes to is asked about like a new livery's.

So "change only the preview", "only recolour the rims" or "add a sponsor decal" touch only what changed.
"""

import hashlib
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from PIL import Image

ASSET_LABELS = {"BODY": "body", "PREVIEW": "preview", "WHEELDIFF": "rim", "WHEELBLURDIFF": "blur rim", "TIREDIFF": "tyre"}


def fingerprint(img: Optional[Image.Image]) -> Optional[str]:
    if img is None:
        return None
    h = hashlib.md5()
    h.update(f"{img.mode}{img.size}".encode())
    h.update(img.tobytes())
    return h.hexdigest()


def opaque_body(img: Image.Image) -> Image.Image:
    """
    An installed BODY's alpha is the paint-fx mask, not transparency (Matte / Metallic: 0 = full effect). Shown
    as-is, a matte livery opened from AMS2 looked empty in the Paint Editor - only the glossy stickers (alpha 255)
    showed. The colour is what you edit; the mask is kept separately (LoadedLivery.body_mask).
    """
    return img.convert("RGB").convert("RGBA")


STICKER_ALPHA_MIN = 230   # installed alpha at/above this = glossy sticker when the paint itself sits lower


def sticker_mask(body_mask: Image.Image) -> Optional[Image.Image]:
    """
    Where an installed livery has stickers, read back from its BODY alpha: on a Matte / Metallic base (or a satin /
    matte gloss level) the paint sits low and stickers are written at 255. Returns an "L" mask (255 = sticker),
    or None when there's nothing to split (uniform alpha, e.g. a Gloss or Chrome livery, or no low paint level).
    """
    if body_mask.mode not in ("RGBA", "LA"):
        return None
    import numpy as np

    a = np.asarray(body_mask.getchannel("A"))
    paint_level = int(np.median(a))
    if paint_level >= STICKER_ALPHA_MIN - 30:
        return None                       # paint itself is glossy: alpha can't tell stickers apart
    hit = a >= STICKER_ALPHA_MIN
    share = float(hit.mean())
    if share == 0.0 or share > 0.5:
        return None
    return Image.fromarray(hit.astype(np.uint8) * 255, "L")


def _label(names: Iterable[str]) -> str:
    return ", ".join(ASSET_LABELS.get(n, n.lower()) for n in names)


class LoadedLivery:
    """Snapshot of an installed livery as it was opened (images + where each file lives)."""

    def __init__(
        self,
        car: str,
        livery_id: int,
        paths: Dict[str, str],
        body: Image.Image,
        preview: Optional[Image.Image] = None,
        wheels: Optional[Dict[str, Image.Image]] = None,
        stamps: Optional[Dict[str, Tuple]] = None,
        body_mask: Optional[Image.Image] = None,
        stock: bool = False,
        raw_textures: Optional[Dict[str, bytes]] = None,
    ):
        """
        stock      one of the game's own liveries, livery_id is its stock ID (not an installed slot)
        raw_textures  {TEXTURE name: DDS bytes} the stock livery needs besides body and wheels (spec map, banner, ...)
        body       the body as shown / edited (opaque - see opaque_body)
        body_mask  the body as installed: its alpha is the paint-fx mask (matte / gloss / chrome areas).
                   Defaults to `body`.
        """
        self.car = car
        self.livery_id = int(livery_id)
        self.stock = bool(stock)
        self.raw_textures = dict(raw_textures or {})
        self.paths = {k.upper(): v for k, v in (paths or {}).items() if v}
        self.body = body
        self.body_mask = body_mask if body_mask is not None else body
        self.preview = preview
        self.wheels = dict(wheels or {})
        # (size, mtime) of each file at load time - a file rewritten since (e.g. by an earlier install of an
        # edited version) is never reused as "unchanged"
        self.stamps = {k.upper(): tuple(v) for k, v in (stamps or {}).items() if v}
        self._fp = {"BODY": fingerprint(body), "PREVIEW": fingerprint(preview)}
        for name, img in self.wheels.items():
            self._fp[name] = fingerprint(img)

    @classmethod
    def from_meta(cls, meta: dict, body: Image.Image, preview: Optional[Image.Image],
                  body_mask: Optional[Image.Image] = None) -> Optional["LoadedLivery"]:
        src = (meta or {}).get("source")
        if not src:
            return None
        return cls(src["car"], src["livery_id"], src.get("paths", {}), body, preview, meta.get("extra_images"),
                   src.get("stamps"), body_mask=body_mask, stock=src.get("stock", False),
                   raw_textures=src.get("raw_textures"))

    def _same(self, name: str, original: Optional[Image.Image], current: Optional[Image.Image]) -> bool:
        if original is None or current is None:
            return False
        if current.size != original.size:
            return False
        # identity alone isn't trusted - an image edited in place is still the same object
        return fingerprint(current) == self._fp.get(name)

    def is_same_slot(self, car: str, livery_id: int) -> bool:
        return not self.stock and (car or "").lower() == self.car.lower() and int(livery_id) == self.livery_id

    def plan(
        self,
        car: str,
        livery_id: int,
        body: Image.Image,
        body_root: Optional[Image.Image],
        preview: Optional[Image.Image],
        wheels: Dict[str, Image.Image],
        gloss_changed: bool,
        reusable_folder: Optional[str] = None,
        current_stamp: Optional[Callable[[str], Optional[Tuple]]] = None,
    ) -> dict:
        """
        Returns {"kwargs": extra LiveryInstaller.install_livery kwargs, "summary": one line for the user,
                 "kept": [...], "rebuilt": [...], "removed": [...], "in_place": bool}.
        current_stamp: rel path -> (size, mtime) now; used to check a file is still the one that was loaded.
        body_root: the image the current version's line started from (LiveryRevision.root) - the current body
                   only "descends" from the loaded livery if that's the loaded image (a fresh AI generation starts
                   its own line, so it doesn't get the loaded livery's gloss / chrome mask).
        """
        kwargs: dict = {}
        kept: List[str] = []
        removed: List[str] = []
        from_loaded = body_root is self.body
        in_place = self.is_same_slot(car, livery_id)

        if from_loaded and not gloss_changed and (car or "").lower() == self.car.lower():
            kwargs["body_alpha"] = self.body_mask  # keep the original gloss / matte / chrome mask
        if self.stock:
            raw = self.raw_textures if from_loaded and (car or "").lower() == self.car.lower() else {}
            if raw:
                kwargs["raw_textures"] = dict(raw)
            # chrome maps left in the slot by another livery don't belong to this one
            kwargs["remove_textures"] = [n for n in ("SPEC", "FRESNEL") if n not in raw]

        def on_disk(name: str) -> bool:
            if name not in self.paths:
                return False
            if current_stamp is None or name not in self.stamps:
                return True
            return tuple(current_stamp(self.paths[name]) or ()) == self.stamps[name]

        if in_place:
            if from_loaded and not gloss_changed and self._same("BODY", self.body, body) and on_disk("BODY"):
                kept.append("BODY")
            if self._same("PREVIEW", self.preview, preview) and on_disk("PREVIEW"):
                kept.append("PREVIEW")
            for name, original in self.wheels.items():
                if name not in wheels:
                    removed.append(name)
                elif self._same(name, original, wheels[name]) and on_disk(name):
                    kept.append(name)
            kwargs["keep_existing"] = {n: self.paths[n] for n in kept}
            if removed:
                kwargs["remove_textures"] = removed
            if reusable_folder:
                kwargs["skin_folder"] = reusable_folder

        rebuilt = [n for n in ["BODY", "PREVIEW", *wheels] if n not in kept]
        if in_place:
            parts = [f"Updating #{self.livery_id} in place"]
            if kept:
                parts.append(f"keeping {_label(kept)} as-is")
            parts.append(f"rebuilding {_label(rebuilt)}" if rebuilt else "nothing to rebuild")
            if removed:
                parts.append(f"removing custom {_label(removed)}")
            summary = " - ".join([parts[0], ", ".join(parts[1:])])
        elif self.stock:
            summary = f"Installing as a new livery (made from the stock AMS2 livery #{self.livery_id})"
        else:
            summary = (f"Installing as a copy (loaded from {self.car} #{self.livery_id}) - "
                       f"all files are built fresh; the original stays untouched")
        if "BODY" in rebuilt:
            summary += ("; original gloss mask kept" if "body_alpha" in kwargs
                        else "; Gloss level applied to the body")
        return {"kwargs": kwargs, "summary": summary, "kept": kept, "rebuilt": rebuilt,
                "removed": removed, "in_place": in_place}
