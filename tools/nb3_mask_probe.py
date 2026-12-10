"""
Live probe for Nano Banana 3 mask editing (base_image + mask annotations).
Run from the project root:  python tools/nb3_mask_probe.py <base.png> [out_dir]
Uses the API key from the app's config. Makes 4 image requests at 1K.

  M1  one area                                     - does a mask edit work, does the rest stay put?
  M2  three areas in ONE mask, told apart by words - do all three changes come back in one turn?
  M3  same, plus a numbered guide copy (areas 1-3) - can notes say "area 1 / 2 / 3"?
  M4  a new mask in a chained turn (previous_interaction_id from M1)
"""
import base64
import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont  # noqa: E402
from google import genai  # noqa: E402

from src.core.config import config  # noqa: E402

MODEL = "gemini-nano-banana-3"
BASE = Image.open(sys.argv[1]).convert("RGB")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "nb3_mask_out")
OUT.mkdir(parents=True, exist_ok=True)
W, H = BASE.size
client = genai.Client(api_key=config.api_key, http_options={"api_version": "v1beta", "timeout": 300_000})

# Areas on a 1024 canvas (scaled to the base): A top-left, B the race number, C bottom-right
s = W / 1024
AREAS = {
    "A": ("ellipse", [int(v * s) for v in (40, 40, 260, 260)]),
    "B": ("rect", [int(v * s) for v in (260, 370, 770, 620)]),
    "C": ("ellipse", [int(v * s) for v in (740, 740, 990, 990)]),
}


def mask_of(*names):
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    for n in names:
        kind, box = AREAS[n]
        (d.ellipse if kind == "ellipse" else d.rectangle)(box, fill=255)
    return m


def png(img):
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


def block(img, ref=None):
    blk = {"type": "image", "mime_type": "image/png", "data": png(img)}
    if ref:
        blk["annotations"] = [{"type": "image_metadata", "reference_type": ref}]
    return blk


def numbered_guide(names):
    g = BASE.copy()
    d = ImageDraw.Draw(g)
    try:
        font = ImageFont.truetype("arialbd.ttf", int(70 * s))
    except OSError:
        font = ImageFont.load_default()
    for i, n in enumerate(names, 1):
        kind, box = AREAS[n]
        (d.ellipse if kind == "ellipse" else d.rectangle)(box, outline=(255, 0, 255), width=max(4, int(8 * s)))
        d.text((box[0] + 10 * s, box[1] + 5 * s), str(i), fill=(255, 0, 255), font=font,
               stroke_width=int(4 * s), stroke_fill=(0, 0, 0))
    return g


def first_image(inter):
    for step in inter.steps or []:
        if getattr(step, "type", None) == "model_output":
            for c in step.content or []:
                if getattr(c, "type", None) == "image" and c.data:
                    raw = base64.b64decode(c.data) if isinstance(c.data, str) else bytes(c.data)
                    return Image.open(io.BytesIO(raw)).convert("RGB")
    return None


def measure(result, mask, names, before=BASE):
    if result.size != before.size:
        print(f"    result is {result.size}, base {before.size} - resized for measuring")
        result = result.resize(before.size, Image.Resampling.LANCZOS)
    diff = np.asarray(ImageChops.difference(result, before).convert("L"), dtype=np.float32)
    grown = np.asarray(mask.filter(ImageFilter.MaxFilter(17))) > 0  # 8 px margin round the mask
    out = diff[~grown]
    parts = [f"outside: mean {out.mean():.1f}, {(out > 24).mean():.2%} px changed >24"]
    for n in names:
        inside = np.asarray(mask_of(n)) > 0
        parts.append(f"{n}: mean {diff[inside].mean():.1f}, {(diff[inside] > 24).mean():.0%} changed")
    return result, " | ".join(parts)


def show(result, mask, name):
    outline = mask.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(5))
    a = BASE.copy()
    b = result.copy()
    for im in (a, b):
        im.paste((0, 255, 255), (0, 0), outline)
    pair = Image.new("RGB", (W * 2 + 10, H), (40, 40, 40))
    pair.paste(a, (0, 0))
    pair.paste(b, (W + 10, 0))
    pair.resize((pair.width // 2, pair.height // 2)).save(OUT / f"{name}_pair.png")
    result.save(OUT / f"{name}.png")


def run(name, inputs, names, mask, prev=None, before=None):
    kw = dict(model=MODEL, input=inputs,
              response_format={"type": "image", "mime_type": "image/png", "image_size": "1K"},
              generation_config={"thinking_level": "high"})
    if prev:
        kw["previous_interaction_id"] = prev
    t0 = time.time()
    try:
        inter = client.interactions.create(**kw)
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {str(e)[:400]}", flush=True)
        return None
    img = first_image(inter)
    if img is None:
        print(f"[FAIL] {name}: no image (status {inter.status}, text {inter.output_text!r:.200})", flush=True)
        return None
    img, stats = measure(img, mask, names, before if before is not None else BASE)
    show(img, mask, name)
    print(f"[OK ] {name} in {time.time() - t0:.0f}s, {img.size}: {stats}", flush=True)
    return inter


BASE.save(OUT / "base.png")

m1 = mask_of("B")
r1 = run("M1_one_area", [block(BASE, "base_image"), block(m1, "mask"),
                          {"type": "text", "text": "Change the race number to 44, same font, colours and outline."}],
         ["B"], m1)

m3 = mask_of("A", "B", "C")
run("M2_three_areas_words", [block(BASE, "base_image"), block(m3, "mask"), {"type": "text", "text": (
    "Three changes, one in each white area of the mask:\n"
    "- top-left area: add a small white five-point star\n"
    "- middle area (the race number): change the number to 44, same style\n"
    "- bottom-right area: add the word VOLTA in bold yellow letters")}], ["A", "B", "C"], m3)

run("M3_three_areas_numbered", [block(BASE, "base_image"), block(m3, "mask"), block(numbered_guide("ABC")),
                                {"type": "text", "text": (
    "The extra image shows the edit areas numbered 1-3 (magenta outlines and numbers are guides only - never "
    "paint them).\n"
    "Area 1: add a small white five-point star\n"
    "Area 2: change the race number to 44, same style\n"
    "Area 3: add the word VOLTA in bold yellow letters")}], ["A", "B", "C"], m3)

if r1 is not None:
    m4 = mask_of("A")
    r1_img = first_image(r1)
    run("M4_chained_new_mask", [block(r1_img, "base_image"), block(m4, "mask"),
                                {"type": "text", "text": "Add a small white five-point star here."}],
        ["A"], m4, prev=r1.id, before=r1_img)

print(f"Images in {OUT.resolve()}")
