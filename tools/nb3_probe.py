"""
Live probe for Nano Banana 3 (gemini-nano-banana-3) - settles the points Google's docs disagree on.
Run from the project root:  python tools/nb3_probe.py [out_dir]
Uses the API key from the app's config. Makes ~8 small image requests on your key.
"""
import base64
import io
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw  # noqa: E402
from google import genai  # noqa: E402
from google.genai import types  # noqa: E402

from src.core.config import config  # noqa: E402

MODEL = "gemini-nano-banana-3"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "nb3_probe_out")
OUT.mkdir(parents=True, exist_ok=True)
results = []


def log(name, ok, detail=""):
    results.append((name, ok, detail))
    print(f"[{'OK ' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def decode(content):
    """ImageContent -> PIL image."""
    data = content.data
    raw = base64.b64decode(data) if isinstance(data, str) else bytes(data)
    return Image.open(io.BytesIO(raw))


def images_of(interaction):
    """Every non-thought output image, in order, plus a summary of step types."""
    imgs, kinds = [], []
    for step in interaction.steps or []:
        st = getattr(step, "type", type(step).__name__)
        kinds.append(st)
        if st != "model_output":
            continue
        for c in getattr(step, "content", None) or []:
            if getattr(c, "type", None) == "image" and getattr(c, "data", None):
                imgs.append(decode(c))
    if not imgs and interaction.output_image is not None and interaction.output_image.data:
        imgs.append(decode(interaction.output_image))
    return imgs, kinds


def describe(img):
    a = ""
    if img.mode in ("RGBA", "LA", "P"):
        alpha = img.convert("RGBA").getchannel("A")
        lo, hi = alpha.getextrema()
        clear = sum(alpha.histogram()[:8]) / (img.width * img.height)
        a = f", alpha {lo}-{hi}, {clear:.0%} transparent"
    return f"{img.size[0]}x{img.size[1]} {img.mode}{a}"


def test_pattern():
    """A fake UV sheet: grey panels on black, a red stripe across one panel."""
    im = Image.new("RGB", (1024, 1024), (0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([60, 60, 960, 420], fill=(200, 200, 200))
    d.rectangle([60, 520, 470, 960], fill=(200, 200, 200))
    d.rectangle([560, 520, 960, 960], fill=(200, 200, 200))
    d.rectangle([60, 200, 960, 280], fill=(210, 30, 30))
    return im


def run(name, fn):
    t0 = time.time()
    try:
        out = fn()
        return out, time.time() - t0
    except Exception as e:
        log(name, False, f"{type(e).__name__}: {str(e)[:300]}")
        traceback.print_exc(limit=1)
        return None, time.time() - t0


key = config.api_key
if not key:
    sys.exit("No API key in the app config.")
# PNG / transparent output is v1beta-only (v1 answers 400 "image/png ... available in v1beta")
client = genai.Client(api_key=key, http_options={"api_version": "v1beta", "timeout": 300_000})
client_v1 = genai.Client(api_key=key, http_options={"timeout": 300_000})

# 1. Plain generation through the Interactions API
first = None
r, dt = run("1 interactions text->image", lambda: client.interactions.create(
    model=MODEL,
    input="A flat 2D racing livery design swatch: dark blue base with an orange chevron and the number 27.",
    response_format={"type": "image", "mime_type": "image/png", "aspect_ratio": "1:1", "image_size": "1K"},
    generation_config={"thinking_level": "medium"},
))
if r is not None:
    imgs, kinds = images_of(r)
    if imgs:
        first = r
        imgs[-1].save(OUT / "1_generate.png")
        log("1 interactions text->image", True, f"{describe(imgs[-1])} in {dt:.0f}s, id={r.id}, steps={kinds}, usage={r.usage}")
    else:
        log("1 interactions text->image", False, f"no image; status={r.status} steps={kinds} text={r.output_text!r:.200}")

# 2. Old generate_content path still works?
r, dt = run("2 generate_content", lambda: client_v1.models.generate_content(
    model=MODEL, contents=["A red racing helmet, flat icon."],
    config=types.GenerateContentConfig(response_modalities=["IMAGE"],
                                       image_config=types.ImageConfig(aspect_ratio="1:1", image_size="1K")),
))
if r is not None:
    got = [p for c in (r.candidates or []) for p in (c.content.parts or []) if getattr(p, "inline_data", None)]
    log("2 generate_content", bool(got), f"{len(got)} image part(s) in {dt:.0f}s")

# 3. Multi-turn: edit the first image by id only
if first is not None:
    r, dt = run("3 multi-turn by id", lambda: client.interactions.create(
        model=MODEL, previous_interaction_id=first.id,
        input="Change only the chevron colour to lime green. Keep everything else identical.",
        response_format={"type": "image", "mime_type": "image/png", "aspect_ratio": "1:1", "image_size": "1K"},
    ))
    if r is not None:
        imgs, kinds = images_of(r)
        if imgs:
            imgs[-1].save(OUT / "3_multiturn.png")
        log("3 multi-turn by id", bool(imgs), f"{describe(imgs[-1]) if imgs else 'no image'} in {dt:.0f}s, steps={kinds}")

# 4. Image input + system instruction + new image in a chained turn (how refinement would work)
base = test_pattern()
base.save(OUT / "4_input.png")
sysmsg = "You repaint flat 2D UV texture sheets. Keep every panel shape and position exactly. Never render 3D."
chain4 = None
r, dt = run("4 edit uploaded sheet", lambda: client.interactions.create(
    model=MODEL, system_instruction=sysmsg,
    input=[{"type": "image", "mime_type": "image/png", "data": png_bytes(base)},
           {"type": "text", "text": "Paint the grey panels as a white livery and keep the red stripe."}],
    response_format={"type": "image", "mime_type": "image/png", "aspect_ratio": "1:1", "image_size": "1K"},
    generation_config={"thinking_level": "high"},
))
if r is not None:
    imgs, kinds = images_of(r)
    if imgs:
        chain4 = r
        imgs[-1].save(OUT / "4_edit.png")
    log("4 edit uploaded sheet", bool(imgs), f"{describe(imgs[-1]) if imgs else 'no image'} in {dt:.0f}s")

if chain4 is not None:
    markup = Image.open(OUT / "4_edit.png").convert("RGB")
    d = ImageDraw.Draw(markup)
    d.ellipse([600, 560, 920, 920], outline=(0, 255, 255), width=12)
    r, dt = run("4b chained turn with markup image", lambda: client.interactions.create(
        model=MODEL, previous_interaction_id=chain4.id, system_instruction=sysmsg,
        input=[{"type": "image", "mime_type": "image/png", "data": png_bytes(markup)},
               {"type": "text", "text": "Copy of your last sheet with my markup: put a big black number 7 inside "
                                        "the cyan circle. Remove the markup. Change nothing else."}],
        response_format={"type": "image", "mime_type": "image/png", "aspect_ratio": "1:1", "image_size": "1K"},
    ))
    if r is not None:
        imgs, kinds = images_of(r)
        if imgs:
            imgs[-1].save(OUT / "4b_chained_markup.png")
        log("4b chained turn with markup image", bool(imgs), f"{describe(imgs[-1]) if imgs else 'no image'} in {dt:.0f}s")

# 5. Transparent sticker: default API version, then v1beta
for label, cl in (("5 transparent (v1beta)", client),):
    r, dt = run(label, lambda cl=cl: cl.interactions.create(
        model=MODEL,
        input="A race sponsor decal: the word 'VOLTA' in bold italic white letters with a yellow lightning bolt.",
        response_format={"type": "image", "background": "transparent", "mime_type": "image/png",
                         "aspect_ratio": "1:1", "image_size": "1K"},
    ))
    if r is not None:
        imgs, kinds = images_of(r)
        if imgs:
            imgs[-1].save(OUT / f"{label[:2]}_sticker.png")
        log(label, bool(imgs), f"{describe(imgs[-1]) if imgs else 'no image'} in {dt:.0f}s")

# 6. Search grounding + high thinking accepted
r, dt = run("6 google search tool", lambda: client.interactions.create(
    model=MODEL, input="The current Gulf Oil racing logo as a flat decal.",
    tools=[{"type": "google_search", "search_types": ["web_search", "image_search"]}],
    response_format={"type": "image", "mime_type": "image/png", "aspect_ratio": "1:1", "image_size": "1K"},
    generation_config={"thinking_level": "high"},
))
if r is not None:
    imgs, kinds = images_of(r)
    if imgs:
        imgs[-1].save(OUT / "6_search.png")
    log("6 google search tool", bool(imgs), f"{describe(imgs[-1]) if imgs else 'no image'} in {dt:.0f}s, steps={kinds}")

# 7. 4K square output
r, dt = run("7 4K output", lambda: client.interactions.create(
    model=MODEL, input="A flat 2D carbon-fibre and teal racing livery pattern, seamless, no 3D.",
    response_format={"type": "image", "mime_type": "image/png", "aspect_ratio": "1:1", "image_size": "4K"},
))
if r is not None:
    imgs, kinds = images_of(r)
    if imgs:
        imgs[-1].save(OUT / "7_4k.png")
    log("7 4K output", bool(imgs), f"{describe(imgs[-1]) if imgs else 'no image'} in {dt:.0f}s, usage={r.usage}")

print("\n==== SUMMARY ====")
for name, ok, detail in results:
    print(f"{'OK  ' if ok else 'FAIL'} {name}: {detail[:240]}")
print(f"Images in {OUT.resolve()}")
