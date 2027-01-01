"""
AI Generation Engine integrating Google Gemini multimodal image generation
(Nano Banana 3 by default, through the Interactions API; Nano Banana 2.1 / Gemini 3 Pro Image as fallbacks).
"""

import io
import re
import threading
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.core import livery_layers, template_fit
from src.core.ai_costs import costs
from src.core.config import config
from src.utils.constants import (AVAILABLE_AI_MODELS, DEFAULT_AI_MODEL, DEFAULT_SEARCH_TYPES, FALLBACK_AI_MODEL,
                                 INTERACTIONS_AI_MODELS)

# Thinking level for every livery / panel / refinement request (config: ai_thinking_level).
# Nano Banana 3 / 2.1 have minimal / medium (API default) / high; Gemini 3.1 Flash Image has minimal / high.
# MEDIUM since 10 Dec 2026: HIGH + search took a Nano Banana 3 livery from 42 s to 83 s with no visible gain in a
# side-by-side test. (The screenshot green-screen keeps its own HIGH - see preview_builder.)
DEFAULT_THINKING_LEVEL = "MEDIUM"
# Helmet / suit textures: one request per part (up to 7 per set), so they think as little as the model allows
# (config: ai_gear_thinking_level). The models offer MINIMAL / MEDIUM / HIGH - there is no LOW.
DEFAULT_GEAR_THINKING_LEVEL = "MINIMAL"
# Wheel rims: a simple round design on a fixed sheet - minimal thinking too (config: ai_rim_thinking_level).
DEFAULT_RIM_THINKING_LEVEL = "MINIMAL"
# A Nano Banana 3 request normally answers in 30-90 s; no answer in this long = stalled (sent once more).
DEFAULT_TIMEOUT_SECONDS = 180
# Paint + stickers as two images takes longer (Google: allow 300 s or more); giving up early would pay for it twice.
LAYERS_TIMEOUT_SECONDS = 420


# ----------------------------------------------------------------------------------------------
# Prompt rules
#
# Image models follow a SHORT prompt far better than a long one. Earlier versions sent ~2,700 words (every rule
# repeated 3-5 times, plus step-by-step "plan silently / self-check" instructions an image model can't carry out)
# and the user's actual design brief - often a single line - got lost in it. Rules of thumb for editing these:
#   * say each rule ONCE (they live in the system instruction; the user prompt carries the brief + car facts)
#   * keep the design brief first and in charge
#   * no style examples in the rules (an old "realistic flames" example put flames on every livery)
#   * don't ask for things the app already does in code (aligning/clipping to the template, upright pass)
# The section names (GEOMETRY LOCK, ARTWORK ORIENTATION (, ...) are also used to avoid appending a rule twice.
# ----------------------------------------------------------------------------------------------

LAYOUT_LOCK_RULES = (
    "GEOMETRY LOCK: keep Image 1's framing exactly - every panel stays the same size, position and outline; no "
    "added border, zoom, crop, rotation or mirroring. Paint inside the light-grey panels only and leave the dark "
    "background as it is."
)

# How to read the high-contrast layout map template_fit.prepare_for_ai() sends as Image 1.
TEMPLATE_MAP_RULES = (
    "HOW TO READ IMAGE 1: the light-grey shapes are the car's body panels, unwrapped flat. The dark area around them "
    "is empty background. The thin grey lines and triangles inside the panels are the 3D mesh - a guide to how the "
    "surface curves, never part of the paint (see NO WIREFRAME LINES). Black placeholder digits mark where the race number goes. Paint each panel "
    "right up to its edge - no border, outline or dark line around or between panels."
)

# Openings (light housings, vents, filler caps...) must stay open so the real geometry behind them shows in game.
OPEN_HOLES_RULES = (
    "OPEN HOLES / CUT-OUTS: small closed shapes inside a panel with no mesh lines running through them (light "
    "housings, vents, intakes, filler caps, handles) are openings. Paint up to their edge and leave them unpainted."
)

# Models copy the template's triangle mesh into the paint as thin lines over the artwork (seen with Nano Banana 3,
# Dec 2026). Stated as its own rule - generation, refinement, area edits and the upright pass all get it.
NO_MESH_RULES = (
    "NO WIREFRAME LINES: the thin grey lines and triangles inside the template's panels are the 3D model's mesh, a "
    "guide only. The returned texture must not contain them anywhere: no thin lines, triangle edges, grid or "
    "wireframe pattern following the mesh, in any colour, over any paint. Every panel is clean, solid artwork like a "
    "real car's wrap - the game shows the car's shape by itself. If the sheet you are given already has such lines "
    "in it, remove them and paint the artwork cleanly through where they were."
)

# Real liveries are mirrored left/right unless the brief deliberately says otherwise.
SYMMETRY_RULES = (
    "LEFT/RIGHT SYMMETRY (default): the car's left and right sides carry the same design in matching places, and "
    "the nose, bonnet and tail are symmetrical about the centreline - unless the design instructions explicitly ask "
    "for something asymmetric. Mirror the design, never the lettering: text reads normally on both sides."
)

# UV islands are unwrapped in arbitrary directions. The app reads the exact rotation of each placeholder number from
# the PSD (see template_fit.describe_layout) and re-paints rotated panels upright in a second pass, so this rule
# only has to state the principle.
ORIENTATION_RULES = (
    "ARTWORK ORIENTATION (upright on the car, not on the sheet): panels are unwrapped in different directions, so a "
    "side panel can lie sideways or upside-down on the sheet. Every number, word and logo must be upright on the car "
    "part it sits on - the placeholder digits show which way is up on their panel. Text is never mirrored. Stripes "
    "run along the length of the car so they line up across panel seams."
)

# The texture is lit by the game engine, so scene lighting must not be baked in - but that must not flatten the
# artwork, and it must not push a style either (clean liveries stay clean, busy ones stay busy).
FLAT_COLOUR_RULES = (
    "NO BAKED LIGHTING: this is a flat colour texture - the game adds lighting, gloss, reflections and shadows. Don't "
    "paint highlights, environment reflections, clear-coat shine, bodywork shadows or edge darkening, and ignore them "
    "in reference photos. The artwork itself can be as clean or as detailed as the brief calls for: gradients, "
    "outlines and drop shadows that are part of the design are fine. Do not simplify a detailed reference into flat "
    "cartoon shapes, and do not add clutter to a clean design."
)

RULES = (LAYOUT_LOCK_RULES, NO_MESH_RULES, ORIENTATION_RULES, OPEN_HOLES_RULES, SYMMETRY_RULES, FLAT_COLOUR_RULES)
_RULE_MARKERS = ("GEOMETRY LOCK", "NO WIREFRAME LINES", "ARTWORK ORIENTATION (", "OPEN HOLES / CUT-OUTS",
                 "LEFT/RIGHT SYMMETRY (", "NO BAKED LIGHTING")


def missing_rules(*texts: str) -> list:
    """The RULES not already present in any of `texts` (so custom prompts never get a rule twice)."""
    joined = "\n".join(t or "" for t in texts)
    return [rule for rule, marker in zip(RULES, _RULE_MARKERS) if marker not in joined]


def template_block(prep, image_no: int = 1) -> str:
    """Map-reading rules + the measured panel/marker list for a prepared template."""
    text = TEMPLATE_MAP_RULES
    if prep is not None and (getattr(prep, "notes_text", "") or ""):
        text += (" Magenta UP arrows and yellow note boxes on Image 1 are guide marks from the user, explained "
                 "below - read them and follow them, but never paint them or their text into the livery.")
    if prep is not None and prep.layout_text:
        text += "\n\n" + prep.layout_text
    if image_no != 1:
        text = text.replace("IMAGE 1", f"IMAGE {image_no}").replace("Image 1", f"Image {image_no}")
    return text


class AIEngine:
    """Manages AI-driven livery texture generation with multimodal input."""

    # Longest side of a livery sheet sent to the model (the model works at 1K-2K; answers can still be 4K)
    UPLOAD_MAX = 2048
    _CLIENT_LOCK = threading.Lock()

    def __init__(self, api_key: Optional[str] = None):
        self._api_key = api_key or config.api_key
        # Nano Banana 3 interaction that made the last image (None for older models). Store it with the version it
        # produced and pass it back to refine_livery(previous_interaction_id=...) to continue that conversation.
        self.last_interaction_id: Optional[str] = None

    def set_api_key(self, key: str) -> None:
        self._api_key = key.strip()
        config.api_key = self._api_key

    def is_configured(self) -> bool:
        return bool(self._api_key and len(self._api_key.strip()) > 5)

    @staticmethod
    def build_default_system_instruction() -> str:
        """Who the model is, what it returns, and the five rules - each stated once."""
        return (
            "You are a professional race livery designer painting a car texture for the sim racing game "
            "Automobilista 2.\n"
            "You are given the car's flat UV layout (Image 1) and possibly reference images. Return Image 1 with the "
            "livery painted onto its panels: a flat 2D texture sheet, never a 3D render or photo of a car.\n\n"
            "The design brief comes first. Be creative within it and make the result look like a real, professionally "
            "designed race car livery. Use the reference images for colours, graphics, logos and style - not for "
            "shapes or camera angle.\n\n"
            + "\n".join(f"- {rule}" for rule in RULES)
        )

    @staticmethod
    def build_default_user_prompt(
        car_name: str = "",
        template_name: str = "",
        user_guidance: str = "",
        reference_roles: Optional[List[str]] = None,
        finish: str = "",
    ) -> str:
        """Brief first, then which image is which. The rules live in the system instruction; the car-specific
        template notes are added by generate_livery() (they need the prepared template)."""
        # NOTE: `finish` (gloss/matte) is deliberately NOT sent to the AI. It is applied in game via the texture's
        # alpha channel; mentioning "matte"/"gloss" makes the model paint a lit, textured surface.
        refs = list(reference_roles or [])
        parts = ["TASK: Paint a race livery onto this car's UV layout (Image 1).", ""]

        parts.append("--- DESIGN & STYLING INSTRUCTIONS ---")
        if user_guidance and user_guidance.strip():
            parts.append(user_guidance.strip())
        elif refs:
            parts.append("Recreate the livery shown in the reference image(s) on this car: same colours, graphics, "
                         "number and sponsors, placed where they sit on the reference car.")
        else:
            parts.append("Design an original, professional-looking race livery.")
        parts.append("")

        parts.append("--- INPUT ASSETS ---")
        car = f" ({car_name})" if car_name else ""
        parts.append(f"- Image 1: the UV layout of this car{car} - the canvas to paint on.")
        for i, role in enumerate(refs, start=2):
            parts.append(f"- Image {i}: reference [{role}] - colours, graphics and style only.")
        return "\n".join(parts)

    def generate_livery(
        self,
        wireframe: Optional[Image.Image],
        references: List[Tuple[Image.Image, str]],
        prompt: str = "",
        system_instruction: Optional[str] = None,
        target_resolution: int = 4096,
        model_name: Optional[str] = None,
    ) -> Image.Image:
        """
        Generates a 2D livery texture map matching the UV wireframe guide
        using Gemini image generation (Nano Banana 3 by default).
        Returns a 4K (4096 x 4096) RGBA PIL Image; self.last_interaction_id is the request to continue from.
        """
        contents, effective_system_instruction, aspect, post, effective_prompt = self._livery_request(
            wireframe, references, prompt, system_instruction, target_resolution)
        result = self._run_image_request(
            contents, effective_system_instruction, target_resolution, model_name, label="livery",
            aspect_ratio=aspect, postprocess=post,
        )
        self.last_notes = []
        livery_interaction = self.last_interaction_id
        if wireframe is not None and config.get("orientation_pass", True):
            result = self.fix_rotated_panels(result, wireframe, references,
                                             self._design_brief(prompt or effective_prompt), model_name)
        # the panel passes are separate requests: refinements continue the main livery's conversation
        self.last_interaction_id = livery_interaction
        return result

    def generate_livery_layers(
        self,
        wireframe: Optional[Image.Image],
        references: List[Tuple[Image.Image, str]],
        finish: str,
        prompt: str = "",
        system_instruction: Optional[str] = None,
        target_resolution: int = 4096,
        model_name: Optional[str] = None,
        sizes: Tuple = ("4K", "2K", None),
    ) -> "livery_layers.LiveryLayers":
        """
        The same request as generate_livery(), but the paint and the stickers come back as two sheets (see
        livery_layers). finish: "Chrome" / "Metallic" / "Matte" - the finish the app will put on the paint.
        Every returned sheet is billed as an image. The upright-panel pass is not run: it repaints a flat picture.
        """
        contents, system, aspect, post, _ = self._livery_request(
            wireframe, references, prompt, system_instruction, target_resolution)
        contents[-1] += "\n\n" + livery_layers.layer_rules(finish)
        self.last_notes = []
        images = self._run_image_request(
            contents, system, target_resolution, model_name, sizes=sizes, label="livery layers", aspect_ratio=aspect,
            postprocess=post, models=self._layer_models(model_name), thinking_level="HIGH", layers=True)
        return livery_layers.sort_layers(images, finish)

    def _layer_models(self, model_name: Optional[str] = None) -> List[str]:
        models = [m for m in self._models_to_try(model_name) if m in INTERACTIONS_AI_MODELS]
        if not models:
            raise RuntimeError("Paint and stickers as separate layers need Nano Banana 3 (gemini-nano-banana-3). "
                               "Pick it in Settings, or set Paint finish to Gloss.")
        return models

    def _livery_request(self, wireframe, references, prompt, system_instruction, target_resolution):
        """(contents, system instruction, aspect ratio, postprocess, prompt) of a new-livery request."""
        if not self.is_configured():
            raise ValueError(
                "Gemini API key is not configured. Please enter your Google AI Studio API key in Settings."
            )

        effective_system_instruction = (
            system_instruction.strip()
            if system_instruction and system_instruction.strip()
            else self.build_default_system_instruction()
        )

        effective_prompt = prompt.strip() if prompt and prompt.strip() else (
            self.build_default_user_prompt(
                reference_roles=[role for _, role in references]
            )
        )

        # Build contents array with images followed by the full specification prompt
        contents = []

        # 1. Add Wireframe as Image 1 (primary structural canvas).
        #    Flattened onto white (transparent templates used to arrive as a solid black square) and padded to
        #    an aspect ratio the model supports so nothing gets stretched.
        prep = None
        aspect = "1:1"
        if wireframe is not None:
            prep = template_fit.prepare_for_ai(wireframe)
            aspect = prep.aspect_ratio
            contents.append(prep.image)

        # 2. Add Reference Images
        for ref_img, _ in references:
            img_copy = ref_img.copy()
            if img_copy.mode != "RGB":
                img_copy = img_copy.convert("RGB")
            if max(img_copy.size) > 1536:
                img_copy.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
            contents.append(img_copy)

        # 3. Add User Prompt (+ the car-specific template notes, and any rule a custom prompt dropped)
        if wireframe is not None and "HOW TO READ IMAGE 1" not in effective_prompt:
            effective_prompt += "\n\n" + template_block(prep)
        elif prep is not None and prep.notes_text and prep.notes_text.split("\n", 1)[0] not in effective_prompt:
            effective_prompt += "\n\n" + prep.notes_text   # a custom prompt with its own map rules: still add the notes
        extra = missing_rules(effective_system_instruction, effective_prompt)
        if wireframe is None:
            extra = [r for r in extra if r not in (LAYOUT_LOCK_RULES, NO_MESH_RULES, ORIENTATION_RULES, OPEN_HOLES_RULES)]
        if extra:
            effective_prompt += "\n\n" + "\n".join(extra)
        contents.append(effective_prompt)

        post = None
        if prep is not None:
            out_size = template_fit.sheet_size(prep.original_size, target_resolution)  # short side = game res
            post = lambda img: template_fit.restore_geometry(img.convert("RGBA"), prep, out_size)  # noqa: E731

        return contents, effective_system_instruction, aspect, post, effective_prompt

    # ------------------------------------------------------------------
    # Orientation pass: panels the template says are stored rotated
    # ------------------------------------------------------------------

    @staticmethod
    def _design_brief(prompt: str) -> str:
        """The user's design text (without the sheet-level layout/orientation rules)."""
        m = re.search(r"--- DESIGN & STYLING INSTRUCTIONS ---\s*(.*?)(?:\n--- |\Z)", prompt or "", re.S)
        text = m.group(1) if m else (prompt or "")
        for marker in ("HOW TO READ IMAGE", "GEOMETRY LOCK", "ARTWORK ORIENTATION (", "OPEN HOLES / CUT-OUTS",
                       "LEFT/RIGHT SYMMETRY (", "NO BAKED LIGHTING"):
            i = text.find(marker)
            if i > 0:
                text = text[:i]
        return text.strip()[:3000]

    @staticmethod
    def build_panel_system_instruction() -> str:
        return (
            "You are a professional race livery designer for the sim racing game Automobilista 2. You repaint ONE flat "
            "panel cut out of a car's texture sheet. The panel is shown the right way up. Output a flat 2D texture of "
            "that panel only - never a 3D car or a scene."
        )

    @staticmethod
    def build_panel_prompt(brief: str, has_marker: bool, n_refs: int) -> str:
        lines = [
            "TASK: Repaint this one livery panel so its number, text and logos are the right way up.",
            "",
            "- Image 1: the panel's outline (light grey = the panel, dark = background), already turned the right "
            "way up.",
            "- Image 2: the panel's current paint, same framing. Its text and numbers may be upside-down, sideways or "
            "mirrored.",
        ]
        if n_refs:
            lines.append(f"- Images 3-{2 + n_refs}: the design references (colours, logos, style).")
        if brief:
            lines += ["", "DESIGN BRIEF:", brief]
        lines += [
            "",
            "Keep the same design as Image 2 - colours, graphics, race number, names and sponsors - but paint every "
            "word, number and logo upright and reading left-to-right. Never mirror text.",
        ]
        if has_marker:
            lines.append("The black placeholder digits in Image 1 show where the race number goes: paint it there, "
                         "upright, about the same size.")
        lines += [
            "Paint only inside the light-grey panel, edge to edge; everything outside stays the dark background. "
            "Keep Image 1's framing exactly (no zoom, shift, border, crop or rotation). Openings inside the panel stay "
            "unpainted, as in Image 2.",
            "",
            NO_MESH_RULES,
            FLAT_COLOUR_RULES,
        ]
        return "\n".join(lines)

    def fix_rotated_panels(self, livery: Image.Image, wireframe: Image.Image,
                           references: List[Tuple[Image.Image, str]], brief: str = "",
                           model_name: Optional[str] = None) -> Image.Image:
        """
        Image models paint upright text reliably but struggle to paint it upside-down or sideways. For every panel
        whose placeholder text (read from the PSD) is rotated - or that carries a turned "this way up" arrow from the
        Template Notes tab - cut the panel out, turn it upright, let the model repaint it upright, turn it back and
        paste it in. One extra request per rotated panel. On a panel with an arrow, the arrow wins (an arrow
        pointing up the sheet means the panel needs no extra pass).
        """
        self.last_notes = getattr(self, "last_notes", [])
        analysis = template_fit.analyse_template(wireframe)
        todo = analysis.rotated_panels() if analysis is not None else []
        if analysis is not None:
            from src.core import template_notes

            user = template_notes.arrow_panel_rotations(template_notes.load_notes(wireframe), analysis)
            todo = [t for t in todo if t[0] not in user] + [(i, r, None) for i, r in user.items() if r]
        if not todo:
            return livery
        base = livery.convert("RGBA")
        base = template_fit.align(base, wireframe, report=template_fit.FitReport())  # masks must line up
        for idx, rot, _marker in todo:
            try:
                base = self._repaint_panel_upright(base, wireframe, analysis, idx, rot, references, brief, model_name)
                self.last_notes.append(f"P{idx + 1} repainted upright (stored {rot}\u00b0 rotated)")
            except Exception as e:  # keep the main result if a panel pass fails
                print(f"[AIEngine] orientation pass P{idx + 1} failed: {e}")
                self.last_notes.append(f"P{idx + 1} orientation pass failed: {str(e)[:80]}")
        return base

    def _repaint_panel_upright(self, base: Image.Image, wireframe: Image.Image, analysis, idx: int, rot: int,
                               references, brief: str, model_name: Optional[str]) -> Image.Image:
        W, H = base.size
        mask = Image.fromarray(analysis.panel_mask(idx).astype(np.uint8) * 255).resize((W, H), Image.Resampling.NEAREST)
        l, t, r, b = analysis.panels[idx]
        pad = 0.01
        box = (max(0, int((l - pad) * W)), max(0, int((t - pad) * H)),
               min(W, int(np.ceil((r + pad) * W))), min(H, int(np.ceil((b + pad) * H))))

        guide = template_fit.render_ai_guide(wireframe, analysis, only_panel=idx)
        if guide.size != (W, H):
            guide = guide.resize((W, H), Image.Resampling.LANCZOS)
        guide_crop = guide.crop(box)
        mask_crop = mask.crop(box)
        dark = Image.new("RGB", guide_crop.size, template_fit.GUIDE_BG)
        paint_crop = Image.composite(base.crop(box).convert("RGB"), dark, mask_crop)

        # PIL rotates anticlockwise: turning by the text's clockwise angle makes the panel upright
        up_guide = guide_crop.rotate(rot, expand=True)
        up_paint = paint_crop.rotate(rot, expand=True)
        prep = template_fit.prepare_for_ai(up_guide, as_guide=False)
        paint_img = template_fit.prepare_for_ai(up_paint, as_guide=False).image

        has_marker = bool((analysis.markers_px & analysis.panel_mask(idx)).any())
        contents: list = [prep.image, paint_img]
        for ref_img, _ in references:
            rc = ref_img.convert("RGB")
            rc.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            contents.append(rc)
        panel_prompt = self.build_panel_prompt(brief, has_marker, len(references))
        contents.append(panel_prompt)

        up_size = up_guide.size
        post = lambda img: template_fit.restore_geometry(img.convert("RGBA"), prep, up_size)  # noqa: E731
        upright = self._run_image_request(
            contents, self.build_panel_system_instruction(), max(up_size), model_name,
            sizes=("2K", "1K", None), label=f"panel P{idx + 1} (upright pass)",
            aspect_ratio=prep.aspect_ratio, postprocess=post,
        )
        back = upright.rotate(-rot, expand=True)
        if back.size != guide_crop.size:
            back = back.resize(guide_crop.size, Image.Resampling.LANCZOS)
        back = template_fit.align(back, guide_crop, report=template_fit.FitReport())
        out = base.copy()
        out.paste(back.convert("RGBA"), box[:2], mask_crop)
        return out


    # ------------------------------------------------------------------
    # Shared request runner
    # ------------------------------------------------------------------

    _FATAL_ERROR_MARKERS = ("API_KEY_INVALID", "API key not valid", "PERMISSION_DENIED", "UNAUTHENTICATED", "401")

    @staticmethod
    def thinking_level() -> str:
        """Thinking level sent with every image request (config `ai_thinking_level`: HIGH / MEDIUM / MINIMAL / "")."""
        v = config.get("ai_thinking_level", DEFAULT_THINKING_LEVEL)
        return str(v).strip().upper() if v is not None else ""

    @staticmethod
    def search_types() -> List[str]:
        """Google Search grounding sent with every image request (config `ai_search_types`: "web" / "image")."""
        v = config.get("ai_search_types", DEFAULT_SEARCH_TYPES)
        if v is None:
            return []
        if isinstance(v, str):
            v = [x for x in re.split(r"[,\s]+", v) if x]
        return [t for t in (str(x).strip().lower() for x in v) if t in ("web", "image")]

    @staticmethod
    def _search_tool(types, search: List[str]):
        """types.Tool for Google Search with the requested search types, or None if nothing applies."""
        if not search:
            return None
        if hasattr(types, "SearchTypes"):
            st = types.SearchTypes(
                web_search=types.WebSearch() if "web" in search else None,
                image_search=types.ImageSearch() if "image" in search else None,
            )
            return types.Tool(google_search=types.GoogleSearch(search_types=st))
        # google-genai older than 1.67 has no search_types: plain Google Search = web search only
        print("[AIEngine] this google-genai version has no Image Search option - using web search only "
              "(pip install -U google-genai)")
        return types.Tool(google_search=types.GoogleSearch())

    @staticmethod
    def _log_grounding(response, label: str) -> None:
        """Prints what Google Search grounding was used (Google asks apps to show the search suggestions)."""
        try:
            meta = getattr(response.candidates[0], "grounding_metadata", None)
        except Exception:
            return
        if meta is None:
            return
        queries = list(getattr(meta, "web_search_queries", None) or []) + \
            list(getattr(meta, "image_search_queries", None) or [])
        if queries:
            print(f"[AIEngine] {label}: grounded with Google Search: {queries[:6]}")

    def _models_to_try(self, model_name: Optional[str]) -> List[str]:
        preferred = model_name or config.get("ai_model", DEFAULT_AI_MODEL)
        ordered = [preferred] + list(AVAILABLE_AI_MODELS) + [FALLBACK_AI_MODEL]
        seen = set()
        return [m for m in ordered if not (m in seen or seen.add(m))]

    @staticmethod
    def _part_image(part) -> Optional[Image.Image]:
        try:
            img_obj = part.as_image()
            if isinstance(img_obj, Image.Image):
                return img_obj
            if getattr(img_obj, "image_bytes", None):
                return Image.open(io.BytesIO(img_obj.image_bytes))
        except Exception:
            pass
        inline = getattr(part, "inline_data", None)
        if inline is not None and getattr(inline, "data", None):
            try:
                return Image.open(io.BytesIO(inline.data))
            except Exception:
                pass
        return None

    @staticmethod
    def _extract_image(response) -> Tuple[Optional[Image.Image], str]:
        """
        Pulls the answer image out of a Gemini response. Returns (image, text_or_reason).
        With thinking on, Gemini 3 image models can also send draft images made while thinking (parts marked
        `thought`); those are skipped - the last non-thought image is the answer.
        """
        texts = []
        final, drafts = [], []
        candidates = getattr(response, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None):
            for part in candidates[0].content.parts or []:
                is_thought = getattr(part, "thought", None) is True
                img = AIEngine._part_image(part)
                if img is not None:
                    (drafts if is_thought else final).append(img)
                    continue
                t = getattr(part, "text", None)
                if isinstance(t, str) and t.strip() and not is_thought:
                    texts.append(t.strip())
        if final:
            return final[-1], ""
        if drafts:
            print("[AIEngine] only a thinking draft image came back - using it")
            return drafts[-1], ""
        if candidates:
            reason = getattr(candidates[0], "finish_reason", None)
            if reason is not None and not texts:
                texts.append(f"finish_reason={reason}")
        feedback = getattr(response, "prompt_feedback", None)
        if feedback is not None and getattr(feedback, "block_reason", None):
            texts.append(f"blocked: {feedback.block_reason}")
        return None, " | ".join(texts)[:400]

    # ------------------------------------------------------------------
    # Interactions API (Nano Banana 3)
    # ------------------------------------------------------------------

    _interactions_client = None

    @staticmethod
    def request_timeout() -> int:
        """Seconds before a Nano Banana 3 request counts as stalled (config `ai_timeout_seconds`, default
        DEFAULT_TIMEOUT_SECONDS). A stalled request is sent once more, then given up."""
        try:
            return max(30, int(config.get("ai_timeout_seconds", DEFAULT_TIMEOUT_SECONDS)))
        except (TypeError, ValueError):
            return DEFAULT_TIMEOUT_SECONDS

    def _interactions(self):
        """v1beta client for client.interactions (PNG output is v1beta-only), with the stall timeout."""
        timeout = self.request_timeout()
        # Locked: the out-of-bounds double-check sends edits from several threads. Two threads building a client at
        # once replaced each other's, and the replaced one was closed mid-request ("client has been closed").
        with self._CLIENT_LOCK:
            if (self._interactions_client is None or getattr(self, "_interactions_key", None) != self._api_key
                    or getattr(self, "_interactions_timeout", None) != timeout):
                from google import genai

                self._interactions_client = genai.Client(
                    api_key=self._api_key, http_options={"api_version": "v1beta", "timeout": timeout * 1000})
                self._interactions_key = self._api_key
                self._interactions_timeout = timeout
            return self._interactions_client

    def _layers_client(self):
        """Own client with the longer layer timeout (the shared one may be in use by another thread)."""
        from google import genai

        timeout = max(self.request_timeout(), LAYERS_TIMEOUT_SECONDS)
        return genai.Client(api_key=self._api_key, http_options={"api_version": "v1beta", "timeout": timeout * 1000})

    @staticmethod
    def _png_bytes(img: Image.Image) -> bytes:
        buf = io.BytesIO()
        img.save(buf, "PNG")
        return buf.getvalue()

    @classmethod
    def _interaction_input(cls, contents: list) -> list:
        """generate_content-style contents (PIL images and strings) -> Interactions input blocks."""
        out = []
        for c in contents:
            if isinstance(c, Image.Image):
                img = c if c.mode in ("RGB", "RGBA", "L") else c.convert("RGBA" if "A" in c.getbands() else "RGB")
                out.append({"type": "image", "mime_type": "image/png", "data": cls._png_bytes(img)})
            elif isinstance(c, str):
                out.append({"type": "text", "text": c})
            elif isinstance(c, dict):  # already an Interactions block (e.g. a mask with annotations)
                out.append(c)
            else:
                raise TypeError(f"unsupported content for an image request: {type(c).__name__}")
        return out

    @staticmethod
    def _decode_image_content(content) -> Optional[Image.Image]:
        import base64

        data = getattr(content, "data", None)
        if not data:
            return None
        raw = base64.b64decode(data) if isinstance(data, str) else bytes(data)
        try:
            img = Image.open(io.BytesIO(raw))
            img.load()
            return img
        except Exception:
            return None

    @classmethod
    def _extract_interaction_image(cls, interaction) -> Tuple[Optional[Image.Image], str]:
        """The last model_output image of an interaction (thought steps skipped). Returns (image, text_or_reason)."""
        images, info = cls._extract_interaction_images(interaction)
        return (images[-1] if images else None), info

    @classmethod
    def _extract_interaction_images(cls, interaction) -> Tuple[List[Image.Image], str]:
        """Every model_output image of an interaction in the order returned. Returns (images, text_or_reason)."""
        images, texts = [], []
        for step in getattr(interaction, "steps", None) or []:
            if getattr(step, "type", None) != "model_output":
                continue
            for c in getattr(step, "content", None) or []:
                kind = getattr(c, "type", None)
                if kind == "image":
                    img = cls._decode_image_content(c)
                    if img is not None:
                        images.append(img)
                elif kind == "text" and (getattr(c, "text", "") or "").strip():
                    texts.append(c.text.strip())
        if not images and getattr(interaction, "output_image", None) is not None:
            img = cls._decode_image_content(interaction.output_image)
            if img is not None:
                images.append(img)
        if images:
            return images, ""
        status = getattr(interaction, "status", None)
        errs = getattr(interaction, "errors", None)
        if status and status != "completed":
            texts.append(f"status={status}")
        if errs:
            texts.append(f"errors={errs}")
        return [], " | ".join(texts)[:400]

    def _interaction_attempt(self, model: str, contents: list, system_instruction: str, size_opt,
                             aspect_ratio: str, thinking: str, search: List[str],
                             previous_interaction_id: Optional[str], background: Optional[str] = None,
                             layers: bool = False):
        """One client.interactions.create call. Returns (image, info, interaction_id); layers: a list of images."""
        fmt = {"type": "image", "mime_type": "image/png"}
        if aspect_ratio:
            fmt["aspect_ratio"] = aspect_ratio
        if size_opt:
            fmt["image_size"] = size_opt
        if background:
            fmt["background"] = background
        kwargs = dict(model=model, input=self._interaction_input(contents), response_format=fmt)
        if system_instruction:
            kwargs["system_instruction"] = system_instruction
        if previous_interaction_id:
            kwargs["previous_interaction_id"] = previous_interaction_id
        if thinking:
            kwargs["generation_config"] = {"thinking_level": thinking.lower()}
        if search:
            names = {"web": "web_search", "image": "image_search"}
            kwargs["tools"] = [{"type": "google_search", "search_types": [names[s] for s in search if s in names]}]
        client = self._layers_client() if layers else self._interactions()
        try:
            interaction = client.interactions.create(**kwargs)
        except Exception as e:
            if "timed out" in str(e).lower() or "timeout" in str(e).lower():
                costs.no_answer(model)
            raise
        costs.interaction(model, interaction)
        if layers:
            images, info = self._extract_interaction_images(interaction)
            return images or None, info, getattr(interaction, "id", None)
        img, info = self._extract_interaction_image(interaction)
        return img, info, getattr(interaction, "id", None)

    def _run_image_request(
        self,
        contents: list,
        system_instruction: str,
        target_resolution: int,
        model_name: Optional[str] = None,
        sizes: Tuple = ("4K", "2K", None),
        label: str = "livery",
        aspect_ratio: str = "1:1",
        postprocess=None,
        previous_interaction_id: Optional[str] = None,
        chained_contents: Optional[list] = None,
        background: Optional[str] = None,
        models: Optional[List[str]] = None,
        use_search: Optional[bool] = None,
        thinking_level: Optional[str] = None,
        layers: bool = False,
    ) -> Image.Image:
        """
        Sends one multimodal request, walking through models and output sizes until an image comes back.
        Size fallback happens at request time (4K -> 2K -> model default), so models that reject 4K still work.
        Thinking: config `ai_thinking_level` (default HIGH - the API's own default is lower, which makes the model
        follow complex instructions less carefully). "" = leave it to the API.
        Search: config `ai_search_types` (default web + image) adds the Google Search tool with Web Search and
        Image Search, so the model can look up real sponsor logos, team colours and reference photos.
        A model that refuses either setting gets the same request again without it.

        Nano Banana 3 (INTERACTIONS_AI_MODELS) goes through the Interactions API. With previous_interaction_id and
        chained_contents, it continues that earlier request (Google keeps its images, prompt and thinking), sending
        only chained_contents; if the chain can't be continued (expired, refused) the full `contents` go instead.
        Older models always get the full `contents`. After the call, self.last_interaction_id is the id of the
        interaction that made the image (None for older models) - pass it back to continue from that result.
        background: "transparent" asks Nano Banana 3 for a PNG with alpha (ignored by older models).
        models: try only these (default: the chosen model, then every fallback). use_search=False: no search tool.
        thinking_level: this request's thinking level instead of config `ai_thinking_level` ("" = model default).
        layers: return the list of ALL images in the answer (paint, stickers), each postprocessed. Nano Banana 3 only.
        """
        from google import genai
        from google.genai import types

        self.last_interaction_id = None
        costs.doing(label)
        client = genai.Client(api_key=self._api_key)
        errors: List[str] = []
        thinking = self.thinking_level() if thinking_level is None else str(thinking_level).strip().upper()
        search = self.search_types() if use_search is not False else []
        chain_id = previous_interaction_id if chained_contents else None
        wait_s = max(self.request_timeout(), LAYERS_TIMEOUT_SECONDS) if layers else self.request_timeout()

        def make_config(size_opt, with_thinking: bool, with_search: bool):
            image_cfg = (
                types.ImageConfig(aspect_ratio=aspect_ratio, image_size=size_opt)
                if size_opt else types.ImageConfig(aspect_ratio=aspect_ratio)
            )
            kwargs = dict(response_modalities=["IMAGE"], system_instruction=system_instruction, image_config=image_cfg)
            if with_search:
                tool = self._search_tool(types, search)
                if tool is not None:
                    kwargs["tools"] = [tool]
            if with_thinking and thinking:
                try:
                    return types.GenerateContentConfig(
                        thinking_config=types.ThinkingConfig(thinking_level=thinking, include_thoughts=False),
                        **kwargs)
                except Exception as e:  # google-genai too old for thinking_level
                    print(f"[AIEngine] thinking level not supported by this google-genai version: {e}")
            return types.GenerateContentConfig(**kwargs)

        def refused(msg: str, *words) -> bool:
            low = msg.lower()
            return "INVALID_ARGUMENT" in msg and any(w in low for w in words)

        def refused_interaction(msg: str, *words) -> bool:
            low = msg.lower()
            return ("400" in msg or "invalid" in low) and any(w in low for w in words)

        for current_model in (models or self._models_to_try(model_name)):
            use_thinking = bool(thinking)
            use_search = bool(search)
            via_interactions = current_model in INTERACTIONS_AI_MODELS
            for size_opt in sizes:
                try:
                    use_chain = bool(via_interactions and chain_id)
                    print(f"[AIEngine] {label}: {current_model} @ {size_opt or 'default'}, "
                          f"thinking {thinking if use_thinking else 'model default'}, "
                          f"search {'+'.join(search) if use_search else 'off'}"
                          f"{', continuing ' + chain_id if use_chain else ''}...")
                    response = None
                    result = None
                    stalled = False
                    for _ in range(5):  # at most: as asked, a stall retry, minus the chain / a refused setting / the other
                        try:
                            if via_interactions:
                                result = self._interaction_attempt(
                                    current_model, chained_contents if use_chain else contents, system_instruction,
                                    size_opt, aspect_ratio, thinking if use_thinking else "",
                                    search if use_search else [], chain_id if use_chain else None, background,
                                    **({"layers": True} if layers else {}))
                            else:
                                response = client.models.generate_content(
                                    model=current_model, contents=contents,
                                    config=make_config(size_opt, use_thinking, use_search),
                                )
                                costs.content(current_model, response)
                            break
                        except Exception as e:
                            m = str(e)
                            is_refusal = refused_interaction if via_interactions else refused
                            if any(marker in m for marker in self._FATAL_ERROR_MARKERS):
                                raise
                            if "timed out" in m.lower() or "timeout" in m.lower():
                                # Nano Banana 3 sometimes stalls for 10+ min on a request that normally takes
                                # 30-90 s (seen 9-10 Dec 2026). A fresh copy usually comes back quickly: send it
                                # once more, unchanged (a stall isn't a broken chain), then give up.
                                if stalled or not via_interactions:
                                    raise
                                stalled = True
                                print(f"[AIEngine] {current_model} gave no answer in {wait_s} s - "
                                      "sending the same request once more")
                                continue
                            if use_chain and ("404" in m or "400" in m or "not found" in m.lower()
                                              or "invalid" in m.lower()):
                                # the earlier interaction expired / was refused: send the full request instead
                                print(f"[AIEngine] couldn't continue {chain_id} ({m[:120]}) - sending the full request")
                                use_chain = False
                            # this model refused a setting itself (no image was made): same request without it
                            elif use_search and is_refusal(m, "search", "tool", "grounding"):
                                print(f"[AIEngine] {current_model} refused Google Search ({m[:120]}) - sending without")
                                use_search = False
                            elif use_thinking and is_refusal(m, "think"):
                                print(f"[AIEngine] {current_model} refused the thinking level ({m[:120]}) - sending without")
                                use_thinking = False
                            elif via_interactions and background and is_refusal(m, "background"):
                                # transparent output refused: ask for a normal image (callers key the background)
                                print(f"[AIEngine] {current_model} refused background={background} ({m[:120]}) - "
                                      "sending without")
                                background = None
                            else:
                                raise
                    if via_interactions:
                        if result is None:
                            raise RuntimeError("request kept being refused")
                        img, info, interaction_id = result
                    else:
                        if response is None:
                            raise RuntimeError("request kept being refused")
                        self._log_grounding(response, label)
                        img, info = self._extract_image(response)
                        interaction_id = None
                    if layers and img:
                        print(f"[AIEngine] {label}: got {', '.join(f'{i.size} {i.mode}' for i in img)} from {current_model}")
                        self.last_interaction_id = interaction_id
                        # plain RGBA resize (premultiplied): keeping colour under clear pixels would give stickers dark rims
                        square = (target_resolution, target_resolution)
                        done = postprocess or (lambda i: i.convert("RGBA").resize(square, Image.Resampling.LANCZOS))
                        return [done(i) for i in img]
                    if img is not None:
                        print(f"[AIEngine] {label}: got {img.size} {img.mode} from {current_model}"
                              f"{' (interaction ' + interaction_id + ')' if interaction_id else ''}")
                        self.last_interaction_id = interaction_id
                        if postprocess is not None:
                            return postprocess(img)
                        return self._finalize_image(img, target_resolution)
                    errors.append(f"{current_model}: no image returned ({info or 'empty response'})")
                    break  # a text-only answer won't change with a different size; try next model
                except Exception as e:
                    msg = str(e)
                    print(f"[AIEngine] {current_model} @ {size_opt}: {msg[:200]}")
                    if any(marker in msg for marker in self._FATAL_ERROR_MARKERS):
                        raise RuntimeError(f"Gemini rejected the API key / permissions: {msg}") from e
                    if via_interactions and ("timed out" in msg.lower() or "timeout" in msg.lower()):
                        # stalled twice: don't start yet another wait at a smaller size - say so and stop
                        mins = wait_s / 60
                        raise RuntimeError(
                            f"{current_model} didn't answer within {mins:g} minutes, twice, so the request was "
                            "stopped. Google seems busy - try again in a moment.") from e
                    errors.append(f"{current_model} @ {size_opt or 'default'}: {msg[:160]}")
                    if "NOT_FOUND" in msg or "404" in msg:
                        break  # model doesn't exist for this key; no point trying other sizes
                    continue

        detail = "\n".join(errors[-4:])
        raise RuntimeError(f"Failed to generate {label} with Gemini image models.\n{detail}")

    @staticmethod
    def _finalize_image(img: Image.Image, target_dim: int = 4096) -> Image.Image:
        """Converts to RGBA and scales to exact target resolution (4K) if needed."""
        rgba = img.convert("RGBA")
        if rgba.size != (target_dim, target_dim):
            print(f"[AIEngine] Resampling texture from {rgba.size} to {target_dim}x{target_dim} (4K)...")
            from src.core.image_processor import ImageProcessor
            rgba = ImageProcessor.resize_keep_colour(rgba, (target_dim, target_dim))  # keeps colour under alpha 0
        return rgba

    @staticmethod
    def generate_mock_livery(
        wireframe: Optional[Image.Image],
        prompt: str,
        finish: str,
        team_name: str,
        driver: str,
        livery_id: int,
        target_resolution: int = 4096,
    ) -> Image.Image:
        """
        Generates a test/preview pattern (useful for offline testing or instant preview).
        """
        size = (target_resolution, target_resolution)
        base = Image.new("RGBA", size, (20, 24, 35, 255))
        draw = ImageDraw.Draw(base)

        # Draw motorsport racing stripes and styling
        stripe_colors = [
            (220, 50, 40, 255),
            (255, 180, 0, 255),
            (0, 140, 220, 255),
            (240, 240, 240, 255),
        ]

        # Dynamic angular stripes
        w, h = size
        for idx, col in enumerate(stripe_colors):
            offset = idx * (w // 10)
            draw.polygon(
                [
                    (offset, 0),
                    (offset + w // 8, 0),
                    (offset + w // 4, h),
                    (offset + w // 8, h),
                ],
                fill=col,
            )

        # Draw racing number circle and text
        center_x, center_y = w // 2, h // 2
        radius = w // 8
        draw.ellipse(
            [
                (center_x - radius, center_y - radius),
                (center_x + radius, center_y + radius),
            ],
            fill=(255, 255, 255, 255),
            outline=(20, 20, 20, 255),
            width=w // 200,
        )

        # Draw wireframe overlay if provided
        if wireframe is not None:
            wf_resized = wireframe.resize(size, Image.Resampling.LANCZOS).convert("RGBA")
            # Blend wireframe lightly
            base = Image.blend(base, wf_resized, alpha=0.35)

        return base

    @staticmethod
    def build_refinement_system_instruction() -> str:
        """System instruction for iterative livery refinement - same rules as generation, each stated once."""
        return (
            "You are a professional race livery designer for the sim racing game Automobilista 2.\n"
            "You are given an existing livery texture sheet and the user's requested changes (written notes and/or a "
            "copy of the sheet with hand-drawn markup). Apply exactly those changes and keep everything else as it "
            "is. Return the finished flat 2D texture sheet: no markup lines left on it, never a 3D render of a car.\n\n"
            + "\n".join(f"- {rule}" for rule in RULES)
            + "\n- A change marked on one side of the car also applies to the matching place on the other side, "
            "unless the notes say it is for one side only. If the current livery has baked-in reflections, "
            "wireframe / mesh lines, upside-down text or painted-over openings, fix them while you are at it."
        )

    def refine_livery(
        self,
        current_livery: Image.Image,
        annotated_livery: Optional[Image.Image] = None,
        notes: str = "",
        wireframe: Optional[Image.Image] = None,
        references: Optional[List[Tuple[Image.Image, str]]] = None,
        finish: str = "",
        target_resolution: int = 4096,
        model_name: Optional[str] = None,
        previous_interaction_id: Optional[str] = None,
        layer_finish: str = "",
    ) -> Image.Image:
        """
        Refines an existing 2D livery texture map using Gemini multimodal generation
        guided by user hand-drawn annotations and refinement notes.
        Returns a 4K (4096 x 4096) RGBA PIL Image.

        previous_interaction_id: the Nano Banana 3 interaction that made `current_livery`. The request then
        continues that conversation - the model still has the template, references, brief and its own earlier
        thinking - and only the current sheet, the markup and the notes are sent. The current sheet is always sent
        because the app post-processes every result (template fit, upright panels), so it differs slightly from
        the image Google kept. Without an id (hand-painted / loaded versions, older models) everything is sent.

        layer_finish: "Chrome" / "Metallic" / "Matte" when the version has paint and stickers as layers. The answer
        then comes back in those two layers again (returns livery_layers.LiveryLayers instead of an image).
        """
        if not self.is_configured():
            raise ValueError(
                "Gemini API key is not configured. Please enter your Google AI Studio API key in Settings."
            )

        system_instruction = self.build_refinement_system_instruction()

        # Build prompt & contents
        contents = []
        prompt_parts = [
            "TASK: Refine and update the 2D unwrapped UV livery texture map based on user annotations and notes.",
            "",
            "--- INPUT ASSETS ---",
        ]

        # 1. Wireframe (as the high-contrast layout map)
        wf_prep = None
        wf_idx = 0
        if wireframe is not None:
            wf_prep = template_fit.prepare_for_ai(wireframe, refining=True)
            contents.append(wf_prep.image)
            wf_idx = len(contents)
            prompt_parts.append(f"- Image {wf_idx}: UV layout map of this car (light-grey panels = paint area, dark = background).")

        # 2. Current Livery - sent at 2K: the model works at 1K-2K natively (4K answers are upscaled), so a 4K
        #    upload (~15 MB PNG, twice with the markup) only added upload time. The answer still comes back at 4K.
        curr_copy = current_livery.copy().convert("RGB")
        if max(curr_copy.size) > self.UPLOAD_MAX:
            curr_copy.thumbnail((self.UPLOAD_MAX, self.UPLOAD_MAX), Image.Resampling.LANCZOS)
        contents.append(curr_copy)
        curr_idx = len(contents)
        prompt_parts.append(f"- Image {curr_idx}: Current Livery Texture Sheet (Base design to be modified).")

        # 3. Annotated Markup (2K, same as the sheet)
        if annotated_livery is not None:
            annot_copy = annotated_livery.copy().convert("RGB")
            if max(annot_copy.size) > self.UPLOAD_MAX:
                annot_copy.thumbnail((self.UPLOAD_MAX, self.UPLOAD_MAX), Image.Resampling.LANCZOS)
            contents.append(annot_copy)
            annot_idx = len(contents)
            prompt_parts.append(f"- Image {annot_idx}: Annotated Markup (User's hand-drawn notes, arrows, and circles showing exact changes).")

        # 4. Supplementary references
        if references:
            for ref_img, role in references:
                r_copy = ref_img.copy().convert("RGB")
                if max(r_copy.size) > 2048:
                    r_copy.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
                contents.append(r_copy)
                prompt_parts.append(f"- Image {len(contents)}: Reference Image [{role}].")

        prompt_parts.extend([
            "",
            "--- USER REFINEMENT INSTRUCTIONS ---",
            notes.strip() if notes and notes.strip() else "Apply modifications as highlighted on the annotated markup image.",
            "",
        ])
        if wf_prep is not None:
            prompt_parts.extend([
                "",
                template_block(wf_prep, wf_idx),
                f"If Image {curr_idx} does not line up with the panels of Image {wf_idx}, move its paint onto the "
                f"panels of Image {wf_idx} - the layout map wins.",
            ])
        extra = missing_rules(system_instruction, "\n".join(prompt_parts))
        if extra:
            prompt_parts.extend([""] + extra)

        full_prompt = "\n".join(prompt_parts)
        contents.append(full_prompt)

        chained = None
        if previous_interaction_id:
            chained = self.build_chained_refinement(curr_copy, annot_copy if annotated_livery is not None else None,
                                                    notes)

        if layer_finish:
            rules = "\n\n" + livery_layers.layer_rules(layer_finish)
            for request in (contents, chained):
                if request:
                    request[-1] += rules
            images = self._run_image_request(
                contents, system_instruction, target_resolution, model_name, label="refinement layers",
                previous_interaction_id=previous_interaction_id, chained_contents=chained,
                models=self._layer_models(model_name), thinking_level="HIGH", layers=True)
            return livery_layers.sort_layers(images, layer_finish)
        return self._run_image_request(
            contents, system_instruction, target_resolution, model_name, label="refinement",
            previous_interaction_id=previous_interaction_id, chained_contents=chained,
        )

    @staticmethod
    def build_chained_refinement(current: Image.Image, annotated: Optional[Image.Image], notes: str) -> list:
        """Contents for a refinement that continues an earlier Nano Banana 3 interaction: the earlier turns already
        hold the template, references and rules, so this turn only carries the current sheet, markup and notes."""
        lines = [
            "Next change to the livery texture sheet.",
            "- Image 1: the current sheet. It is your last result after my app lined it up with the template and "
            "fixed rotated panels - continue from exactly this sheet, not from your own earlier copy.",
        ]
        contents: list = [current]
        if annotated is not None:
            contents.append(annotated)
            lines.append("- Image 2: the same sheet with my hand-drawn markup (arrows, circles, notes) showing where "
                         "and what to change. The markup itself must not appear in the result.")
        lines += [
            "",
            "CHANGES:",
            notes.strip() if notes and notes.strip() else "Apply the changes marked on Image 2.",
            "",
            "Change only that. Everything else - panels, colours, logos, text, number - stays exactly as in Image 1. "
            "One exception: if Image 1 shows thin wireframe / triangle-mesh lines from the template over the paint, "
            "remove them - they must never be in the texture. All the rules from before still apply. Return the full "
            "flat texture sheet in the same framing.",
        ]
        contents.append("\n".join(lines))
        return contents

    # ------------------------------------------------------------------
    # Area edits (Nano Banana 3 masks)
    # ------------------------------------------------------------------

    # Nano Banana 3 mask edits: the base image may be at most 2048 px and the answer at most 2K - a 2049 px base or
    # a 4K answer is refused with a bare 400 (checked 9 Dec 2026). One mask per request, but a mask may hold several
    # areas and they all come back in one turn.
    MASK_EDIT_MAX = 2048
    MASK_EDIT_MIN = 512
    # Whole-livery view sent with an area edit (lettering on a 4K sheet stays readable at 1536) and the longest side
    # of a reference image. Both go as JPEG: a 1536 px livery PNG is several MB, the JPEG a few hundred KB.
    CONTEXT_MAX = 1536
    REFERENCE_MAX = 1536

    @staticmethod
    def _image_block(img: Image.Image, max_side: int) -> dict:
        """An untagged Interactions image block: scaled to max_side, flattened on white, sent as JPEG."""
        im = img
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            flat = Image.new("RGB", im.size, (255, 255, 255))
            flat.paste(im, mask=im.getchannel("A"))
            im = flat
        else:
            im = im.convert("RGB")
        if max(im.size) > max_side:
            im = im.copy()
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=92)
        return {"type": "image", "mime_type": "image/jpeg", "data": buf.getvalue()}

    @classmethod
    def area_context_overview(cls, sheet: Image.Image, box: Tuple[int, int, int, int]) -> Image.Image:
        """The whole sheet scaled to CONTEXT_MAX with the edit crop `box` framed in cyan."""
        im = sheet.convert("RGB").copy()
        k = min(1.0, cls.CONTEXT_MAX / max(im.size))
        if k < 1.0:
            im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.Resampling.LANCZOS)
        x0, y0, x1, y1 = (round(v * k) for v in box)
        lw = max(3, round(max(im.size) / 300))
        ImageDraw.Draw(im).rectangle([x0, y0, x1 - 1, y1 - 1], outline=(0, 230, 255), width=lw)
        return im

    @staticmethod
    def build_area_system_instruction() -> str:
        return (
            "You are a professional race livery designer for the sim racing game Automobilista 2. You edit part of a "
            "flat 2D livery texture sheet. Change only the white areas of the mask, exactly as asked; everything "
            "outside them stays as it is. New or changed artwork matches the style of the rest of the livery "
            "(fonts, colours, outlines) unless the changes ask for something different. The result is a flat "
            "texture, never a 3D render of a car.\n\n"
            + "Inside the areas, paint clean artwork with no thin wireframe / triangle-mesh lines, even where the "
            "sheet around them shows some.\n\n"
            + FLAT_COLOUR_RULES
        )

    @staticmethod
    def mask_areas(mask: np.ndarray, min_fraction: float = 0.0002) -> List[Tuple[int, int, int, int]]:
        """
        Separate areas of a selection mask (uint8/bool, h x w) as (x0, y0, x1, y1) boxes in reading order (top to
        bottom in bands, then left to right) - the order they are numbered in on the guide and in the Paint Editor.
        Specks smaller than `min_fraction` of the image are ignored.
        """
        import cv2

        m = np.asarray(mask)
        h, w = m.shape[:2]
        k = max(1, max(w, h) // 1024)
        small = (m[::k, ::k] > 0).astype(np.uint8)
        n, _labels, stats, _c = cv2.connectedComponentsWithStats(small, connectivity=8)
        boxes = []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area * k * k >= min_fraction * w * h:
                boxes.append((int(x * k), int(y * k), int(min(w, (x + bw) * k)), int(min(h, (y + bh) * k))))
        band = max(1, h // 10)
        boxes.sort(key=lambda b: ((b[1] + b[3]) // 2 // band, b[0]))
        return boxes

    @classmethod
    def mask_area_guide(cls, image: Image.Image, mask: np.ndarray) -> Tuple[Image.Image, int]:
        """(the image with each area of `mask` outlined and numbered in magenta, number of areas)."""
        from PIL import ImageChops

        from src.core.template_notes import _font

        rgb = image.convert("RGB").copy()
        w, h = rgb.size
        m = Image.fromarray(((np.asarray(mask) > 0) * 255).astype(np.uint8), "L")
        if m.size != (w, h):
            m = m.resize((w, h), Image.Resampling.NEAREST)
        e = max(3, int(round(min(w, h) / 400))) * 2 + 1
        magenta = (255, 0, 200)
        rgb.paste(magenta, (0, 0), ImageChops.subtract(m.filter(ImageFilter.MaxFilter(e)), m))
        boxes = cls.mask_areas(np.asarray(m))
        d = ImageDraw.Draw(rgb)
        px = max(24, int(min(w, h) / 28))
        f = _font(px)
        for i, (x0, y0, _x1, _y1) in enumerate(boxes):
            label = str(i + 1)
            l, t, r, b = d.textbbox((x0, y0), label, font=f)
            pad = px // 4
            d.ellipse([l - pad, t - pad, max(r, l + (b - t)) + pad, b + pad], fill=magenta, outline=(0, 0, 0),
                      width=max(2, e // 3))
            d.text((x0, y0), label, font=f, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        return rgb, len(boxes)

    @staticmethod
    def area_edit_box(mask: Image.Image, size: Tuple[int, int], max_side: int = 2048,
                      min_side: int = 512) -> Tuple[Tuple[int, int, int, int], float]:
        """
        Square crop round every marked area (a little context around them) and the scale it is sent at.
        Areas that fit in max_side px are edited at full resolution (scale 1); areas spread wider are sent scaled
        down to max_side and come back that much softer.
        """
        W, H = size
        bbox = mask.getbbox()
        if bbox is None:
            raise ValueError("No edit areas marked")
        l, t, r, b = bbox
        pad = max(32, int(0.06 * max(r - l, b - t)))
        side = max(r - l, b - t) + 2 * pad
        side = min(max(side, min_side), min(W, H))
        cx, cy = (l + r) // 2, (t + b) // 2
        x0 = min(max(0, cx - side // 2), W - side)
        y0 = min(max(0, cy - side // 2), H - side)
        box = (x0, y0, x0 + side, y0 + side)
        # areas wider than the square (non-square sheet, very spread out): the whole sheet, squashed to square
        if r - l > side or b - t > side:
            box = (0, 0, W, H)
            side = max(W, H)
        return box, min(1.0, max_side / side)

    def refine_areas(
        self,
        current_livery: Image.Image,
        area_mask: Image.Image,
        notes: str,
        area_guide: Optional[Image.Image] = None,
        area_count: int = 1,
        previous_interaction_id: Optional[str] = None,
        model_name: Optional[str] = None,
        guide_text: Optional[str] = None,
        references: Optional[List[Tuple[Image.Image, str]]] = None,
        livery_context: bool = True,
    ) -> Image.Image:
        """
        Repaints only the marked areas of the livery (Nano Banana 3 mask edit) and returns the full sheet.
        guide_text: sends area_guide whatever area_count is, described with this text instead of the default.
        references: (image, label) pairs the user attached for this edit (a logo, a font sample, a photo).
        livery_context: also send the whole sheet scaled down (edit crop framed in cyan), so the model can match the
        livery's fonts, colours and style - the crop on its own only shows the area round the selection.
        area_mask: white = may change, same size as the livery. area_guide: the livery with the areas outlined and
        numbered, so the notes can say "1: ..., 2: ...". The answer is pasted back through the mask, so nothing
        outside the areas changes at all. self.last_area_scale is the resolution the areas were edited at (1.0 =
        full); self.last_interaction_id the request to continue from.
        """
        if not self.is_configured():
            raise ValueError("Gemini API key is not configured. Please enter it in Settings.")
        models = [m for m in self._models_to_try(model_name) if m in INTERACTIONS_AI_MODELS]
        if not models:
            raise RuntimeError("Area edits need Nano Banana 3 (gemini-nano-banana-3). Pick it in Settings.")

        base = current_livery.convert("RGBA")
        W, H = base.size
        mask = area_mask.convert("L")
        if mask.size != (W, H):
            mask = mask.resize((W, H), Image.Resampling.NEAREST)
        mask = mask.point(lambda v: 255 if v > 127 else 0)
        box, scale = self.area_edit_box(mask, (W, H), self.MASK_EDIT_MAX, self.MASK_EDIT_MIN)
        bw, bh = box[2] - box[0], box[3] - box[1]
        send = (max(1, round(bw * scale)), max(1, round(bh * scale)))
        if send[0] != send[1]:  # whole non-square sheet: send it square, stretch back afterwards
            send = (max(send), max(send))

        def crop(img: Image.Image, resample) -> Image.Image:
            c = img.crop(box)
            return c.resize(send, resample) if c.size != send else c

        rgb = Image.new("RGB", base.size, (0, 0, 0))
        rgb.paste(base, mask=base.getchannel("A"))  # the base must be opaque
        base_crop = crop(rgb, Image.Resampling.LANCZOS)
        mask_crop = crop(mask, Image.Resampling.NEAREST).point(lambda v: 255 if v > 127 else 0)

        def tagged(img: Image.Image, ref: Optional[str] = None) -> dict:
            blk = {"type": "image", "mime_type": "image/png", "data": self._png_bytes(img)}
            if ref:
                blk["annotations"] = [{"type": "image_metadata", "reference_type": ref}]
            return blk

        contents: list = [tagged(base_crop, "base_image"), tagged(mask_crop, "mask")]
        lines = ["Change only the white areas of the mask. Everything outside them stays exactly as it is.",
                 "Image 1 is the part of the livery being edited, Image 2 its mask."]
        n_img = 2
        if area_guide is not None and (area_count > 1 or guide_text):
            contents.append(tagged(crop(area_guide.convert("RGB"), Image.Resampling.LANCZOS)))
            n_img += 1
            lines.append(guide_text or f"Image {n_img} is the same picture with the edit areas outlined and "
                         "numbered in magenta - the outlines and numbers are guides only, never paint them.")
        # The crop alone hides the rest of the livery, so "in the same font as the driver name" had nothing to
        # match. A scaled-down view of the whole sheet gives the model the livery's fonts, colours and style.
        if livery_context and box != (0, 0, W, H):
            contents.append(self._image_block(self.area_context_overview(rgb, box), self.CONTEXT_MAX))
            n_img += 1
            lines.append(
                f"LIVERY CONTEXT: Image {n_img} is the WHOLE livery as it looks now, scaled down; the cyan frame "
                "shows where Image 1 sits on it. Keep the edit consistent with the rest of the livery - the same "
                "fonts and lettering style, colours, outline widths and logo treatment. When the changes refer to "
                "something on the livery (\"in the same font as the driver name\", \"the blue of the stripes\"), "
                "find it in this image and match it exactly. The cyan frame is a guide only - never paint it.")
        refs = [(r, (label or "").strip()) for r, label in (references or []) if r is not None]
        if refs:
            first = n_img + 1
            for r, _label in refs:
                contents.append(self._image_block(r, self.REFERENCE_MAX))
                n_img += 1
            lines.append(
                f"REFERENCE IMAGES: Image{'s' if len(refs) > 1 else ''} "
                f"{first}{'-' + str(n_img) if len(refs) > 1 else ''} "
                f"{'are references' if len(refs) > 1 else 'is a reference'} the user attached for this edit - "
                + ", ".join(f"reference {i + 1} = Image {first + i}" + (f" ({lb})" if lb else "")
                            for i, (_r, lb) in enumerate(refs))
                + ". Use them for whatever the changes ask (a logo to reproduce, a font, a colour, a pattern, a "
                "style). Paint them into the white areas as flat livery artwork: no photo lighting, reflections or "
                "background from the reference.")
        lines += ["", "CHANGES:", notes.strip() if notes and notes.strip() else "Improve these areas."]
        contents.append("\n".join(lines))

        size_opt = "1K" if max(send) <= 1024 else "2K"
        print(f"[AIEngine] area edit: {area_count} area(s), crop {box} sent at {send[0]}x{send[1]} "
              f"({scale:.0%} resolution)")
        result = self._run_image_request(
            contents, self.build_area_system_instruction(), max(send), model_name,
            sizes=(size_opt,), label="area edit", aspect_ratio="", postprocess=lambda im: im.convert("RGB"),
            models=models,
        )
        # Not chained on purpose: the crop + mask + numbered guide carry everything the edit needs, and continuing
        # the livery's conversation (template, references, search, earlier thinking) made a 2-area edit run past
        # 5 minutes where the same edit on its own took 88 s (9-10 Dec 2026). previous_interaction_id is kept in the
        # signature so callers don't change if chaining proves worth it later.
        patch = result.resize((bw, bh), Image.Resampling.LANCZOS) if result.size != (bw, bh) else result
        # feathered paste through the mask (grown 2 px so the seam sits on the model's own blend)
        soft = mask.crop(box).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1.5))
        out = base.copy()
        region = out.crop(box)
        merged = Image.composite(patch.convert("RGBA"), region, soft)
        merged.putalpha(region.getchannel("A"))  # keep the sheet's own alpha (matte / gloss mask)
        out.paste(merged, box[:2])
        self.last_area_scale = scale
        return out

    # ------------------------------------------------------------------
    # Stickers (transparent PNG)
    # ------------------------------------------------------------------

    @staticmethod
    def build_sticker_system_instruction() -> str:
        return (
            "You are a professional race livery designer for the sim racing game Automobilista 2. You design vinyl "
            "stickers - sponsor logos, race numbers, names, graphics - that go on top of a car that is already "
            "painted. You return a transparent PNG that contains only the new stickers.\n\n"
            "ONLY NEW STICKERS: everything that is not a new sticker is fully transparent. The paint, stripes, "
            "colour areas, logos and numbers you see in the pictures are already on the car: never redraw or copy "
            "any of them, not even the parts next to or behind a sticker. No background, box or panel shape behind a "
            "sticker unless the request asks for one.\n\n"
            "STICKERS: crisp, clean edges and solid colours that read well on the paint they sit on (add an outline "
            "if the paint is close in colour). No shadow on the car, no peeling corners, no mock-up. Real brand "
            "logos look like the real thing. Text is spelled exactly as asked, never mirrored, and reads upright on "
            "the car part it sits on.\n\n"
            + FLAT_COLOUR_RULES
        )

    @staticmethod
    def _pad_to_ratio(img: Image.Image, ratio_name: Optional[str] = None
                      ) -> Tuple[Image.Image, str, Tuple[int, int]]:
        """(img centred on a canvas of a supported aspect ratio, the ratio's name, offset of img on it). Padded like
        template_fit.prepare_for_ai, so a sheet and its layout map get the same framing."""
        w, h = img.size
        name = ratio_name or template_fit.closest_ratio(w, h)
        r = template_fit.SUPPORTED_RATIOS[name]
        if abs(w / h - r) < 1e-3:
            return img, name, (0, 0)
        pw, ph = (w, int(round(w / r))) if w / h > r else (int(round(h * r)), h)
        out = Image.new(img.mode, (pw, ph), 0)
        off = ((pw - w) // 2, (ph - h) // 2)
        out.paste(img, off)
        return out, name, off

    def generate_stickers(
        self,
        livery: Image.Image,
        area_mask: Image.Image,
        notes: str,
        references: Optional[List[Tuple[Image.Image, str]]] = None,
        template: Optional[Image.Image] = None,
        model_name: Optional[str] = None,
    ) -> Image.Image:
        """
        Designs stickers for the selected areas and returns them on a transparent sheet of the livery's size (RGBA),
        in place. src/core/stickers.py cuts that sheet into separate stickers.
        area_mask: white = where the stickers go. template: the car's UV template, used to tell which way is up.

        This is a normal image request with background="transparent", not a mask edit: a mask edit ignores the
        transparent setting and returns the opaque picture (checked live 18 Dec 2026). It may answer in 4K, so
        areas spread over the whole sheet come back sharp.
        """
        from src.core import stickers as st

        if not self.is_configured():
            raise ValueError("Gemini API key is not configured. Please enter it in Settings.")
        models = [m for m in self._models_to_try(model_name) if m in INTERACTIONS_AI_MODELS]
        if not models:
            raise RuntimeError("Transparent stickers need Nano Banana 3 (gemini-nano-banana-3). Pick it in Settings.")

        base = livery.convert("RGBA")
        W, H = base.size
        rgb = Image.new("RGB", base.size, (0, 0, 0))
        rgb.paste(base, mask=base.getchannel("A"))

        mask = area_mask.convert("L")
        if mask.size != (W, H):
            mask = mask.resize((W, H), Image.Resampling.NEAREST)
        mask = mask.point(lambda v: 255 if v > 127 else 0)
        box, _ = self.area_edit_box(mask, (W, H), self.UPLOAD_MAX, self.MASK_EDIT_MIN)

        def frame(img: Image.Image) -> Image.Image:
            """The part being worked on, padded to a ratio the model supports, at upload size."""
            p = self._pad_to_ratio(img.crop(box))[0]
            if max(p.size) > self.UPLOAD_MAX:
                p = p.copy()
                p.thumbnail((self.UPLOAD_MAX, self.UPLOAD_MAX), Image.Resampling.LANCZOS)
            return p

        padded, aspect, off = self._pad_to_ratio(rgb.crop(box))
        full = padded.size                      # size of the answer before the padding is cut off
        guide, n_areas = self.mask_area_guide(rgb, np.asarray(mask))
        contents: list = [frame(rgb), frame(guide)]
        n_img = 2
        lines = [
            "TASK: design stickers for this car. Image 1 is part of the car's flat livery texture sheet, as it is "
            "painted now.",
            f"Image 2 is the same picture with the {'areas' if n_areas > 1 else 'area'} for the stickers "
            f"outlined{' and numbered' if n_areas > 1 else ''} in magenta. Every sticker lies completely inside "
            "an outlined area, with a small margin to the outline, and makes good use of its space (lettering "
            "runs along a long, narrow area). The magenta marks are guides only - never draw them.",
        ]
        hints = st.up_hints(template, np.asarray(mask))
        if hints:
            lines.append("Which way is up (unless the request says otherwise): " + " ".join(hints))
        if box != (0, 0, W, H):
            contents.append(self._image_block(self.area_context_overview(rgb, box), self.CONTEXT_MAX))
            n_img += 1
            lines.append(
                f"Image {n_img} is the WHOLE livery scaled down, the cyan frame shows where Image 1 sits on it. "
                "Only for context: when the request refers to something on the car (\"in the same font as the "
                "driver name\"), find it here and match it.")
        refs = [(r, (label or "").strip()) for r, label in (references or []) if r is not None]
        if refs:
            first = n_img + 1
            for r, _label in refs:
                contents.append(self._image_block(r, self.REFERENCE_MAX))
                n_img += 1
            lines.append(
                "REFERENCE IMAGES from the user: "
                + ", ".join(f"reference {i + 1} = Image {first + i}" + (f" ({lb})" if lb else "")
                            for i, (_r, lb) in enumerate(refs))
                + ". Use them for whatever the request asks (a logo to reproduce exactly, a font, a style), without "
                "their background, lighting or reflections.")
        lines += [
            "",
            "STICKERS TO MAKE:",
            notes.strip() if notes and notes.strip() else "A fitting set of motorsport sponsor stickers.",
            "",
            "Return a transparent PNG with exactly the framing of Image 1: my app lays it on top of Image 1 without "
            "moving it. It holds ONLY the new stickers - none of the car's paint, stripes, existing logos or numbers, "
            "and no panel shapes. All the rest is fully transparent.",
        ]
        contents.append("\n".join(lines))

        long_side = max(full)
        sizes = ("1K", "2K") if long_side <= 1024 else ("2K",) if long_side <= 2048 else ("4K", "2K")
        print(f"[AIEngine] stickers: {n_areas} area(s), crop {box}, {aspect}")
        img = self._run_image_request(
            contents, self.build_sticker_system_instruction(), long_side, model_name, sizes=sizes, label="stickers",
            aspect_ratio=aspect, postprocess=lambda im: im.convert("RGBA"), background="transparent", models=models)
        if st.clear_share(img) < 0.02:
            raise RuntimeError("the AI sent a picture without a transparent background. Please try again.")
        if img.size != full:
            img = img.resize(full, Image.Resampling.LANCZOS)
        bw, bh = box[2] - box[0], box[3] - box[1]
        img = img.crop((off[0], off[1], off[0] + bw, off[1] + bh))
        img, copied = st.drop_copied(img, rgb.crop(box))
        if copied > 0:
            print(f"[AIEngine] stickers: removed livery paint the model copied ({copied:.0%} of what it drew)")
        sheet = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sheet.paste(img, box[:2])
        return sheet

    @staticmethod
    def refine_mock_livery(
        current_livery: Image.Image,
        annotated_livery: Optional[Image.Image] = None,
        notes: str = "",
        finish: str = "",
        iteration: int = 2,
        target_resolution: int = 4096,
    ) -> Image.Image:
        """
        Generates a visually refined test livery pattern for offline testing.
        """
        refined = current_livery.copy().resize((target_resolution, target_resolution), Image.Resampling.LANCZOS).convert("RGBA")
        draw = ImageDraw.Draw(refined)
        w, h = refined.size

        # Draw a dynamic revised accent banner
        banner_h = h // 16
        banner_y = (iteration * (h // 8)) % (h - banner_h)
        accent_color = (0, 220, 130, 230) if iteration % 2 == 0 else (255, 140, 0, 230)

        draw.rectangle(
            [0, banner_y, w, banner_y + banner_h],
            fill=accent_color,
        )

        # Draw revision label
        label_text = f"REV {iteration}: {notes[:30]}" if notes else f"REVISION {iteration}"
        center_x = w // 2
        draw.text(
            (center_x - 100, banner_y + banner_h // 4),
            label_text,
            fill=(255, 255, 255, 255),
        )

        return refined

    # ------------------------------------------------------------------
    # Wheel / rim textures
    # ------------------------------------------------------------------

    @staticmethod
    def build_tyre_system_instruction() -> str:
        return (
            "You are a race team's livery designer doing the tyre sidewall branding of a car in the racing simulator "
            "Automobilista 2. Image 1 is the tyre's flat texture sheet: the black rubber sidewall is the wide ring, "
            "seen from the side of the car (inner edge = against the rim, outer edge = the tread).\n\n"
            "SAME SHEET: return exactly the framing of Image 1 - my app lays your picture on top of it without "
            "moving it. Everything you draw sits inside the sidewall ring.\n\n"
            "LETTERING: it follows the curve of the ring, letters upright with their tops towards the outer edge, "
            "like the lettering on a real racing tyre. Brand names are spelled exactly as asked and never mirrored. "
            "Real brands look like their real logos. A brand name usually appears twice, on opposite sides of the "
            "ring. Coloured compound bands or rings run all the way around.\n\n"
            "ONLY THE NEW ARTWORK: return a transparent PNG holding only the new lettering, logos and bands, in flat "
            "solid colours. The rubber, its texture and the existing moulded lettering stay as they are: never "
            "redraw or copy them. No shading, gloss, tyre, wheel or scene."
        )

    def generate_tyre_layer(self, tyre_template: Image.Image, body_livery: Optional[Image.Image] = None,
                            prompt: str = "", model_name: Optional[str] = None) -> Image.Image:
        """Sidewall lettering / bands for TIREDIFF on a transparent sheet of the template's size (Nano Banana 3)."""
        from src.core import rims, stickers as st

        if not self.is_configured():
            raise ValueError("Gemini API key is not configured. Please enter it in Settings.")
        models = [m for m in self._models_to_try(model_name) if m in INTERACTIONS_AI_MODELS]
        if not models:
            raise RuntimeError("Tyre lettering needs Nano Banana 3 (gemini-nano-banana-3). Pick it in Settings.")
        guide = rims.tyre_guide(tyre_template)
        framed, aspect, off = self._pad_to_ratio(guide)
        contents: list = [framed]
        lines = ["TASK: brand this tyre's sidewall.", "- Image 1: the tyre's texture sheet (shown brightened)."]
        if body_livery is not None:
            contents.append(self._image_block(body_livery, 1536))
            lines.append("- Image 2: the car's livery, only for its colours and style. Never copy its artwork.")
        lines += ["", "REQUEST:", prompt.strip() if prompt and prompt.strip() else
                  "Racing tyre lettering in a colour that suits the livery.", "",
                  "Return a transparent PNG with exactly the framing of Image 1."]
        contents.append("\n".join(lines))
        img = self._run_image_request(
            contents, self.build_tyre_system_instruction(), max(framed.size), model_name, sizes=("2K", "1K", None),
            label="tyre", aspect_ratio=aspect, postprocess=lambda im: im.convert("RGBA"), background="transparent",
            models=models, thinking_level=str(config.get("ai_rim_thinking_level", DEFAULT_RIM_THINKING_LEVEL) or ""))
        if img.size != framed.size:
            img = img.resize(framed.size, Image.Resampling.LANCZOS)
        img = img.crop((off[0], off[1], off[0] + guide.width, off[1] + guide.height))
        if st.clear_share(img) < 0.02:
            raise RuntimeError("the AI sent a picture without a transparent background. Please try again.")
        img, copied = st.drop_copied(img, guide.convert("RGB"))
        if copied > 0:
            print(f"[AIEngine] tyre: removed rubber / old lettering the model copied ({copied:.0%} of what it drew)")
        if st.clear_share(img) > 0.9995:
            raise RuntimeError("the AI returned no lettering. Try e.g. 'yellow PIRELLI P ZERO lettering'.")
        return img.resize(tyre_template.size, Image.Resampling.LANCZOS) if img.size != tyre_template.size else img

    @staticmethod
    def build_rim_system_instruction(accents: bool = False) -> str:
        head = (
            "You are a race team's livery designer painting the wheel rims of a car in the racing simulator "
            "Automobilista 2. Image 1 is the rim's flat texture sheet in plain grey primer: the round rim face with "
            "its spokes in the middle, small separate parts (barrel, nuts, caps) around it. It is transparent where "
            "there is no rim: between the spokes and between the parts.\n\n"
            "SAME SHEET: return exactly the framing of Image 1. Every spoke, hole and part keeps its exact position, "
            "size and shape - my app lays your picture on top of Image 1 without moving it. Never add, remove or "
            "redesign spokes, and never paint over a hole. No tyre, car, scene or 3D view.\n\n"
            "ONLY PAINT: plain, flat paint colours. My app adds the rim's own grooves, bolts, shadows and highlights "
            "afterwards, so leave all shading out: white is pure #FFFFFF all over, not light grey. No gloss, "
            "reflections, metal texture, gradients that imitate light, dirt or brushed effects.\n\n"
            "DESIGN: what real teams do with rims - one strong main colour, a contrasting lip or lip stripe, "
            "coloured spokes or spoke edges, small lettering along the lip. The wheel spins, so repeat it evenly "
            "around the centre, unless the request asks for something one-off such as a single coloured spoke."
        )
        if accents:
            return head + (
                "\n\nACCENTS ONLY: the rim already has its base colour. Return a transparent PNG with only the added "
                "accents. All of the remaining rim is fully transparent: never repaint or copy the base colour.")
        return head + ("\n\nWHOLE RIM: paint every part of the sheet, up to its edges. Return a transparent PNG that "
                       "is see-through exactly where Image 1 is.")

    def generate_rim_layer(
        self,
        rim_template: Image.Image,
        body_livery: Optional[Image.Image] = None,
        prompt: str = "",
        base_colour: Optional[Tuple[int, int, int]] = None,
        accents_only: bool = False,
        model_name: Optional[str] = None,
    ) -> Image.Image:
        """
        Paints a rim: returns flat colours on a transparent sheet of the template's size (src/core/rims.py adds the
        rim's shading and keeps its holes).
        accents_only: just stripes / lettering / coloured spokes to go on top of `base_colour`, so the colour under
        them can still be changed for free. Needs Nano Banana 3, the only model with transparent output.
        """
        from src.core import rims, stickers as st

        if not self.is_configured():
            raise ValueError("Gemini API key is not configured. Please enter it in Settings.")
        models = None
        if accents_only:
            models = [m for m in self._models_to_try(model_name) if m in INTERACTIONS_AI_MODELS]
            if not models:
                raise RuntimeError("Accents need Nano Banana 3 (gemini-nano-banana-3). Pick it in Settings.")

        guide = rims.ai_guide(rim_template, base_colour) if accents_only and base_colour else rims.ai_guide(rim_template)
        if max(guide.size) < 1024:
            guide = guide.resize((1024, round(1024 * guide.height / guide.width)), Image.Resampling.LANCZOS)
        framed, aspect, off = self._pad_to_ratio(guide)
        contents: list = [framed]
        wish = prompt.strip() if prompt else ""
        if accents_only:
            lines = ["TASK: add accents to this rim.",
                     "- Image 1: the rim's texture sheet in its base colour (stays as it is)."]
        else:
            lines = ["TASK: paint this rim.", "- Image 1: the rim's texture sheet in grey primer."]
        if body_livery is not None:
            contents.append(self._image_block(body_livery, 1536))
            lines.append("- Image 2: the livery of the car these rims go on, as a flat texture sheet. Only for its "
                         "colours and style: never copy its panels or artwork onto the rim.")
        default = ("Accents that tie the rim to the livery, e.g. a lip stripe in its accent colour." if accents_only
                   else "Rims that match the livery like a professional race team would choose them.")
        lines += ["", "REQUEST (it decides the colours and the design):", wish or default, "",
                  "Return a transparent PNG with exactly the framing of Image 1."]
        contents.append("\n".join(lines))

        img = self._run_image_request(
            contents, self.build_rim_system_instruction(accents_only), max(framed.size), model_name,
            sizes=("2K", "1K", None), label="rim", aspect_ratio=aspect, postprocess=lambda im: im.convert("RGBA"),
            background="transparent", models=models,
            thinking_level=str(config.get("ai_rim_thinking_level", DEFAULT_RIM_THINKING_LEVEL) or ""))
        if img.size != framed.size:
            img = img.resize(framed.size, Image.Resampling.LANCZOS)
        img = img.crop((off[0], off[1], off[0] + guide.width, off[1] + guide.height))
        if not accents_only:
            return rims.fit_layer(img, rim_template)
        if st.clear_share(img) < 0.02:
            raise RuntimeError("the AI sent a picture without a transparent background. Please try again.")
        img, copied = st.drop_copied(img, guide.convert("RGB"))
        if copied > 0:
            print(f"[AIEngine] rim: removed base colour the model copied ({copied:.0%} of what it drew)")
        if st.clear_share(img) > 0.9995:
            raise RuntimeError("the AI returned no accents. Try describing them, e.g. 'thin red stripe on the lip'.")
        return img.resize(rim_template.size, Image.Resampling.LANCZOS) if img.size != rim_template.size else img

    # ------------------------------------------------------------------
    # Driver gear: helmet, visor, race suit, gloves, seatbelts
    # ------------------------------------------------------------------

    GEAR_PART_NOTES = {
        "HELMET": "the HELMET SHELL. The large islands are the shell (crown, sides, back, chin); small islands are "
                  "vents, spoilers, visor hinges and straps.",
        "VISOR": "the VISOR. Keep its tinted / clear glass look; designs normally go on a sponsor strip across the "
                 "top edge only.",
        "SUIT_BODY": "the TORSO of a fireproof race suit (front, back, collar, shoulders).",
        "SUIT_ARMS": "the SLEEVES / ARMS of a fireproof race suit.",
        "SUIT_LEGS": "the LEGS of a fireproof race suit.",
        "GLOVES": "the driver's GLOVES (backs of the hands, palms, fingers, cuffs).",
        "SEATBELTS": "the SEATBELTS / harness: straps, pads and metal buckles. Keep the buckles and adjusters metal; "
                     "straps are normally one strong colour with a small brand label.",
    }

    @staticmethod
    def build_gear_system_instruction() -> str:
        return (
            "You are an expert texture artist for racing-driver gear in the sim Automobilista 2. You repaint the "
            "flat UV texture sheets of a driver's helmet, visor, race suit, gloves and seatbelts. Image 1 is the "
            "existing texture of one of those parts: its islands (cut-out shapes) wrap onto the 3D model.\n\n"
            "RULES:\n"
            "1. UV LOCK: keep Image 1's layout exactly - every island keeps its size, shape and position; no added "
            "border, zoom, crop, rotation or mirroring. Paint inside the islands and leave the background between "
            "them as it is.\n"
            "2. KEEP THE MATERIAL: keep the detail baked into the sheet - stitching, seams, padding, fabric creases, "
            "ambient shading, vents, buckles - so the part still reads as 3D in game. Recolour that detail along "
            "with the new design instead of painting flat over it.\n"
            "3. TEXT AND LOGOS: never mirrored, upright on the part they sit on, crisp and the size of real "
            "embroidered sponsor patches.\n"
            "4. NO BAKED LIGHTING: no studio highlights, reflections or shadows beyond the sheet's own shading; the "
            "game lights the model.\n"
            "5. Output only the flat texture sheet - never a render of a helmet, a person or a scene."
        )

    def generate_gear(
        self,
        template: Image.Image,
        part: str,
        body_livery: Optional[Image.Image] = None,
        prompt: str = "",
        finished_parts: Optional[List[Tuple[str, Image.Image]]] = None,
        references: Optional[List[Image.Image]] = None,
        context: str = "",
        model_name: Optional[str] = None,
    ) -> Image.Image:
        """
        Repaints one driver-gear texture (part = a driver_gear slot key: HELMET, VISOR, SUIT_BODY, ...).
        body_livery     the car livery to match (optional)
        finished_parts  [(label, image)] parts of the same set already done, so the whole set matches
        references      inspiration pictures from the user (e.g. a photo of a real helmet design)
        context         extra facts, e.g. team and driver name
        The result has the template's size; its transparent areas stay transparent.
        """
        if not self.is_configured():
            raise ValueError("Gemini API key is not configured. Please enter it in Settings.")

        src = template.convert("RGBA")
        w, h = src.size
        side = max(w, h)
        flat = template_fit.flatten_template(src, background=(0, 0, 0))
        canvas = Image.new("RGB", (side, side), (0, 0, 0))   # non-square sheets are padded, never stretched
        canvas.paste(flat, (0, 0))
        sent = canvas.copy()
        sent.thumbnail((self.UPLOAD_MAX, self.UPLOAD_MAX), Image.Resampling.LANCZOS)

        contents: list = [sent]
        n = 1
        brief = prompt.strip() if prompt and prompt.strip() else (
            "A clean, professional race-gear design of its own, in the team's colours.")
        # The brief leads. The livery is only a colour guide: shown as "match it" the model copied its stripes,
        # numbers and shapes onto the suit (user report, 17 Dec 2026).
        lines = [
            f"TASK: Repaint this driver-gear texture sheet. It is {self.GEAR_PART_NOTES.get(part, 'part of the driver gear.')}",
            "",
            "--- DESIGN BRIEF (follow this first) ---",
            brief,
            "",
            "- Image 1: the texture to repaint (keep its exact layout and material detail).",
        ]
        if w != h:
            lines.append(f"  The real sheet is only the top {h * 100 // side}% of Image 1 - the black band below it "
                         "is padding: leave it black.")
        if body_livery is not None:
            body = body_livery.convert("RGB")
            body.thumbnail((768, 768), Image.Resampling.LANCZOS)   # enough to read colours from
            contents.append(body)
            n += 1
            lines.append(f"- Image {n}: the car's livery, for COLOURS ONLY. Take its main and accent colours (and at "
                         "most its main sponsor's logo). Do NOT copy its stripes, shapes, patterns, race number, "
                         "panel layout or graphics - real race suits and helmets have their own simpler design that "
                         "only shares the team colours. Where the brief disagrees, the brief wins.")
        for label, img in (finished_parts or [])[:2]:
            im = img.convert("RGB")
            im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            contents.append(im)
            n += 1
            lines.append(f"- Image {n}: the {label} of this same driver, already finished. Use the same design, "
                         "colours and logos so the whole set matches (its layout is different - don't copy that).")
        for img in (references or [])[:3]:
            im = img.convert("RGB")
            im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            contents.append(im)
            n += 1
            lines.append(f"- Image {n}: inspiration from the user - copy its design, colours and logos onto this "
                         "sheet, not its shape or layout.")
        if context.strip():
            lines += ["", context.strip()]
        lines += ["", "Output ONLY the repainted flat texture sheet with an identical layout to Image 1."]
        contents.append("\n".join(lines))

        alpha = src.getchannel("A")

        def post(img: Image.Image) -> Image.Image:
            out = img.convert("RGB").resize((side, side), Image.Resampling.LANCZOS)
            out, _ = template_fit.lock_to_template(out.convert("RGBA"), None, previous=canvas.convert("RGBA"),
                                                   do_clip=False, do_clean_edges=False)
            out = out.crop((0, 0, w, h)).convert("RGBA")
            if alpha.getextrema()[0] < 255:   # keep the template's transparent areas (visors)
                out.putalpha(alpha)
            return out

        return self._run_image_request(
            contents,
            self.build_gear_system_instruction(),
            side,
            model_name,
            sizes=("2K", "1K", None),
            label=f"driver gear ({part.lower()})",
            postprocess=post,
            thinking_level=str(config.get("ai_gear_thinking_level", DEFAULT_GEAR_THINKING_LEVEL) or ""),
        )

    @staticmethod
    def generate_mock_gear(template: Image.Image, body_livery: Optional[Image.Image] = None) -> Image.Image:
        """Offline fallback (no API key): colours the gear in the livery's main colour, keeping its shading."""
        from src.core.image_processor import ImageProcessor

        color = (200, 30, 40)
        if body_livery is not None:
            color = ImageProcessor.dominant_colors(body_livery, 1)[0]
        return ImageProcessor.tint_texture(template, color, 0.85, keep_highlights=False)
