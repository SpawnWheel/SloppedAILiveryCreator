"""
AI Generation Engine integrating Google Gemini multimodal image generation
(Nano Banana 2.1 by default; Gemini 3.1 Flash Image / Gemini 3 Pro Image as fallbacks).
"""

import io
import re
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from src.core import template_fit
from src.core.config import config
from src.utils.constants import AVAILABLE_AI_MODELS, DEFAULT_AI_MODEL, DEFAULT_SEARCH_TYPES, FALLBACK_AI_MODEL

# Thinking level for every livery / panel / refinement / wheel request (config: ai_thinking_level).
# Nano Banana 2.1 has minimal / medium (API default) / high; Gemini 3.1 Flash Image has minimal / high. HIGH made a
# big difference for the screenshot green-screen (15 Oct 2026). Slower per request, same number of requests.
DEFAULT_THINKING_LEVEL = "HIGH"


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
    "is empty background. The thin grey lines inside the panels are the 3D mesh - they show how the surface curves; "
    "paint over them so none remain. Black placeholder digits mark where the race number goes. Paint each panel "
    "right up to its edge - no border, outline or dark line around or between panels."
)

# Openings (light housings, vents, filler caps...) must stay open so the real geometry behind them shows in game.
OPEN_HOLES_RULES = (
    "OPEN HOLES / CUT-OUTS: small closed shapes inside a panel with no mesh lines running through them (light "
    "housings, vents, intakes, filler caps, handles) are openings. Paint up to their edge and leave them unpainted."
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

RULES = (LAYOUT_LOCK_RULES, ORIENTATION_RULES, OPEN_HOLES_RULES, SYMMETRY_RULES, FLAT_COLOUR_RULES)
_RULE_MARKERS = ("GEOMETRY LOCK", "ARTWORK ORIENTATION (", "OPEN HOLES / CUT-OUTS", "LEFT/RIGHT SYMMETRY (",
                 "NO BAKED LIGHTING")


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

    def __init__(self, api_key: Optional[str] = None):
        self._api_key = api_key or config.api_key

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
        using Gemini 3.1 Flash Image / Gemini 3 Pro Image multimodal generation.
        Returns a 4K (4096 x 4096) RGBA PIL Image.
        """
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
            extra = [r for r in extra if r not in (LAYOUT_LOCK_RULES, ORIENTATION_RULES, OPEN_HOLES_RULES)]
        if extra:
            effective_prompt += "\n\n" + "\n".join(extra)
        contents.append(effective_prompt)

        post = None
        if prep is not None:
            out_size = template_fit.sheet_size(prep.original_size, target_resolution)  # short side = game res
            post = lambda img: template_fit.restore_geometry(img.convert("RGBA"), prep, out_size)  # noqa: E731

        result = self._run_image_request(
            contents, effective_system_instruction, target_resolution, model_name, label="livery",
            aspect_ratio=aspect, postprocess=post,
        )
        self.last_notes = []
        if wireframe is not None and config.get("orientation_pass", True):
            result = self.fix_rotated_panels(result, wireframe, references,
                                             self._design_brief(prompt or effective_prompt), model_name)
        return result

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
    ) -> Image.Image:
        """
        Sends one multimodal request, walking through models and output sizes until an image comes back.
        Size fallback happens at request time (4K -> 2K -> model default), so models that reject 4K still work.
        Thinking: config `ai_thinking_level` (default HIGH - the API's own default is lower, which makes the model
        follow complex instructions less carefully). "" = leave it to the API.
        Search: config `ai_search_types` (default web + image) adds the Google Search tool with Web Search and
        Image Search, so the model can look up real sponsor logos, team colours and reference photos.
        A model that refuses either setting gets the same request again without it.
        """
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self._api_key)
        errors: List[str] = []
        thinking = self.thinking_level()
        search = self.search_types()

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

        for current_model in self._models_to_try(model_name):
            use_thinking = bool(thinking)
            use_search = bool(search)
            for size_opt in sizes:
                try:
                    print(f"[AIEngine] {label}: {current_model} @ {size_opt or 'default'}, "
                          f"thinking {thinking if use_thinking else 'model default'}, "
                          f"search {'+'.join(search) if use_search else 'off'}...")
                    response = None
                    for _ in range(3):  # at most: as asked, minus a refused setting, minus the other
                        try:
                            response = client.models.generate_content(
                                model=current_model, contents=contents,
                                config=make_config(size_opt, use_thinking, use_search),
                            )
                            break
                        except Exception as e:
                            m = str(e)
                            # this model refused a setting itself (no image was made): same request without it
                            if use_search and refused(m, "search", "tool", "grounding"):
                                print(f"[AIEngine] {current_model} refused Google Search ({m[:120]}) - sending without")
                                use_search = False
                            elif use_thinking and refused(m, "think"):
                                print(f"[AIEngine] {current_model} refused the thinking level ({m[:120]}) - sending without")
                                use_thinking = False
                            else:
                                raise
                    if response is None:
                        raise RuntimeError("request kept being refused")
                    self._log_grounding(response, label)
                    img, info = self._extract_image(response)
                    if img is not None:
                        print(f"[AIEngine] {label}: got {img.size} from {current_model}")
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
            "upside-down text or painted-over openings, fix them while you are at it."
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
    ) -> Image.Image:
        """
        Refines an existing 2D livery texture map using Gemini multimodal generation
        guided by user hand-drawn annotations and refinement notes.
        Returns a 4K (4096 x 4096) RGBA PIL Image.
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

        # 2. Current Livery (preserve full 4K resolution)
        curr_copy = current_livery.copy().convert("RGB")
        if max(curr_copy.size) > 4096:
            curr_copy.thumbnail((4096, 4096), Image.Resampling.LANCZOS)
        contents.append(curr_copy)
        curr_idx = len(contents)
        prompt_parts.append(f"- Image {curr_idx}: Current Livery Texture Sheet (Base design to be modified).")

        # 3. Annotated Markup (preserve full 4K resolution)
        if annotated_livery is not None:
            annot_copy = annotated_livery.copy().convert("RGB")
            if max(annot_copy.size) > 4096:
                annot_copy.thumbnail((4096, 4096), Image.Resampling.LANCZOS)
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

        return self._run_image_request(
            contents, system_instruction, target_resolution, model_name, label="refinement"
        )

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
    def build_wheel_system_instruction() -> str:
        return (
            "You are an expert automotive texture artist for the racing simulator Automobilista 2.\n"
            "You repaint WHEEL RIM texture maps (rim_diff). The first image is the car's existing rim texture/template: "
            "a flat UV texture sheet containing the rim face, spokes, lip, centre-lock nut and bolt details.\n\n"
            "MANDATORY RULES:\n"
            "1. Keep EXACTLY the same UV layout, shapes, positions and scale as the rim template. Do not move, add or remove spokes, holes or islands.\n"
            "2. Only change colours, finish and small decals (e.g. rim manufacturer logo, a pin-stripe on the lip).\n"
            "3. Preserve the template's shading, highlights, ambient occlusion and machined detail so the rim still reads as 3D in game.\n"
            "4. Keep transparent / black background areas of the template the same.\n"
            "5. Output a flat 1:1 texture sheet only. Never render a 3D wheel, tyre, car or scene."
        )

    def generate_wheel(
        self,
        rim_template: Image.Image,
        body_livery: Optional[Image.Image] = None,
        prompt: str = "",
        is_blur: bool = False,
        target_resolution: int = 1024,
        model_name: Optional[str] = None,
    ) -> Image.Image:
        """Repaints a rim texture (rim_diff / rim_blur_diff) to match the body livery and the user's prompt."""
        if not self.is_configured():
            raise ValueError("Gemini API key is not configured. Please enter it in Settings.")

        contents: list = []
        tpl = template_fit.flatten_template(rim_template)
        contents.append(tpl)
        lines = [
            "TASK: Repaint this wheel rim texture sheet.",
            "- Image 1: the rim texture to repaint (keep its exact layout and shading).",
        ]
        if body_livery is not None:
            body = body_livery.convert("RGB")
            body.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
            contents.append(body)
            lines.append("- Image 2: the car's body livery. Pick rim colours that complement it (main colour, accent colour or a neutral like gloss black / gunmetal / gold as appropriate).")
        if is_blur:
            lines.append("NOTE: this is the MOTION-BLUR version of the rim shown when the wheel spins fast. Keep it soft and blurred - just recolour it consistently.")
        lines.append("")
        lines.append("--- STYLE REQUEST ---")
        lines.append(prompt.strip() if prompt and prompt.strip() else "Colour the rims to match the livery in a clean, professional motorsport style.")
        lines.append("")
        lines.append("Output ONLY the repainted flat rim texture with an identical layout to Image 1.")
        contents.append("\n".join(lines))

        alpha = rim_template.convert("RGBA").getchannel("A")

        def post(img: Image.Image) -> Image.Image:
            out = self._finalize_image(img, target_resolution)
            out, _ = template_fit.lock_to_template(out, None, previous=tpl, do_clip=False)
            if alpha.getextrema()[0] < 255:  # keep the template's transparent areas
                out.putalpha(alpha.resize(out.size))
            return out

        return self._run_image_request(
            contents,
            self.build_wheel_system_instruction(),
            target_resolution,
            model_name,
            sizes=("2K", "1K", None),
            label="wheel rim",
            postprocess=post,
        )

    @staticmethod
    def generate_mock_wheel(
        rim_template: Image.Image, body_livery: Optional[Image.Image] = None, target_resolution: int = 1024
    ) -> Image.Image:
        """Offline fallback: tints the rim template with the livery's main colour."""
        from src.core.image_processor import ImageProcessor

        color = (40, 40, 44)
        if body_livery is not None:
            color = ImageProcessor.dominant_colors(body_livery, 1)[0]
        tinted = ImageProcessor.tint_texture(rim_template, color, 0.9)
        return tinted.resize((target_resolution, target_resolution), Image.Resampling.LANCZOS)
