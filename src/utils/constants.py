"""
Constants and application configuration defaults for AMS2 AI Livery Studio.
"""

from pathlib import Path
import os

# Application Info
APP_NAME = "AMS2 AI Livery Studio"
APP_VERSION = "1.1.0"
APP_ORGANIZATION = "SimModding"

# Gloss level -> BODY alpha value (0-255) for normal paint on a normal ("Default") base livery.
# In AMS2 the BODY texture's alpha channel is the "paint fx" mask (see any car's _dist.xml).
#   Default base:          255 = regular glossy paint, lower = less shine.
#   Matte / *Metallic base: the OTHER way round - BLACK (0) = full matte / metallic effect, WHITE = regular gloss
#                          (Reiza forum community tests). The installer uses 0 for Paint pixels on those bases
#                          (src/core/finish_maps.py) - this table is not used there.
# Chrome is not an alpha thing at all: it comes from the FRESNEL map (black = chrome), which the Paint Editor's
# layer finishes produce. See src/core/finish_maps.py.
FINISH_ALPHA_MAP = {
    "Gloss": 255,
    "Semi-Gloss": 210,
    "Satin": 170,
    "Matte": 80,
}

# Older names (saved configs, exported ZIP notes, tests) -> current names
FINISH_ALIASES = {
    "Full Gloss": "Gloss",
    "Chrome": "Gloss",
    "Metallic": "Semi-Gloss",
}

DEFAULT_FINISH = "Gloss"


def normalize_finish(name: str) -> str:
    """Maps any finish name (current or legacy, any case) onto a key of FINISH_ALPHA_MAP."""
    if not name:
        return DEFAULT_FINISH
    for key in FINISH_ALPHA_MAP:
        if key.lower() == name.strip().lower():
            return key
    for old, new in FINISH_ALIASES.items():
        if old.lower() == name.strip().lower():
            return new
    return DEFAULT_FINISH

# Texture Resolution
DEFAULT_RESOLUTION = 4096  # Standard 4K livery texture

# UI Preview image spec for AMS2.
# The car _dist.xml files say "(2048 x 600 px)", but the game shows the preview in a ~8:3 frame: 2048x600 images
# come out stretched vertically (cars look squashed from the sides). Previews in published skin packs that look
# right in game are 2048x768 / 2048x760, DXT5 with a transparent background - so that is what we build.
PREVIEW_WIDTH = 2048
PREVIEW_HEIGHT = 768
PREVIEW_DDS_FORMAT = "BC3_UNORM"  # DXT5: keeps the transparent background (DXT1 has no usable alpha)

# Texture slots the studio knows how to build, keyed by the AMS2 <TEXTURE NAME="..."> value.
# Specs come straight from the car _dist.xml files shipped with AMS2:
#   BODY          - 4096 x 4096, DXT5 with MIPs (alpha channel = paint fx)
#   WHEELDIFF     - rim_diff      - Wheel rim texture            - 1024 x 1024, DXT1 with MIPs
#   WHEELBLURDIFF - rim_blur_diff - Wheel rim (spinning) texture - 1024 x 1024, DXT5 with MIPs
#   TIREDIFF      - tire_diff     - Tyre sidewall branding       - 1024 x 1024, DXT1 with MIPs (292 of 307 cars)
TEXTURE_SPECS = {
    "BODY": {"file": "body", "size": 4096, "format": "BC3_UNORM", "label": "Body Livery"},
    "WHEELDIFF": {"file": "wheel_diff", "size": 1024, "format": "BC1_UNORM", "label": "Wheel Rim"},
    "WHEELBLURDIFF": {"file": "wheel_blur_diff", "size": 1024, "format": "BC3_UNORM", "label": "Wheel Rim (Blur / Spinning)"},
    "TIREDIFF": {"file": "tire_diff", "size": 1024, "format": "BC1_UNORM", "label": "Tyre (Sidewall)"},
}
WHEEL_TEXTURE_NAMES = ["WHEELDIFF", "WHEELBLURDIFF", "TIREDIFF"]

# Body finish maps (chrome / sticker / matte areas - see src/core/finish_maps.py). Written only when a livery uses
# chrome. Kept out of TEXTURE_SPECS on purpose: they are generated from the Paint Editor's layer finishes, never
# loaded back in as editable textures.
#   SPEC    - specular map  - 4096 x 4096, DXT5 with MIPs
#   FRESNEL - fresnel map (black = chrome) - 4096 x 4096, DXT1 with MIPs
FINISH_TEXTURE_SPECS = {
    "SPEC": {"file": "body_spec", "size": 4096, "format": "BC3_UNORM", "label": "Specular map"},
    "FRESNEL": {"file": "body_fresnel", "size": 4096, "format": "BC1_UNORM", "label": "Fresnel (chrome) map"},
}
FINISH_TEXTURE_NAMES = list(FINISH_TEXTURE_SPECS)

DEFAULT_BASE_LIVERY = "Default"

# Reference Image Roles
REFERENCE_ROLES = [
    "Color Palette / Theme",
    "Graphic Pattern / Accents",
    "Sponsor / Decal",
]

# Supported Input File Extensions
SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tga", ".psd", ".webp"}
SUPPORTED_ARCHIVE_EXTS = {".zip"}
SUPPORTED_LIVERY_INSTALL_EXTS = {".dds", ".png", ".jpg", ".jpeg", ".bmp", ".tga", ".webp"}

# File dialog filter for anything the studio can open as a texture / template
IMAGE_OPEN_FILTER = (
    "Images & Templates (*.png *.jpg *.jpeg *.bmp *.tga *.webp *.psd *.dds);;"
    "PNG (*.png);;DDS Textures (*.dds);;Photoshop (*.psd);;All Files (*.*)"
)

# External Tools
TEXCONV_DOWNLOAD_URL = (
    "https://github.com/microsoft/DirectXTex/releases/latest/download/texconv.exe"
)

# AI Models
# Nano Banana 3 (gemini-nano-banana-3, Dec 2026) is the main model. It goes through the Interactions API (v1beta) -
# see INTERACTIONS_AI_MODELS - which adds PNG output, transparent backgrounds and multi-turn editing that continues
# the previous request (previous_interaction_id). Nano Banana 2.1 and the older IDs stay as fallbacks if a key
# can't reach it (paid tier only); they use generate_content and every refinement starts from scratch.
DEFAULT_AI_MODEL = "gemini-nano-banana-3"
FALLBACK_AI_MODEL = "gemini-3-pro-image"
AVAILABLE_AI_MODELS = [
    "gemini-nano-banana-3",
    "gemini-nano-banana-2.1",
    "gemini-3.1-flash-image",
    "gemini-3-pro-image",
    "gemini-3.1-flash-image-preview",
    "gemini-3-pro-image-preview",
    "gemini-2.5-flash-image",
]
# Models that were the default in earlier versions. A saved config still pointing at one of these is moved to
# DEFAULT_AI_MODEL on load (a model the user picked on purpose that isn't in this list is left alone).
PREVIOUS_DEFAULT_AI_MODELS = {"gemini-nano-banana-2.1", "gemini-3.1-flash-image", "gemini-3.1-flash-image-preview",
                              "gemini-2.5-flash-image"}
# Models sent through the Interactions API (client.interactions.create on v1beta) instead of generate_content.
# PNG output is v1beta-only (v1 answers 400 "image/png ... available in v1beta" - checked 9 Dec 2026).
INTERACTIONS_AI_MODELS = {"gemini-nano-banana-3"}

# Google Search grounding for image requests (config key `ai_search_types`): "web" = Google Web Search,
# "image" = Google Image Search (Nano Banana 3 / 2.1 / Gemini 3.1 Flash Image). [] = no search tool.
# Off by default since 10 Dec 2026 (it roughly doubles the time per request); the "Look up real logos" tick box
# turns it on (SEARCH_ON_TYPES).
DEFAULT_SEARCH_TYPES: list = []
SEARCH_ON_TYPES = ["web", "image"]
# Bumped when AI defaults change for settings the app has no UI for: saved configs get the new defaults once.
AI_DEFAULTS_VERSION = 2


# Auto-discovery for AMS2 Overrides Path across Steam libraries and Documents
def get_default_ams2_path() -> Path:
    import string

    candidates = []
    # 1. Search Steam library paths across all active system drive letters
    for letter in string.ascii_uppercase:
        drive_path = f"{letter}:\\"
        if not os.path.exists(drive_path):
            continue
        candidates.extend([
            Path(f"{letter}:/SteamLibrary/steamapps/common/Automobilista 2/Vehicles/Textures/CustomLiveries/Overrides"),
            Path(f"{letter}:/Program Files (x86)/Steam/steamapps/common/Automobilista 2/Vehicles/Textures/CustomLiveries/Overrides"),
            Path(f"{letter}:/Program Files/Steam/steamapps/common/Automobilista 2/Vehicles/Textures/CustomLiveries/Overrides"),
            Path(f"{letter}:/Steam/steamapps/common/Automobilista 2/Vehicles/Textures/CustomLiveries/Overrides"),
            Path(f"{letter}:/Games/Steam/steamapps/common/Automobilista 2/Vehicles/Textures/CustomLiveries/Overrides"),
            Path(f"{letter}:/Games/Automobilista 2/Vehicles/Textures/CustomLiveries/Overrides"),
        ])

    # 2. Documents folder fallback
    user_profile = os.environ.get("USERPROFILE", os.path.expanduser("~"))
    candidates.append(
        Path(user_profile)
        / "Documents"
        / "Automobilista 2"
        / "Vehicles"
        / "Textures"
        / "CustomLiveries"
        / "Overrides"
    )

    # First preference: any existing directory that actually contains car folders
    for cand in candidates:
        if cand.exists():
            try:
                sub_count = sum(1 for _ in cand.iterdir())
                if sub_count > 0:
                    return cand
            except Exception:
                pass

    # Second preference: any directory that exists
    for cand in candidates:
        if cand.exists():
            return cand

    return candidates[0]

