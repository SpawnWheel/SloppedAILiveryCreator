"""
What the AI requests of this session cost (since the app was opened), worked out from the token counts Google returns
with every answer and Google's list prices. An estimate: the Google bill is the exact figure.
"""

import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

# USD per 1M tokens: (input, text + thinking output, image output). https://ai.google.dev/gemini-api/docs/pricing,
# standard tier, checked 31 Dec 2026. A model that isn't listed is counted, but shown without a price.
PRICES = {
    "gemini-nano-banana-3": (1.50, 7.50, 30.0),
    "gemini-nano-banana-2.1": (1.50, 7.50, 30.0),
    "gemini-3.1-flash-image": (0.50, 3.0, 60.0),
    "gemini-3-pro-image": (2.0, 12.0, 120.0),
    "gemini-2.5-flash-image": (0.30, 2.50, 30.0),
    "gemini-3-flash-preview": (0.50, 3.0, 0.0),
}


@dataclass
class Request:
    what: str
    model: str
    cost: Optional[float]        # None = no answer, or a model without a known price
    searches: int = 0
    answered: bool = True
    at: float = field(default_factory=time.time)


def _n(value) -> int:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def _list(value) -> list:
    return list(value) if isinstance(value, (list, tuple)) else []


def _is_image(modality) -> bool:
    return str(getattr(modality, "value", modality) or "").lower().endswith("image")


def price(model: str, tokens_in: int, text_out: int, image_out: int) -> Optional[float]:
    p = PRICES.get((model or "").replace("models/", "")) or PRICES.get((model or "").replace("-preview", ""))
    if p is None:
        return None
    return (tokens_in * p[0] + text_out * p[1] + image_out * p[2]) / 1e6


class SessionCosts:
    """Thread-safe: requests are recorded from the worker threads, the window reads it with a timer."""

    def __init__(self):
        self._lock = threading.Lock()
        self._what = threading.local()
        self.requests: List[Request] = []

    # -------------------------------------------------------------- recording (never raises: it must not cost a result)
    def doing(self, what: str) -> None:
        """Name for the requests this thread sends next ("livery layers", "stickers", ...)."""
        self._what.name = what

    def _add(self, model: str, cost: Optional[float], searches: int = 0, answered: bool = True) -> None:
        with self._lock:
            self.requests.append(Request(getattr(self._what, "name", "") or "request", str(model), cost, searches, answered))

    def interaction(self, model: str, answer) -> None:
        """An Interactions API answer (Nano Banana 3)."""
        try:
            u = getattr(answer, "usage", None)
            if u is None:
                self._add(model, None)
                return
            image = sum(_n(getattr(m, "tokens", 0)) for m in _list(getattr(u, "output_tokens_by_modality", None))
                        if _is_image(getattr(m, "modality", None)))
            text = max(0, _n(getattr(u, "total_output_tokens", 0)) - image) + _n(getattr(u, "total_thought_tokens", 0))
            tokens_in = _n(getattr(u, "total_input_tokens", 0))
            searches = sum(_n(getattr(g, "count", 0)) for g in _list(getattr(u, "grounding_tool_count", None)))
            self._add(model, price(model, tokens_in, text, image), searches)
        except Exception as e:
            print(f"[Costs] not counted: {e}")

    def content(self, model: str, answer) -> None:
        """A generate_content answer (older image models, screenshot helpers)."""
        try:
            u = getattr(answer, "usage_metadata", None)
            if u is None:
                self._add(model, None)
                return
            image = sum(_n(getattr(m, "token_count", 0)) for m in _list(getattr(u, "candidates_tokens_details", None))
                        if _is_image(getattr(m, "modality", None)))
            text = max(0, _n(getattr(u, "candidates_token_count", 0)) - image) + _n(getattr(u, "thoughts_token_count", 0))
            self._add(model, price(model, _n(getattr(u, "prompt_token_count", 0)), text, image))
        except Exception as e:
            print(f"[Costs] not counted: {e}")

    def no_answer(self, model: str) -> None:
        """A request that timed out: Google may still bill it, and nobody tells us how much."""
        self._add(model, None, answered=False)

    # -------------------------------------------------------------- reading
    def snapshot(self) -> List[Request]:
        with self._lock:
            return list(self.requests)

    def summary(self) -> str:
        r = self.snapshot()
        total = sum(x.cost or 0 for x in r)
        n = len(r)
        lost = sum(not x.answered for x in r)
        text = f"AI this session: ≈ ${total:.2f} · {n} request{'' if n == 1 else 's'}"
        return text + (f" ({lost} without an answer)" if lost else "")

    def details(self) -> str:
        r = self.snapshot()
        lines = [f"{time.strftime('%H:%M', time.localtime(x.at))}  {x.what}: "
                 + (f"${x.cost:.3f}" if x.cost is not None else "no answer, may still be billed" if not x.answered
                    else f"price not known ({x.model})") for x in r[-15:]]
        if len(r) > 15:
            lines.insert(0, f"... {len(r) - 15} earlier")
        searches = sum(x.searches for x in r)
        if searches:
            lines.append(f"Google searches: {searches} (not in the total: 5,000 a month are free, then $14 per 1,000)")
        lines.append(("\n" if r else "") + "An estimate from Google's list prices, counted since the app was opened.\n"
                     "Your Google bill is the exact figure.")
        return "\n".join(lines)


costs = SessionCosts()
