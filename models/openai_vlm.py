from __future__ import annotations

import io
import base64
from typing import List

from PIL import Image
from openai import OpenAI


# MiniGrid action space (kept local to avoid envs/ coupling)
_MINIGRID_ACTIONS = ["move forward", "turn left", "turn right", "pick up", "toggle"]


def _pil_to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/{fmt.lower()};base64,{b64}"


def suggest_action(
    client: OpenAI,
    pil_img: Image.Image,
    past_actions: List[str],
    *,
    model: str = "gpt-4o",
    max_output_tokens: int = 16,
) -> str:
    """Given a MiniGrid image, return the next action string."""
    img = pil_img.convert("RGB")
    if max(img.size) > 512:
        img.thumbnail((512, 512), Image.BILINEAR)

    system = (
        "You are a planner for a 5x5 MiniGrid world.\n"
        "Allowed actions: ['move forward','turn left','turn right','pick up','toggle'].\n"
        "Goal: reach the green goal square.\n"
        "Return ONLY a single action from the allowed list.\n"
        "No punctuation, no explanations."
    )
    user = (
        "Given this MiniGrid image, choose the next action.\n"
        f"Past actions: {past_actions}\n"
        "Answer with exactly one allowed action."
    )

    img_url = _pil_to_data_url(img)
    resp = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": [{"type": "input_text", "text": system}]},
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": img_url},
                    {"type": "input_text", "text": user},
                ],
            },
        ],
        temperature=0,
        max_output_tokens=max_output_tokens,
    )

    raw = (resp.output_text or "").strip().lower()
    for a in _MINIGRID_ACTIONS:
        if raw == a or a in raw:
            return a
    return ""


def complete_text(
    prompt: str,
    *,
    model: str = "gpt-4.1-mini",
    max_output_tokens: int = 256,
) -> str:
    """Text-only completion via OpenAI."""
    client = OpenAI()
    resp = client.responses.create(
        model=model,
        input=[{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
        temperature=0,
        max_output_tokens=max_output_tokens,
    )
    return (resp.output_text or "").strip()
