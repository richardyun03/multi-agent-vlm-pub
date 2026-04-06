from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from envs.ai2thor_env import ALLOWED_ACTIONS, DEFAULT_ROTATION_DEGREES


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Robustly extract the first JSON object from model output."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def sanitize_action(
    action_dict: Optional[Dict[str, Any]],
    visible_objects: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Enforce allowed actions and validate objectId when required."""
    visible_ids = {o["objectId"] for o in visible_objects if o.get("objectId")}
    fallback = {"action": "RotateRight", "args": {"degrees": DEFAULT_ROTATION_DEGREES}}

    if not isinstance(action_dict, dict):
        return fallback

    action = action_dict.get("action")
    args = action_dict.get("args", {}) or {}
    if action not in ALLOWED_ACTIONS:
        return fallback

    clean_args: Dict[str, Any] = {}
    if action == "MoveAhead":
        if "moveMagnitude" in args:
            clean_args["moveMagnitude"] = float(args["moveMagnitude"])
    elif action in ["RotateLeft", "RotateRight"]:
        if "degrees" in args:
            clean_args["degrees"] = int(args["degrees"])
    elif action in ["LookUp", "LookDown"]:
        if "degrees" in args:
            clean_args["degrees"] = int(args["degrees"])
    elif action in ["PickupObject", "OpenObject", "CloseObject"]:
        obj_id = args.get("objectId")
        if obj_id in visible_ids:
            clean_args["objectId"] = obj_id
        else:
            return fallback

    return {"action": action, "args": clean_args}


def build_feedback(step_log: Dict[str, Any], max_chars: int = 240) -> str:
    """Compact feedback string for the planner at the next timestep."""
    if not step_log:
        return "none"

    success = step_log.get("lastActionSuccess", True)
    err = (step_log.get("errorMessage") or "").strip()
    cmd = step_log.get("cmd", {})

    if success and not err:
        return "none"

    fb = f"last_action_failed: {not success}; last_cmd: {cmd}; error: {err}"
    if len(fb) > max_chars:
        fb = fb[:max_chars] + "..."
    return fb
