from __future__ import annotations

import json
from typing import Any, Dict, List

from PIL import Image


DEFAULT_MOVE_MAGNITUDE = 0.25
DEFAULT_ROTATION_DEGREES = 90
DEFAULT_HORIZON_STEP = 30
DEFAULT_TARGET_OBJECT_TYPE = "Mug"
DEFAULT_SCENES = [f"FloorPlan{i}" for i in range(1, 11)]

ALLOWED_ACTIONS = [
    "MoveAhead",
    "RotateLeft",
    "RotateRight",
    "LookUp",
    "LookDown",
    "PickupObject",
    "OpenObject",
    "CloseObject",
]


def event_frame_to_pil(event) -> Image.Image:
    return Image.fromarray(event.frame).convert("RGB")


def summarize_visible_objects(
    event_metadata: Dict[str, Any], max_objects: int = 30
) -> List[Dict[str, Any]]:
    objs = event_metadata.get("objects", [])
    vis: List[Dict[str, Any]] = []
    for o in objs:
        if not o.get("visible", False):
            continue
        vis.append(
            {
                "objectId": o.get("objectId"),
                "objectType": o.get("objectType"),
                "distance": round(float(o.get("distance", 999)), 3)
                if o.get("distance") is not None
                else None,
                "pickupable": bool(o.get("pickupable", False)),
                "openable": bool(o.get("openable", False)),
                "isOpen": o.get("isOpen", None),
                "toggleable": bool(o.get("toggleable", False)),
                "isToggled": o.get("isToggled", None),
                "receptacle": bool(o.get("receptacle", False)),
            }
        )
        if len(vis) >= max_objects:
            break
    return vis


def agent_pose_string(event_metadata: Dict[str, Any]) -> str:
    a = event_metadata.get("agent", {})
    pos = a.get("position", {})
    rot = a.get("rotation", {})
    hor = a.get("cameraHorizon", None)

    def _f(x):
        return 0.0 if x is None else float(x)

    return (
        f"pos=({_f(pos.get('x')):.2f},{_f(pos.get('y')):.2f},{_f(pos.get('z')):.2f}) "
        f"rot=({rot.get('x')},{rot.get('y')},{rot.get('z')}) horizon={hor}"
    )


def inventory_string(event_metadata: Dict[str, Any]) -> str:
    inv = event_metadata.get("inventoryObjects", [])
    if not inv:
        return "[]"
    return "[" + ", ".join([f"{x.get('objectType')}|{x.get('objectId')}" for x in inv]) + "]"


def controller_step(controller, cmd: Dict[str, Any], *, agent_id: int = 0):
    action = cmd["action"]
    args = dict(cmd.get("args", {}) or {})

    if action == "MoveAhead" and "moveMagnitude" not in args:
        args["moveMagnitude"] = DEFAULT_MOVE_MAGNITUDE
    if action in ["RotateLeft", "RotateRight"] and "degrees" not in args:
        args["degrees"] = DEFAULT_ROTATION_DEGREES
    if action in ["LookUp", "LookDown"] and "degrees" not in args:
        args["degrees"] = DEFAULT_HORIZON_STEP

    return controller.step(action=action, agentId=agent_id, **args)


def is_success(event_metadata: Dict[str, Any], target_object_type: str) -> bool:
    inv = event_metadata.get("inventoryObjects", [])
    for o in inv:
        if o.get("objectType") == target_object_type:
            return True
    return False


def shaped_reward(
    event_metadata: Dict[str, Any],
    target_object_type: str,
    *,
    success_reward: float = 1.0,
    max_dist: float = 5.0,
    proximity_weight: float = 0.3,
) -> float:
    """
    Dense reward signal for pickup tasks.

    Returns:
      success_reward          if the target is in inventory (task complete).
      proximity_weight * (1 - dist/max_dist)  if target is visible but not held.
                              Scales from ~0.3 (at max_dist) to ~0.3 (at dist=0).
      0.0                     if target is not visible.

    The proximity component gives the value head a gradient signal across
    the entire approach trajectory, not just at the final pickup step.
    Keeps success_reward >> proximity so the agent still prefers pickup.

    Args:
        event_metadata:    metadata dict from event.events[agent_id].metadata
        target_object_type: e.g. "Mug"
        success_reward:    reward on successful pickup (default 1.0)
        max_dist:          distance at which proximity reward saturates to 0
        proximity_weight:  max proximity reward (should be < success_reward)
    """
    # Success: target in inventory
    if is_success(event_metadata, target_object_type):
        return success_reward

    # Proximity: target visible but not yet picked up
    for obj in event_metadata.get("objects", []):
        if obj.get("objectType") != target_object_type:
            continue
        if not obj.get("visible", False):
            continue
        dist = obj.get("distance")
        if dist is None:
            return proximity_weight * 0.5  # visible but no distance info
        proximity = max(0.0, 1.0 - float(dist) / max_dist)
        return proximity_weight * proximity

    return 0.0
