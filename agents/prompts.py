from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from envs.ai2thor_env import ALLOWED_ACTIONS as _AI2THOR_ACTIONS


def build_abstractor_prompt(
    target_object_type: str,
    visible_objects: List[Dict[str, Any]],
    agent_pose: str,
    inventory: str,
) -> str:
    """VLM state-abstraction prompt for AI2-THOR."""
    return (
        "You are an embodied agent state summarizer for AI2-THOR.\n"
        "Given the egocentric RGB view plus a list of visible objects, produce a compact state summary for planning.\n\n"
        "Task:\n"
        f"- The goal is to pick up an object of type '{target_object_type}'.\n\n"
        "Return EXACTLY these fields, one per line:\n"
        "scene_summary: <one short sentence>\n"
        "agent_pose: <copy the provided agent_pose>\n"
        "inventory: <copy the provided inventory>\n"
        "target_visible: yes|no|unknown\n"
        "best_target_objectId: <objectId from visible list or 'none'>\n"
        "obstacles_ahead: clear|blocked|unknown\n"
        "notes: <very short>\n\n"
        f"agent_pose: {agent_pose}\n"
        f"inventory: {inventory}\n"
        f"visible_objects: {json.dumps(visible_objects)}\n"
    )


PLANNER_SYSTEM = (
    "You are a low-level action planner controlling an AI2-THOR agent.\n"
    "You are called once per timestep.\n"
    "You must output EXACTLY one JSON object with keys:\n"
    '  {"action": "<one of allowed>", "args": {...}}\n'
    "Allowed actions are:\n"
    f"{_AI2THOR_ACTIONS}\n\n"
    "Rules:\n"
    "- Only use allowed actions.\n"
    "- If using PickupObject/OpenObject/CloseObject, you MUST provide args.objectId from the visible object list.\n"
    "- For MoveAhead you may omit args or include moveMagnitude.\n"
    "- For LookUp/LookDown you may omit args or include degrees.\n"
    "- For RotateLeft/RotateRight you may omit args or include degrees.\n"
    "- No extra keys. No prose. No code fences.\n"
)


def build_planner_prompt(
    *,
    target_object_type: str,
    state_summary: str,
    visible_objects: List[Dict[str, Any]],
    past_actions: List[Dict[str, Any]],
    last_feedback: str,
    agent_id: int = 0,
    role_hint: str = "",
    team_memory: Optional[List[str]] = None,
) -> str:
    """Planner user prompt for AI2-THOR (single- or multi-agent)."""
    hist = past_actions[-10:]

    header = ""
    if role_hint:
        header = f"You are agent {agent_id}. Role: {role_hint}\n\n"

    team_ctx = ""
    if team_memory:
        team_ctx = "Team notes (most recent last):\n" + "\n".join(team_memory[-8:]) + "\n\n"

    return (
        header
        + team_ctx
        + f"Goal: pick up '{target_object_type}'.\n\n"
        "State summary:\n"
        f"{state_summary}\n\n"
        "Last step feedback (use this to avoid repeating failed actions):\n"
        f"{last_feedback}\n\n"
        "Visible objects (for valid objectId):\n"
        f"{json.dumps(visible_objects)}\n\n"
        "Recent past actions (most recent last):\n"
        f"{json.dumps(hist)}\n\n"
        "Choose the next action JSON now."
    )


MINIGRID_PLANNER_SYSTEM = (
    "You are a planner for a 5x5 grid world.\n"
    "Allowed actions: ['move forward','turn left','turn right','pick up','toggle'].\n"
    "Goal: reach the green square at bottom-right (5,5 in 1-index).\n"
    "You are called once per time step.\n"
    "Each time, you are given the current grid description and a list of all past actions.\n"
    "Use this history to avoid repeating unhelpful actions and to make progress toward the goal.\n"
    "Return ONLY a single action from the allowed list.\n"
    "No lists, no code fences, no explanations—just the action text."
)


def build_minigrid_planner_prompt(grid_description: str, past_actions: List[str]) -> str:
    return (
        f"{MINIGRID_PLANNER_SYSTEM}\n\n"
        f"Grid description:\n{grid_description}\n\n"
        f"Past actions so far (in order):\n{past_actions}\n\n"
        "What is the next action?\n"
        "Remember: respond with exactly one of:\n"
        "'move forward', 'turn left', 'turn right', 'pick up', or 'toggle'."
    )


# ---------------------------------------------------------------------------
# LLM-only MiniGrid planner (no image, no VLM abstractor)
# ---------------------------------------------------------------------------

MINIGRID_LLM_SYSTEM = (
    "You are controlling an agent in a 7x7 MiniGrid world.\n"
    "The navigable area is a 5x5 grid of inner cells surrounded by outer walls.\n"
    "Grid coordinates are (col, row) where (1,1) is the top-left inner cell and (5,5) is the bottom-right.\n\n"
    "Setup:\n"
    "  - Agent starts at position (1,1), facing EAST (right).\n"
    "  - Goal: reach the green square at position (5,5) (bottom-right corner).\n"
    "  - All outer border cells are walls. No other walls.\n\n"
    "Allowed actions:\n"
    "  'move forward' — move one cell in the current facing direction (blocked by walls).\n"
    "  'turn left'    — rotate 90° counter-clockwise: East→North→West→South→East.\n"
    "  'turn right'   — rotate 90° clockwise:         East→South→West→North→East.\n"
    "  'pick up'      — not needed for this task.\n"
    "  'toggle'       — not needed for this task.\n\n"
    "Use the sequence of past actions to track your current position and facing direction, "
    "then choose the single best next action to reach (5,5) by the shortest path.\n"
    "Respond with ONLY one of the five allowed action strings. No explanation."
)


def build_minigrid_llm_prompt(past_actions: List[str]) -> str:
    """
    LLM-only MiniGrid planner prompt. No image or VLM description needed.
    The LLM infers its current position and facing direction from the action history.
    """
    if past_actions:
        history = "\n".join(f"  {i + 1}. {a}" for i, a in enumerate(past_actions))
    else:
        history = "  (none — you are at the start position)"

    return (
        f"{MINIGRID_LLM_SYSTEM}\n\n"
        f"Actions taken so far:\n{history}\n\n"
        "What is your next action?"
    )
