from __future__ import annotations

from typing import Optional

from PIL import Image
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Goal
from minigrid.minigrid_env import MiniGridEnv


ALLOWED_ACTIONS = ["move forward", "turn left", "turn right", "pick up", "toggle"]


class SimpleEnv(MiniGridEnv):
    def __init__(
        self,
        size: int = 7,
        agent_start_pos=(1, 1),
        agent_start_dir: int = 0,
        max_steps: Optional[int] = None,
        **kwargs,
    ):
        mission_space = MissionSpace(mission_func=lambda: "reach goal")
        if max_steps is None:
            max_steps = 4 * size**2
        self.agent_start_pos = agent_start_pos
        self.agent_start_dir = agent_start_dir
        super().__init__(
            mission_space=mission_space,
            grid_size=size,
            see_through_walls=False,
            max_steps=max_steps,
            **kwargs,
        )

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)
        self.put_obj(Goal(), width - 2, height - 2)

        if self.agent_start_pos is not None:
            self.agent_pos = self.agent_start_pos
            self.agent_dir = self.agent_start_dir
        else:
            self.place_agent()

        self.mission = "reach goal"


def render_frame(env: MiniGridEnv) -> Image.Image:
    return Image.fromarray(env.render())


def map_text_to_action(env: MiniGridEnv, text: str) -> int:
    acts = env.actions
    t = (text or "").lower()
    if "forward" in t:
        return acts.forward
    if "left" in t:
        return acts.left
    if "right" in t:
        return acts.right
    if "pick" in t:
        return acts.pickup
    if "toggle" in t:
        return acts.toggle
    return env.action_space.sample()
