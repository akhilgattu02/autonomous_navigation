# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the Autonomous Navigation Environment.

The autonomous_navigation environment is a simple test environment that echoes back messages.
"""

from openenv.core.env_server.types import Action, Observation
from pydantic import Field



class AutonomousNavigationAction(Action):
    """Action for the Grid World environment - move in a direction."""
    direction: str = Field(..., description="Direction to move: 'up', 'down', 'left', 'right'")



class AutonomousNavigationObservation(Observation):
    """Observation from the Grid World environment - agent's position and goal status."""
    position: tuple = Field(default=(0, 0), description="Agent's (x, y) position on the grid")
    goal_position: tuple = Field(default=(4, 4), description="Goal (x, y) position on the grid")
    done: bool = Field(default=False, description="Whether the episode is done (goal reached)")
    reward: float = Field(default=0.1, description="Reward for the last action")
    metadata: dict = Field(default_factory=dict, description="Additional info")
