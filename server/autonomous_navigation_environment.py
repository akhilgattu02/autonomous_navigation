# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Autonomous Navigation Environment Implementation.

A simple test environment that echoes back messages sent to it.
Perfect for testing HTTP server infrastructure.
"""

from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import AutonomousNavigationAction, AutonomousNavigationObservation
except ImportError:
    from models import AutonomousNavigationAction, AutonomousNavigationObservation



class AutonomousNavigationEnvironment(Environment):
    """
    Grid World environment for autonomous navigation.
    The agent moves in a grid to reach a goal position.
    """

    # Enable concurrent WebSocket sessions.
    # Set to True if your environment isolates state between instances.
    # When True, multiple WebSocket clients can connect simultaneously, each
    # getting their own environment instance (when using factory mode in app.py).
    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        """Initialize the grid world environment with obstacles."""
        self.grid_size = (5, 5)  # 5x5 grid
        self.goal_position = (4, 4)
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count = 0
        self.agent_position = (0, 0)
        # Define obstacles as a set of (x, y) tuples
        self.obstacles = {(2, 2), (1, 3), (3, 1)}

    def reset(self) -> AutonomousNavigationObservation:
        """
        Reset the environment to the initial state.
        """
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count += 1
        self.agent_position = (0, 0)
        return AutonomousNavigationObservation(
            position=self.agent_position,
            goal_position=self.goal_position,
            done=False,
            reward=0.1,
            metadata={"reset_count": self._reset_count, "obstacles": list(self.obstacles)},
        )

    def step(self, action: AutonomousNavigationAction) -> AutonomousNavigationObservation:  # type: ignore[override]
        """
        Move the agent in the grid world according to the action, considering obstacles.
        Args:
            action: AutonomousNavigationAction with direction ('up', 'down', 'left', 'right')
        Returns:
            AutonomousNavigationObservation with new position, reward, and done flag
        """
        self._state.step_count += 1
        x, y = self.agent_position
        goal_x, goal_y = self.goal_position
        prev_dist = abs(x - goal_x) + abs(y - goal_y)

        # Propose new position
        new_x, new_y = x, y
        if action.direction == 'up':
            new_y = max(0, y - 1)
        elif action.direction == 'down':
            new_y = min(self.grid_size[1] - 1, y + 1)
        elif action.direction == 'left':
            new_x = max(0, x - 1)
        elif action.direction == 'right':
            new_x = min(self.grid_size[0] - 1, x + 1)
        # else: ignore invalid direction

        # Check for obstacle
        if (new_x, new_y) in self.obstacles:
            # Agent stays in place, penalize
            new_x, new_y = x, y
            hit_obstacle = True
        else:
            hit_obstacle = False

        self.agent_position = (new_x, new_y)
        new_dist = abs(new_x - goal_x) + abs(new_y - goal_y)
        done = self.agent_position == self.goal_position

        if done:
            reward = 10.0  # Large reward for reaching the goal
        elif hit_obstacle:
            reward = -2.0  # Penalty for hitting obstacle
        else:
            reward = float(prev_dist - new_dist) + 0.1  # Reward for getting closer, small step penalty

        return AutonomousNavigationObservation(
            position=self.agent_position,
            goal_position=self.goal_position,
            done=done,
            reward=reward,
            metadata={
                "step": self._state.step_count,
                "prev_dist": prev_dist,
                "new_dist": new_dist,
                "obstacles": list(self.obstacles),
                "hit_obstacle": hit_obstacle,
            },
        )

    @property
    def state(self) -> State:
        """
        Get the current environment state.

        Returns:
            Current State with episode_id and step_count
        """
        return self._state
