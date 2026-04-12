# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Autonomous Navigation Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from models import AutonomousNavigationAction, AutonomousNavigationObservation


class AutonomousNavigationEnv(
    EnvClient[AutonomousNavigationAction, AutonomousNavigationObservation, State]
):
    """
    Client for the Autonomous Navigation Environment.

    This client maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with lower latency.
    Each client instance has its own dedicated environment session on the server.

    Example:
        >>> # Connect to a running server
        >>> with AutonomousNavigationEnv(base_url="http://localhost:8000") as client:
        ...     result = client.reset()
        ...     print(result.observation.echoed_message)
        ...
        ...     result = client.step(AutonomousNavigationAction(message="Hello!"))
        ...     print(result.observation.echoed_message)

    Example with Docker:
        >>> # Automatically start container and connect
        >>> client = AutonomousNavigationEnv.from_docker_image("autonomous_navigation-env:latest")
        >>> try:
        ...     result = client.reset()
        ...     result = client.step(AutonomousNavigationAction(message="Test"))
        ... finally:
        ...     client.close()
    """

    def _step_payload(self, action: AutonomousNavigationAction) -> Dict:
        """
        Convert AutonomousNavigationAction to JSON payload for step message.

        Args:
            action: AutonomousNavigationAction instance

        Returns:
            Dictionary representation suitable for JSON encoding
        """
        return {
            "direction": action.direction,
        }

    def _parse_result(self, payload: Dict) -> StepResult[AutonomousNavigationObservation]:
        """
        Parse server response into StepResult[AutonomousNavigationObservation].

        Args:
            payload: JSON response data from server

        Returns:
            StepResult with AutonomousNavigationObservation
        """
        obs_data = payload.get("observation", {})
        observation = AutonomousNavigationObservation(
            position=tuple(obs_data.get("position", (0, 0))),
            goal_position=tuple(obs_data.get("goal_position", (4, 4))),
            done=obs_data.get("done", payload.get("done", False)),
            reward=obs_data.get("reward", payload.get("reward", 0.1)),
            metadata=obs_data.get("metadata", {}),
        )

        return StepResult(
            observation=observation,
            reward=obs_data.get("reward", payload.get("reward", 0.1)),
            done=obs_data.get("done", payload.get("done", False)),
        )

    def _parse_state(self, payload: Dict) -> State:
        """
        Parse server response into State object.

        Args:
            payload: JSON response from state request

        Returns:
            State object with episode_id and step_count
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
