# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
FastAPI application for the Autonomous Navigation Environment.

This module creates an HTTP server that exposes the AutonomousNavigationEnvironment
over HTTP and WebSocket endpoints, compatible with EnvClient.

Endpoints:
    - POST /reset: Reset the environment
    - POST /step: Execute an action
    - GET /state: Get current environment state
    - GET /schema: Get action/observation schemas
    - WS /ws: WebSocket endpoint for persistent sessions

Usage:
    # Development (with auto-reload):
    uvicorn server.app:app --reload --host 0.0.0.0 --port 8000

    # Production:
    uvicorn server.app:app --host 0.0.0.0 --port 8000 --workers 4

    # Or run directly:
    python -m server.app
"""


import uvicorn
from openenv.core.env_server.http_server import create_app
from models import AutonomousNavigationAction, AutonomousNavigationObservation
from server.autonomous_navigation_environment import AutonomousNavigationEnvironment


# Create the app with web interface and README integration
app = create_app(
    AutonomousNavigationEnvironment,
    AutonomousNavigationAction,
    AutonomousNavigationObservation,
    env_name="autonomous_navigation",
    max_concurrent_envs=1,  # increase this number to allow more concurrent WebSocket sessions
)


def main(host: str = "0.0.0.0", port: int = 8000):
    """
    Main entry point for running the Autonomous Navigation OpenEnv server.

    Args:
        host (str): Host address to bind to (default: "0.0.0.0").
        port (int): Port number to listen on (default: 8000).

    This function can be called directly for multi-mode deployment, or via:
        uv run --project . server
        uv run --project . server --port 8001
        python -m autonomous_navigation.server.app
    """
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    main(port=args.port)
