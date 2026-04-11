# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
FastAPI application for the Autonomous Navigation Environment.
"""

import uvicorn
from openenv.core.env_server.http_server import create_app
from models import AutonomousNavigationAction, AutonomousNavigationObservation
from server.autonomous_navigation_environment import AutonomousNavigationEnvironment


# Create the app
app = create_app(
    AutonomousNavigationEnvironment,
    AutonomousNavigationAction,
    AutonomousNavigationObservation,
    env_name="autonomous_navigation",
    max_concurrent_envs=1,
)


def main():
    """
    Entry point for running the server.
    This MUST be callable with no arguments for OpenEnv validation.
    """
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()