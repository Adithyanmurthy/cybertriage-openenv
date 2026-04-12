"""Server entry point for OpenEnv deployment."""

import os
import sys
from pathlib import Path

# Ensure parent directory is in path for imports
SERVER_DIR = Path(__file__).resolve().parent
PARENT_DIR = SERVER_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from openenv.core.env_server.http_server import create_app

from cybertriage_env import (
    CyberTriageAction,
    CyberTriageEnv,
    CyberTriageObservation,
)


def create_cybertriage_environment() -> CyberTriageEnv:
    """Factory function that creates CyberTriageEnv instances."""
    return CyberTriageEnv()


app = create_app(
    create_cybertriage_environment,
    CyberTriageAction,
    CyberTriageObservation,
    env_name="cybertriage_env",
    max_concurrent_envs=4,
)


def main():
    import uvicorn

    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
