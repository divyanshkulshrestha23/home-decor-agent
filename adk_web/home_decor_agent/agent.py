"""The routing agent for `adk web` (ADK's development UI).

From the repository root, with GOOGLE_CLOUD_PROJECT set:
    adk web adk_web
    adk web --session_service_uri sqlite:///sessions.db adk_web   # sessions survive restarts
"""

import sys
from pathlib import Path

# `adk web` puts adk_web/ on the import path, not the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent import config  # noqa: E402
from agent.cli import build_agent, configure_vertex  # noqa: E402

if not config.PROJECT:
    raise RuntimeError("Set GOOGLE_CLOUD_PROJECT to the Google Cloud project to use.")

configure_vertex(config.PROJECT, config.MODEL_LOCATION)
root_agent = build_agent("all", config.PROJECT, config.AGENT_MODEL)
