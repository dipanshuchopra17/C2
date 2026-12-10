"""Render the LangGraph agent to docs/agent_graph.mmd (Mermaid) and docs/agent_graph.png."""

from pathlib import Path

from ska.assistant import Agent
from ska.config import get_settings

out = Path(__file__).resolve().parent.parent / "docs"
graph = Agent(None, get_settings()).graph.get_graph()
(out / "agent_graph.mmd").write_text(graph.draw_mermaid())
try:
    (out / "agent_graph.png").write_bytes(graph.draw_mermaid_png())
except Exception as exc:  # PNG rendering needs network access to mermaid.ink
    print("PNG skipped:", exc)
print((out / "agent_graph.mmd").read_text())
