
from typing import Annotated, TypedDict, Any

from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    iteration: int
    logs: list[dict[str, Any]]
