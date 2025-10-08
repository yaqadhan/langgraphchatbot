from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages

class State(TypedDict):
    """Graph state with message history"""
    messages: Annotated[list, add_messages]