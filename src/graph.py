from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolNode, tools_condition

from src.state import State
from src.nodes import chatbot
from src.tools import get_tools

def create_graph():
    """Build and compile the LangGraph chatbot"""
    # Initialize graph with timeout configuration
    graph_builder = StateGraph(State)
    
    # Add nodes
    graph_builder.add_node("chatbot", chatbot)
    tool_node = ToolNode(tools=get_tools())
    graph_builder.add_node("tools", tool_node)
    
    # Add edges
    graph_builder.add_edge(START, "chatbot")
    graph_builder.add_conditional_edges("chatbot", tools_condition)
    graph_builder.add_edge("tools", "chatbot")
    
    # Compile with memory and timeout settings
    memory = InMemorySaver()
    graph = graph_builder.compile(
        checkpointer=memory
    )
    
    return graph

graph = create_graph()
