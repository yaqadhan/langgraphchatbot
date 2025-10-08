from langchain_tavily import TavilySearch
from langchain_core.tools import tool
from langgraph.types import interrupt

@tool
def tavily_search(query: str) -> str:
    """Search the web for current information, news, and real-time data.
    
    Use this tool when you need:
    - Current events or breaking news
    - Real-time information (weather, stock prices, etc.)
    - Recent data that you don't have in your knowledge base
    
    Args:
        query: The search query string
    
    Returns:
        Search results with relevant information
    """
    search = TavilySearch(max_results=2)
    results = search.invoke({"query": query})
    return results

@tool
def human_assistance(query: str) -> str:
    """Request human expert assistance for COMPLEX decisions only.
    
    Use this tool ONLY when:
    - You need expert judgment on ethical dilemmas
    - The decision requires domain-specific expertise you don't have
    - The situation is ambiguous and requires human discretion
    
    DO NOT use for:
    - Simple factual questions (e.g., "What is the capital of France?")
    - General knowledge questions you can answer
    - Questions that can be answered with web search
    """
    human_response = interrupt({"query": query})
    return human_response["data"]

def get_tools():
    """Return list of available tools"""
    return [tavily_search, human_assistance]
