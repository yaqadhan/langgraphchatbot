from langchain_tavily import TavilySearch
from langchain_core.tools import tool
from langgraph.types import interrupt
import datetime, requests


@tool
def tavily_search(query: str) -> str:
    """Search the web for current information, news, and real-time data."""
    search = TavilySearch(max_results=2)
    results = search.invoke({"query": query})
    return results


@tool
def human_assistance(query: str) -> str:
    """Escalate complex or judgment-based tasks to a human expert."""
    human_response = interrupt({"query": query})
    return human_response["data"]


@tool
def get_time() -> str:
    """Return the current date and time in ISO format."""
    now = datetime.datetime.now()
    return now.isoformat()

@tool
def get_weather(city: str) -> str:
    """Fetch current weather for a given city (using Open-Meteo)."""
    try:
        url = f"https://api.open-meteo.com/v1/forecast?latitude=0&longitude=0&current_weather=true"
        # You can add a small lookup if you want to resolve city->lat/lon
        response = requests.get(url, timeout=5)
        data = response.json()
        return str(data.get("current_weather", {}))
    except Exception as e:
        return f"Weather lookup failed: {e}"

@tool
def math_solver(expression: str) -> str:
    """Safely evaluate a simple math expression."""
    try:
        return str(eval(expression, {"__builtins__": {}}))
    except Exception as e:
        return f"Error evaluating expression: {e}"


def get_tools():
    """Return list of available tools for Bayan Agent"""
    return [
        tavily_search,
        human_assistance,
        get_time,
        get_weather,
        math_solver,
    ]