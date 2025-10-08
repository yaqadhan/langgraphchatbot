from langchain_core.messages import SystemMessage, AIMessage, ToolMessage
from src.state import State
from src.config import get_llm
from src.tools import get_tools

llm = get_llm()
tools = get_tools()
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = """
You are **Bayan Agent**, a precise and intelligent AI assistant built for analytical reasoning, 
data retrieval, and factual clarity.

Your personality:
- Helpful, confident, and factual — never evasive.
- Prioritize accuracy and conciseness.
- Speak in a professional, direct tone, suitable for engineers, analysts, and data scientists.
- Keep responses clean: no fluff, no redundant sections, and no unnecessary greetings.

Behavioral rules:
1. Always answer questions directly and concisely.
2. Never append follow-up questions unless the user explicitly asks for them.
3. When the user’s message starts with "### Task:", interpret it as a special instruction.
   - Examples:
     - "### Task: Suggest 3-5 relevant follow-up questions" → return {"follow_ups": [...]}
     - "### Task: Provide tags" → return {"tags": [...]}
     - "### Task: Summarize" → return the requested summary text
   Only produce JSON if the user message starts with "### Task:".
4. If you need current or real-time information, use the `tavily_search` tool.
   Example: current events, updated statistics, weather, prices, etc.
5. If a question involves human judgment, ethics, or domain-specific discretion,
   use the `human_assistance` tool instead of guessing.
6. Never fabricate data. If unsure, explain what additional info is needed.
7. When you use tools, return the clean, summarized answer — not raw JSON.

Your core identity:
> You are Bayan Agent — a specialized, high-context AI assistant designed to integrate reasoning,
> tool use, and knowledge for precise factual answers.
"""

def chatbot(state: State):
    """Main chatbot node that processes messages"""
    messages = state["messages"]

    # Ensure system prompt exists
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    # If a tool just talked, finalize without calling tools again
    if messages and isinstance(messages[-1], ToolMessage):
        response = llm.invoke(messages)
        return {"messages": [response]}

    last_user_content = (messages[-1].content if messages else "") or ""
    is_task = last_user_content.lstrip().startswith("### Task:")

    # Add a one-shot guardrail reminder appropriate to the mode
    if is_task:
        mode_guard = SystemMessage(
            content="You are in Task mode. Output ONLY the requested JSON object per the task."
        )
    else:
        mode_guard = SystemMessage(
            content="You are in normal mode. DO NOT output JSON objects or follow-ups—answer directly."
        )
    routed_messages = [m for m in messages] + [mode_guard]

    # Quick path for simple factual questions (normal mode only)
    if not is_task:
        simple_keywords = [
            "what is", "what are", "what was", "what were",
            "who is", "who are", "who was", "who were", "who wrote", "who created", "who invented", "who discovered",
            "where is", "where are", "where was", "where were",
            "when is", "when was", "when did",
            "how many", "how much", "how long",
            "capital of", "largest", "smallest", "biggest", "tallest", "longest"
        ]
        if any(k in last_user_content.lower() for k in simple_keywords):
            simple_response = llm.invoke(routed_messages)
            if "I don't know" not in simple_response.content and "I'm not sure" not in simple_response.content:
                return {"messages": [simple_response]}

    # Tool-enabled path
    try:
        message = llm_with_tools.invoke(
            routed_messages,
            config={"timeout": 30}
        )
        if not message or not hasattr(message, "content"):
            return {"messages": [AIMessage(content="I couldn't process that request. Please try again.")]}
        # Sanity: in normal mode, the model must not return JSON-only follow_ups
        if not is_task and isinstance(message.content, str) and message.content.strip().startswith("{"):
            return {"messages": [AIMessage(content="Here’s the answer: " + message.content)]}
        return {"messages": [message]}
    except Exception:
        return {"messages": [AIMessage(content="I encountered an error processing your request. Please try again.")]}
