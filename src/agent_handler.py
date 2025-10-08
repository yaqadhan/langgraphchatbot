# src/agent_handler.py
import json
import re
import traceback
from typing import List, Dict, Any

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.errors import GraphInterrupt

from src.graph import graph


class AgentHandler:
    """Handler for LangGraph chatbot agent with strong formatting guardrails."""

    def __init__(self):
        self.graph = graph

    def _to_langchain_messages(self, messages: List[Dict[str, str]]):
        """Convert OpenAI-style messages to LangChain messages."""
        lc_messages = []
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", "")
            if role == "system":
                lc_messages.append(SystemMessage(content=content))
            elif role == "user":
                lc_messages.append(HumanMessage(content=content))
            elif role == "assistant":
                lc_messages.append(AIMessage(content=content))
        return lc_messages

    def _strip_followup_sections(self, text: str) -> str:
        """
        Remove typical 'follow-up(s)' sections if they appear in normal mode.
        """
        return re.sub(
            r"(?:\n+#+\s*follow[- ]?ups?.*?(?=\n#+|\Z))|(?:\n+follow[- ]?ups?\s*:.*?(?=\n[A-Z]|\Z))",
            "",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )

    def _looks_like_followups_json(self, s: str) -> bool:
        """Detect a JSON blob that only contains follow-ups."""
        try:
            obj = json.loads(s)
            return isinstance(obj, dict) and "follow_ups" in obj and isinstance(obj["follow_ups"], list)
        except Exception:
            return False

    def handle(self, messages: List[Dict[str, str]], thread_id: str) -> Dict[str, Any]:
        """
        Handle chat messages and return a structured result.

        Returns a dict with:
          - "message": str (final assistant text or JSON string)
          - optional "needs_human_assistance": bool
          - optional "query": str (for human assistance)
          - optional "is_json": bool (true only in Task mode)
        """
        # Convert messages
        langchain_messages = self._to_langchain_messages(messages)

        # Conversation configuration
        config = {"configurable": {"thread_id": thread_id}}

        # Determine mode / intent from the last user message
        user_last = messages[-1].get("content", "") if messages else ""
        is_task_mode = user_last.lstrip().startswith("### Task:")
        asked_for_followups = any(
            kw in user_last.lower()
            for kw in ["follow-up", "follow ups", "next questions", "suggest questions"]
        )

        try:
            # Execute the graph
            print("Debug: About to invoke graph")
            result = self.graph.invoke({"messages": langchain_messages}, config=config)
            print(f"Debug: Graph invoked successfully, result type: {type(result)}")

            # Extract the last AI message
            print("Debug: Extracting last message")
            last_message = result["messages"][-1]
            content = (last_message.content or "").strip()

            # -------------------------
            # Guardrails & post-process
            # -------------------------

            # 1) If NOT in Task mode, remove any follow-up sections we might have
            if not is_task_mode and not asked_for_followups:
                content = self._strip_followup_sections(content)

            # 2) If NOT in Task mode and content is a bare follow_ups JSON blob, sanitize it
            if not is_task_mode and self._looks_like_followups_json(content):
                # Try to salvage any plain text around the JSON; otherwise provide a minimal, safe reply
                plain = re.sub(r"\{[\s\S]*\}", "", content).strip()
                content = plain or "What would you like to know?"

            # 3) If in Task mode, ensure we return as JSON (and mark is_json=True)
            is_json = False
            if is_task_mode:
                # If the model didn't reply with JSON, try to coerce minimal valid structure when possible
                # Otherwise, pass through (some tasks may request plain text)
                coerced = None
                try:
                    # If it's already JSON, just validate
                    _ = json.loads(content)
                    is_json = True
                except Exception:
                    # Heuristic: If the task mentions follow-ups, wrap lines into {"follow_ups": [...]}
                    if "follow" in user_last.lower() and "up" in user_last.lower():
                        # Extract bullet/line items as follow-ups
                        lines = [ln.strip("-• \t") for ln in content.splitlines() if ln.strip()]
                        lines = [ln for ln in lines if len(ln) > 1]
                        if lines:
                            coerced = {"follow_ups": lines[:5]}
                    # Fallback: leave as-is (task may request non-JSON content)
                if coerced is not None:
                    content = json.dumps(coerced, ensure_ascii=False)
                    is_json = True

            print(f"Debug: Got message content: {content[:100]}")
            print(f"Debug: Returning message with content length: {len(content)}")

            resp: Dict[str, Any] = {"message": content}
            if is_task_mode and is_json:
                resp["is_json"] = True
            return resp

        except GraphInterrupt as e:
            traceback.print_exc()
            interrupt_value = e.args[0] if e.args else {}
            query = interrupt_value.get("query", "Unknown query")
            return {
                "needs_human_assistance": True,
                "query": query,
                "message": f"I need expert assistance to answer this question: {query}",
            }

        except Exception as e:
            traceback.print_exc()
            return {"message": f"Error processing request: {str(e)}"}
