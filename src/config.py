import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

def get_llm():
    """Initialize LLM with Together.ai configuration"""
    return ChatOpenAI(
        model="meta-llama/Llama-3-70b-chat-hf",
        api_key=os.getenv("TOGETHER_API_KEY"),
        base_url=os.getenv("TOGETHER_API_URL"),
        temperature=0.4
    )

