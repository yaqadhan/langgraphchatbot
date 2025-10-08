import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

def get_llm():
    """Initialize LLM with Together.ai configuration"""
    return ChatOpenAI(
        model="openai/gpt-oss-20b",
        api_key=os.getenv("TOGETHER_API_KEY"),
        base_url=os.getenv("TOGETHER_API_URL"),
        temperature=0.7,
        request_timeout=30,  # Add 30 second timeout
        max_retries=2  # Add retry limit
    )

