import os
from pathlib import Path
from typing import List, Dict
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

class LLM:
    _instance = None
    _initialized = False
    
    def __new__(cls, model_name: str = "gpt-4o"):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, model_name: str = "gpt-4o"):
        if not self._initialized:
            self.model_name = model_name
            
            # Load .env from project root
            env_path = Path(__file__).parent.parent / '.env'
            load_dotenv(env_path)
            self.openai_api_key = os.getenv("OPENAI_API_KEY", "")
            self.llm = ChatOpenAI(
                model=model_name, 
                temperature=0, 
                seed=42
            )
            
            LLM._initialized = True
    
    def invoke(self, messages: List[Dict[str, str]]) -> str:
        response = self.llm.invoke(messages)
        return response.content # type: ignore
