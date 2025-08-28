# src/llm.py
import os
import openai
from dotenv import load_dotenv
from typing import List, Dict, Any
import numpy as np

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

if not OPENAI_API_KEY:
    raise RuntimeError("Please set OPENAI_API_KEY in environment or .env")

openai.api_key = OPENAI_API_KEY

def get_embeddings(texts: List[str]) -> np.ndarray:
    """
    Returns numpy array of embeddings for provided texts.
    """
    resp = openai.Embedding.create(model=OPENAI_EMBEDDING_MODEL, input=texts)
    embs = [np.array(d["embedding"], dtype=np.float32) for d in resp["data"]]
    return np.vstack(embs)

def ask_chat_system(prompt: str, system_prompt: str = None, temperature: float = 0.2, max_tokens: int = 600) -> Dict[str, Any]:
    """
    Calls ChatCompletion (OpenAI) with a single user prompt. Returns the assistant text plus raw response.
    """
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    resp = openai.ChatCompletion.create(
        model=OPENAI_CHAT_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    # take first choice
    text = resp["choices"][0]["message"]["content"]
    return {"text": text, "raw": resp}
