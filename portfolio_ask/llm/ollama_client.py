"""
Ollama client wrapper.
- Interacts with local Ollama instance via REST API (localhost:11434).
- Uses model defined in OLLAMA_MODEL environment variable.
"""
from __future__ import annotations
import json
import os
import urllib.request


def _call_ollama(system_prompt: str, user_prompt: str, format_json: bool = False) -> str:
    """Helper to call local Ollama instance."""
    model = os.environ.get("OLLAMA_MODEL", "qwen3:8b")
    url = "http://localhost:11434/api/generate"
    
    # Qwen/Llama format handling
    prompt = f"System: {system_prompt}\n\nUser: {user_prompt}\n\nAssistant:"
    
    data = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1}
    }
    if format_json:
        data["format"] = "json"
        
    req = urllib.request.Request(
        url, 
        data=json.dumps(data).encode("utf-8"), 
        headers={"Content-Type": "application/json"}
    )
    
    try:
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read().decode("utf-8"))
            return result.get("response", "")
    except Exception as e:
        raise RuntimeError(f"Ollama connection failed. Is Ollama running? Error: {e}")


def generate_text(system_prompt: str, user_prompt: str, max_tokens: int = 1024) -> str:
    """Free-text generation."""
    return _call_ollama(system_prompt, user_prompt, format_json=False)


def generate_json(system_prompt: str, user_prompt: str, max_tokens: int = 2048) -> dict:
    """
    JSON-mode generation. Returns parsed dict.
    """
    json_instruction = (
        "\n\nIMPORTANT: Your entire response MUST be valid JSON only. "
        "No markdown, no explanation outside the JSON object. Do not wrap in ```json fences."
    )
    raw = _call_ollama(system_prompt + json_instruction, user_prompt, format_json=True)
    raw = raw.strip()
    
    # Try to find JSON array or object anywhere in the response
    if "[" in raw and "]" in raw:
        start = raw.find("[")
        end = raw.rfind("]") + 1
        raw = raw[start:end]
    elif "{" in raw and "}" in raw:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        raw = raw[start:end]
        
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"[dim]Ollama JSON parse error: {e}[/dim]")
        return []

