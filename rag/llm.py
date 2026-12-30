"""Chat client for any OpenAI compatible server: Ollama, OpenAI, Groq, Gemini..."""
from __future__ import annotations

import requests


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, base_url: str, model: str, api_key: str, timeout: float = 120):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def chat(self, system: str, user: str) -> str:
        body = {
            "model": self.model, "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        try:
            r = requests.post(f"{self.base_url}/chat/completions", json=body, headers=self._headers, timeout=self.timeout)
            if not r.ok:
                raise LLMError(f"LLM returned {r.status_code}: {r.text[:200]}")
            return (r.json()["choices"][0]["message"]["content"] or "").strip()
        except requests.RequestException as e:
            raise LLMError(f"LLM not reachable at {self.base_url}") from e
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise LLMError("LLM sent an unexpected response") from e

    def available(self) -> tuple[bool, str]:
        try:
            r = requests.get(f"{self.base_url}/models", headers=self._headers, timeout=3)
            models = [m["id"] for m in r.json().get("data") or []] if r.ok else []
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return False, f"not reachable at {self.base_url}"
        # Ollama lists "name:latest", and Gemini lists "models/name".
        if models and not any(self.model in (m, m.removesuffix(":latest"), m.removeprefix("models/")) for m in models):
            return False, f"model {self.model} is not installed. Available: {', '.join(models[:10])}"
        return r.ok, "ok" if r.ok else f"returned {r.status_code}"
