"""Model-agnostic LLM inference client with JSON validation, retries, and cost tracking."""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Type, TypeVar

import httpx
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

# Approximate USD per 1M tokens (input, output) for Cost_1k reporting
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "llama-3.1-70b": (0.59, 0.79),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "qwen2.5-7b": (0.08, 0.16),
    "qwen2.5-14b": (0.15, 0.30),
    "qwen2.5-72b": (0.35, 0.40),
    "local-ollama": (0.0, 0.0),
}


@dataclass
class InferenceResult:
    parsed: Optional[BaseModel]
    raw_text: str
    valid_schema: bool
    invariant_ok: bool
    attempts: int
    first_attempt_success: bool
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    error: Optional[str] = None
    logprob_confidence: Optional[float] = None


def extract_json_object(text: str) -> str:
    """Strip optional markdown code fences and isolate the JSON object."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    m_low = model.lower()
    in_price, out_price = 0.0, 0.0
    for key, prices in MODEL_PRICING_PER_1M.items():
        if key in m_low:
            in_price, out_price = prices
            break
    return (input_tokens * in_price + output_tokens * out_price) / 1_000_000.0


class LLMClient:
    """Unified client supporting gemini, groq, openai, anthropic, openrouter, openai_compat, and ollama backends."""

    def __init__(
        self,
        provider: str,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.1,
        seed: int = 42,
        constrained_json: bool = True,
        max_retries: int = 2,
        timeout: float = 60.0,
        request_logprobs: bool = False,
    ):
        self.provider = provider.lower()
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.constrained_json = constrained_json
        self.max_retries = max_retries
        self.timeout = timeout
        self.request_logprobs = request_logprobs

        if self.provider == "gemini":
            self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
            self.base_url = base_url or "https://generativelanguage.googleapis.com/v1beta"
        elif self.provider == "groq":
            self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
            self.base_url = base_url or "https://api.groq.com/openai/v1"
        elif self.provider == "openai":
            self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
            self.base_url = base_url or "https://api.openai.com/v1"
        elif self.provider == "anthropic":
            self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
            self.base_url = base_url or "https://api.anthropic.com/v1"
        elif self.provider == "openrouter":
            self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
            self.base_url = base_url or "https://openrouter.ai/api/v1"
        elif self.provider == "openai_compat":
            self.api_key = api_key or os.getenv("OPENAI_COMPAT_API_KEY", "EMPTY")
            self.base_url = base_url or os.getenv("OPENAI_COMPAT_BASE_URL", "http://localhost:8000/v1")
        elif self.provider == "ollama":
            self.api_key = ""
            self.base_url = base_url or os.getenv("OLLAMA_HOST", "http://localhost:11434")
        else:
            raise ValueError(f"Unsupported provider: {provider}")

        if self.provider not in ("ollama", "openai_compat") and not self.api_key:
            raise RuntimeError(
                f"Missing API key for provider '{self.provider}'. "
                "Set the corresponding environment variable or pass api_key explicitly."
            )

    def _call_once(
        self, system_prompt: str, user_prompt: str, json_schema: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, int, int, Optional[float]]:
        if self.provider == "gemini":
            url = f"{self.base_url}/models/{self.model}:generateContent?key={self.api_key}"
            gen_cfg: Dict[str, Any] = {
                "temperature": self.temperature,
                "seed": self.seed,
            }
            if self.constrained_json:
                gen_cfg["responseMimeType"] = "application/json"
            payload = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": gen_cfg,
            }
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            usage = data.get("usageMetadata", {})
            return text, int(usage.get("promptTokenCount", 0)), int(usage.get("candidatesTokenCount", 0)), None

        if self.provider in ("groq", "openai", "openrouter", "openai_compat"):
            url = f"{self.base_url.rstrip('/')}/chat/completions"
            headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
            payload: Dict[str, Any] = {
                "model": self.model,
                "temperature": self.temperature,
                "seed": self.seed,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if self.constrained_json:
                payload["response_format"] = {"type": "json_object"}
            if self.request_logprobs and self.provider in ("openai", "openrouter", "openai_compat"):
                payload["logprobs"] = True
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            choice = data["choices"][0]
            text = choice["message"]["content"]
            usage = data.get("usage", {})
            lp_conf: Optional[float] = None
            lp_content = (choice.get("logprobs") or {}).get("content")
            if lp_content:
                lps = [float(tok["logprob"]) for tok in lp_content if "logprob" in tok]
                if lps:
                    lp_conf = round(max(0.0, min(1.0, math.exp(sum(lps) / len(lps)))), 4)
            return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)), lp_conf

        if self.provider == "anthropic":
            url = f"{self.base_url.rstrip('/')}/messages"
            headers = {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "max_tokens": 1024,
                "temperature": self.temperature,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            text_blocks = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
            text = "\n".join(text_blocks)
            usage = data.get("usage", {})
            return text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0)), None

        if self.provider == "ollama":
            url = f"{self.base_url.rstrip('/')}/api/chat"
            payload = {
                "model": self.model,
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "seed": self.seed,
                    "num_predict": 640,
                },
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if self.constrained_json:
                payload["format"] = "json"
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
            text = data["message"]["content"]
            return text, int(data.get("prompt_eval_count", 0)), int(data.get("eval_count", 0)), None

        raise RuntimeError(f"Unhandled provider: {self.provider}")

    def infer_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_cls: Type[T],
        check_invariant: bool = True,
    ) -> InferenceResult:
        total_in = 0
        total_out = 0
        start_t = time.perf_counter()
        last_err = ""
        raw_text = ""
        lp_conf: Optional[float] = None

        schema_dict = schema_cls.model_json_schema() if self.constrained_json else None

        for attempt in range(1, self.max_retries + 2):
            try:
                raw_text, in_tok, out_tok, lp_conf = self._call_once(
                    system_prompt, user_prompt, json_schema=schema_dict
                )
                total_in += in_tok
                total_out += out_tok
                candidate_json = extract_json_object(raw_text)
                obj = schema_cls.model_validate_json(candidate_json)
                inv_ok = obj.invariant_ok() if (check_invariant and hasattr(obj, "invariant_ok")) else True
                if inv_ok:
                    elapsed = (time.perf_counter() - start_t) * 1000.0
                    cost = estimate_cost(self.model, total_in, total_out)
                    return InferenceResult(
                        parsed=obj,
                        raw_text=raw_text,
                        valid_schema=True,
                        invariant_ok=True,
                        attempts=attempt,
                        first_attempt_success=(attempt == 1),
                        input_tokens=total_in,
                        output_tokens=total_out,
                        latency_ms=elapsed,
                        cost_usd=cost,
                        logprob_confidence=lp_conf,
                    )
                last_err = "Semantic-consistency invariant violated."
            except Exception as exc:
                last_err = str(exc)

        elapsed = (time.perf_counter() - start_t) * 1000.0
        cost = estimate_cost(self.model, total_in, total_out)
        return InferenceResult(
            parsed=None,
            raw_text=raw_text,
            valid_schema=False,
            invariant_ok=False,
            attempts=self.max_retries + 1,
            first_attempt_success=False,
            input_tokens=total_in,
            output_tokens=total_out,
            latency_ms=elapsed,
            cost_usd=cost,
            error=last_err,
            logprob_confidence=lp_conf,
        )
