from __future__ import annotations

import json
import random
import time
from typing import Literal, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field


class GeneratedClaim(BaseModel):
    text: str = Field(..., min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)


class GeminiStructuredOutput(BaseModel):
    status: Literal["answered", "partial", "not_found", "clarification"]
    claims: list[GeneratedClaim] = Field(default_factory=list)
    message: Optional[str] = None


class ProviderUnavailableError(RuntimeError):
    """Raised when Gemini API is unconfigured, rate-limited, timed out, or fails."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


class GeminiGenerator:
    """Bounded, structured-output Gemini Developer API client with transient retry."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-2.5-flash",
        timeout_seconds: int = 30,
        max_retries: int = 2,
    ) -> None:
        self.api_key = api_key.strip()
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._client = genai.Client(api_key=self.api_key) if self.api_key else None

    def generate(self, system_prompt: str, user_prompt: str) -> GeminiStructuredOutput:
        if not self._client:
            raise ProviderUnavailableError(
                "LLM provider API key is not configured on the server.",
                status_code=503,
            )

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.1,
                        max_output_tokens=1024,
                        response_mime_type="application/json",
                        response_schema=GeminiStructuredOutput,
                    ),
                )
                raw_text = (response.text or "").strip()
                if not raw_text:
                    raise ValueError("Empty response from Gemini API")
                data = json.loads(raw_text)
                return GeminiStructuredOutput.model_validate(data)

            except Exception as exc:
                last_err = exc
                err_str = str(exc).lower()
                is_transient = any(
                    tok in err_str
                    for tok in ("429", "503", "504", "timeout", "temporarily", "unavailable", "rate")
                )
                if is_transient and attempt < self.max_retries:
                    delay = (0.8 * (2**attempt)) + random.uniform(0.0, 0.4)
                    time.sleep(delay)
                    continue
                if "timeout" in err_str or "504" in err_str:
                    raise ProviderUnavailableError("LLM provider request timed out.", status_code=504) from exc
                if "429" in err_str or "quota" in err_str or "rate" in err_str:
                    raise ProviderUnavailableError("LLM provider rate limit exceeded.", status_code=503) from exc
                raise ProviderUnavailableError(f"LLM generation failed: {type(exc).__name__}", status_code=503) from exc

        raise ProviderUnavailableError(f"LLM provider unavailable: {last_err}", status_code=503)
