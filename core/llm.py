"""Layer ④ — provider-agnostic LLM client with structured-output guarantees.

The rest of the code never talks to the model directly; it goes through
`LLMClient.complete_validated`, which:

  1. calls an OpenAI-compatible chat endpoint in JSON mode,
  2. parses the response,
  3. validates it against a caller-supplied Pydantic model, and
  4. on parse/validation failure, feeds the error back to the model and retries.

Because we only depend on the OpenAI *wire format*, pointing `AIHUBMIX_BASE_URL`
at a different gateway (or dropping in an Anthropic-compatible one) swaps the
provider without touching any calling code — the JD's "Anthropic, OpenAI and
similar" requirement.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

T = TypeVar("T", bound=BaseModel)


@dataclass
class Usage:
    """Rolling token/latency accounting across all calls in a run."""

    total_tokens: int = 0
    calls: int = 0
    attempts: int = 0  # includes retries — a signal of output reliability
    validation_failures: int = 0


def _strip_fences(text: str) -> str:
    """Remove accidental ```json ... ``` markdown fences some models add."""
    t = text.strip()
    t = t.removeprefix("```json").removeprefix("```").removesuffix("```")
    return t.strip()


class LLMClient:
    """Thin wrapper over an OpenAI-compatible endpoint with retrying JSON I/O."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_retries: int = 2,
    ) -> None:
        api_key = api_key or os.environ.get("AIHUBMIX_API_KEY")
        if not api_key:
            raise RuntimeError(
                "AIHUBMIX_API_KEY is not set — add it to .env or pass api_key=..."
            )
        self.base_url = base_url or os.environ.get(
            "AIHUBMIX_BASE_URL", "https://aihubmix.com/v1"
        )
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self.max_retries = max_retries
        self._client = OpenAI(api_key=api_key, base_url=self.base_url)
        self.usage = Usage()

    def complete_validated(
        self,
        system: str,
        user: str,
        model_cls: type[T],
    ) -> T:
        """Return a validated `model_cls` instance, retrying on bad output."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        last_error: Exception | None = None

        for _ in range(self.max_retries + 1):  # first try + retries
            self.usage.attempts += 1
            response = self._client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=messages,
            )
            if response.usage:
                self.usage.total_tokens += response.usage.total_tokens
            self.usage.calls += 1

            raw = response.choices[0].message.content or ""
            try:
                data = json.loads(_strip_fences(raw))
                return model_cls.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                self.usage.validation_failures += 1
                # Feed the failure back so the model can correct itself.
                messages.append({"role": "assistant", "content": raw})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous reply failed validation with:\n"
                            f"{exc}\n\n"
                            "Reply again with ONLY a valid JSON object that matches "
                            "the requested schema. No prose, no markdown."
                        ),
                    }
                )

        raise RuntimeError(
            f"LLM output failed validation after {self.max_retries + 1} attempts: "
            f"{last_error}"
        )
