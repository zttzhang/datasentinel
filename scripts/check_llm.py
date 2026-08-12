"""Quick connectivity check for the aihubmix (OpenAI-compatible) LLM gateway.

Verifies three things in one shot:
  1. The API key + base_url in .env actually authenticate and reach the gateway.
  2. The configured LLM_MODEL name is accepted.
  3. The model can return valid, parseable JSON (the foundation for structured output).

Run:
  .venv/Scripts/python.exe scripts/check_llm.py
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# Load .env that sits at the project root, no matter where we run from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

api_key = os.environ["AIHUBMIX_API_KEY"]
base_url = os.environ.get("AIHUBMIX_BASE_URL", "https://aihubmix.com/v1")
model = os.environ.get("LLM_MODEL", "gpt-4o-mini")

# The OpenAI SDK talks to ANY OpenAI-compatible endpoint — we just repoint base_url.
client = OpenAI(api_key=api_key, base_url=base_url)

print(f"-> base_url = {base_url}")
print(f"-> model    = {model}")
print("-> sending a test request...\n")

response = client.chat.completions.create(
    model=model,
    temperature=0,
    messages=[
        {
            "role": "user",
            "content": (
                "Return ONLY a JSON object (no markdown, no extra prose) with exactly "
                'these keys: {"ok": true, "model_family": "<your model family>"}.'
            ),
        }
    ],
)

raw = response.choices[0].message.content
if raw is None:
    raise SystemExit("Model returned empty content — check the model name or gateway.")
print(f"RAW response:\n{raw}\n")

# Strip accidental ```json code fences, then parse.
cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
data = json.loads(cleaned)

tokens = response.usage.total_tokens if response.usage else "?"
print("PARSED JSON:", data)
print("\nOK - gateway, model name, and JSON parsing all work.")
print(f"(model reported by API: {response.model}, total tokens: {tokens})")
