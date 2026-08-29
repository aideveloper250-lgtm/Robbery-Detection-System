"""
Smoke-test the OpenAI fusion settings from `.env` (same vars as `robbery_detection.llm.fusion`).

Run from repo root:
    python test/llm.py

Requires: OPENAI_API_KEY in `.env` (and optionally OPENAI_FUSION_MODEL, OPENAI_BASE_URL).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv
from openai import OpenAI


def _mask_key(key: Optional[str]) -> str:
    if not key:
        return "(not set)"
    if len(key) <= 8:
        return "***"
    return f"{key[:4]}...{key[-4:]}"


def main() -> None:
    load_dotenv(_ROOT / ".env")

    model = os.environ.get("OPENAI_FUSION_MODEL", "gpt-4o-mini").strip()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or None

    print("--- Config (from environment / .env) ---")
    print(f"  OPENAI_FUSION_MODEL: {model}")
    print(f"  OPENAI_API_KEY:      {_mask_key(api_key)}")
    print(f"  OPENAI_BASE_URL:     {base_url or '(default api.openai.com)'}")
    print()

    if not api_key:
        print("ERROR: Set OPENAI_API_KEY in `.env` at the project root.")
        sys.exit(1)

    client = OpenAI(api_key=api_key, base_url=base_url)

    # 1) Simple completion (plain text)
    print("--- Request 1: short text reply ---")
    r1 = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": 'Reply with exactly one word: "ok" if you can read this.',
            }
        ],
        temperature=0,
        max_tokens=16,
    )
    text1 = r1.choices[0].message.content
    print(f"  Response: {text1!r}")
    print(f"  finish_reason: {r1.choices[0].finish_reason}")
    print()

    # 2) JSON mode (same style as FusionLLM)
    print("--- Request 2: JSON object (like fusion pipeline) ---")
    r2 = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": (
                    'Return a JSON object with keys "ping" (string) and "n" (integer). '
                    'Use ping="pong" and n=1.'
                ),
            }
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    raw2 = r2.choices[0].message.content
    print(f"  Raw: {raw2}")
    if raw2:
        try:
            parsed = json.loads(raw2)
            print(f"  Parsed: {json.dumps(parsed, indent=2)}")
        except json.JSONDecodeError as e:
            print(f"  (JSON parse error: {e})")
    print()

    print("--- Done. If both requests succeeded, your model and API key are working. ---")


if __name__ == "__main__":
    main()
