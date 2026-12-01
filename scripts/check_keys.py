"""
Sanity-check the API key and both lab models before OpenEvolve ever touches
them: one trivial call per model, through the same OpenAI-compatible interface
and the same temperature OpenEvolve itself will use.
Run with: uv run python scripts/check_keys.py

Both models are on Anthropic's endpoint. deepseek-v4-pro was dropped from the
configs on 2026-11-30 (its hidden reasoning used up max_tokens on every real
mutation prompt), so the DeepSeek key is no longer needed.
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5"]  # must match llm.models in both lab configs


def check(model: str) -> None:
    client = OpenAI(
        base_url="https://api.anthropic.com/v1/",
        api_key=os.environ["ANTHROPIC_API_KEY"],
    )
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "reply with one word: ok"}],
        max_tokens=50,
        temperature=1.0,  # same as the configs; any other value is a 400 on these models
    )
    choice = response.choices[0]
    print(f"content={choice.message.content!r} finish_reason={choice.finish_reason!r}")


if __name__ == "__main__":
    for model in MODELS:
        print(f"checking {model}...")
        check(model)
