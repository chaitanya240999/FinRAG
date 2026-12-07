"""
One interface over several LLM providers, so the same prompt and the same
retrieved SEC evidence can be sent to different models and compared.

Each provider is used only if its API key is set in .env:
    GEMINI_API_KEY      Google Gemini
    ANTHROPIC_API_KEY   Anthropic Claude
    OPENAI_API_KEY      OpenAI

Default model names can be overridden in .env with GEMINI_MODEL,
CLAUDE_MODEL and OPENAI_MODEL.
"""

import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


PROVIDERS = {
    "gemini": {
        "label": "Google Gemini",
        "key_env": "GEMINI_API_KEY",
        "model_env": "GEMINI_MODEL",
        "default_model": "gemini-3.5-flash-lite",
    },
    "claude": {
        "label": "Anthropic Claude",
        "key_env": "ANTHROPIC_API_KEY",
        "model_env": "CLAUDE_MODEL",
        "default_model": "claude-sonnet-5-5",
    },
    "openai": {
        "label": "OpenAI",
        "key_env": "OPENAI_API_KEY",
        "model_env": "OPENAI_MODEL",
        "default_model": "gpt-5-mini",
    },
}

MAX_OUTPUT_TOKENS = 2000


@dataclass
class LLMResponse:
    provider: str
    model: str
    text: str
    latency_seconds: float
    input_tokens: int = None
    output_tokens: int = None


def default_model(provider):
    config = PROVIDERS[provider]
    return os.getenv(config["model_env"], config["default_model"])


def available_providers():
    """Providers whose API key is present in the environment."""
    return [
        name for name, config in PROVIDERS.items()
        if os.getenv(config["key_env"])
    ]


_CLIENTS = {}


def _client(provider):
    if provider in _CLIENTS:
        return _CLIENTS[provider]

    api_key = os.getenv(PROVIDERS[provider]["key_env"])
    if not api_key:
        raise ValueError(
            f"{PROVIDERS[provider]['key_env']} was not found in .env"
        )

    if provider == "gemini":
        from google import genai
        client = genai.Client(api_key=api_key)
    elif provider == "claude":
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
    elif provider == "openai":
        import openai
        client = openai.OpenAI(api_key=api_key)
    else:
        raise ValueError(f"Unknown provider: {provider}")

    _CLIENTS[provider] = client
    return client


def generate(prompt, provider="gemini", model=None):
    """Send a prompt to a provider and return an LLMResponse."""

    model = model or default_model(provider)
    client = _client(provider)
    start = time.perf_counter()

    input_tokens = output_tokens = None

    if provider == "gemini":
        response = client.models.generate_content(model=model, contents=prompt)
        text = response.text
        usage = getattr(response, "usage_metadata", None)
        if usage:
            input_tokens = usage.prompt_token_count
            output_tokens = usage.candidates_token_count

    elif provider == "claude":
        response = client.messages.create(
            model=model,
            max_tokens=MAX_OUTPUT_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(
            block.text for block in response.content if block.type == "text"
        )
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens

    elif provider == "openai":
        response = client.responses.create(model=model, input=prompt)
        text = response.output_text
        if response.usage:
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens

    else:
        raise ValueError(f"Unknown provider: {provider}")

    return LLMResponse(
        provider=provider,
        model=model,
        text=text or "",
        latency_seconds=time.perf_counter() - start,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
