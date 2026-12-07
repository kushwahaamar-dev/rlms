import os
from typing import Any

import openai

from rlm.clients.base_lm import BaseLM

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# Load API keys from environment variables
DEFAULT_OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DEFAULT_OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
DEFAULT_VERCEL_API_KEY = os.getenv("AI_GATEWAY_API_KEY")
DEFAULT_PRIME_INTELLECT_BASE_URL = "https://api.pinference.ai/api/v1/"


class OpenAIClient(BaseLM):
    """LM Client for running models with the OpenAI API. Works with vLLM as well."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        base_url: str | None = None,
        **kwargs,
    ):
        super().__init__(model_name=model_name, **kwargs)

        if api_key is None:
            if base_url == "https://api.openai.com/v1" or base_url is None:
                api_key = DEFAULT_OPENAI_API_KEY
            elif base_url == "https://openrouter.ai/api/v1":
                api_key = DEFAULT_OPENROUTER_API_KEY
            elif base_url == "https://ai-gateway.vercel.sh/v1":
                api_key = DEFAULT_VERCEL_API_KEY

        # For vLLM, set base_url to local vLLM server address.
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
        self.async_client = openai.AsyncOpenAI(api_key=api_key, base_url=base_url)

    def _build_request(self, prompt: str | list[dict[str, Any]], model: str | None):
        messages = self._normalize_messages(prompt)
        resolved = self._resolve_model(model, "OpenAI")
        extra_body = (
            {"usage": {"include": True}}
            if self.client.base_url == DEFAULT_PRIME_INTELLECT_BASE_URL
            else {}
        )
        return resolved, messages, extra_body

    def completion(self, prompt: str | list[dict[str, Any]], model: str | None = None) -> str:
        model, messages, extra_body = self._build_request(prompt, model)
        response = self.client.chat.completions.create(
            model=model, messages=messages, extra_body=extra_body
        )
        self._track_cost(response, model)
        return response.choices[0].message.content

    async def acompletion(
        self, prompt: str | list[dict[str, Any]], model: str | None = None
    ) -> str:
        model, messages, extra_body = self._build_request(prompt, model)
        response = await self.async_client.chat.completions.create(
            model=model, messages=messages, extra_body=extra_body
        )
        self._track_cost(response, model)
        return response.choices[0].message.content

    def _track_cost(self, response: openai.ChatCompletion, model: str):
        usage = getattr(response, "usage", None)
        if usage is None:
            self.model_call_counts[model] += 1
            raise ValueError("No usage data received. Tracking tokens not possible.")
        self._record_usage(model, usage.prompt_tokens, usage.completion_tokens, usage.total_tokens)
