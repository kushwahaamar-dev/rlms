import os
from typing import Any

import openai

from rlm.clients.base_lm import BaseLM

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# Load API key from environment variable
DEFAULT_AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")


class AzureOpenAIClient(BaseLM):
    """LM Client for running models with the Azure OpenAI API."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        azure_endpoint: str | None = None,
        api_version: str | None = None,
        azure_deployment: str | None = None,
        **kwargs,
    ):
        super().__init__(model_name=model_name, **kwargs)

        api_key = api_key or DEFAULT_AZURE_OPENAI_API_KEY
        azure_endpoint = azure_endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
        api_version = api_version or os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")
        azure_deployment = azure_deployment or os.getenv("AZURE_OPENAI_DEPLOYMENT")

        if azure_endpoint is None:
            raise ValueError(
                "azure_endpoint is required for Azure OpenAI client. "
                "Set it via argument or AZURE_OPENAI_ENDPOINT environment variable."
            )

        client_kwargs = {
            "api_key": api_key,
            "azure_endpoint": azure_endpoint,
            "api_version": api_version,
            "azure_deployment": azure_deployment,
        }
        self.client = openai.AzureOpenAI(**client_kwargs)
        self.async_client = openai.AsyncAzureOpenAI(**client_kwargs)
        self.azure_deployment = azure_deployment

    def completion(self, prompt: str | list[dict[str, Any]], model: str | None = None) -> str:
        messages = self._normalize_messages(prompt)
        model = self._resolve_model(model, "Azure OpenAI")
        response = self.client.chat.completions.create(model=model, messages=messages)
        self._track_cost(response, model)
        return response.choices[0].message.content

    async def acompletion(
        self, prompt: str | list[dict[str, Any]], model: str | None = None
    ) -> str:
        messages = self._normalize_messages(prompt)
        model = self._resolve_model(model, "Azure OpenAI")
        response = await self.async_client.chat.completions.create(model=model, messages=messages)
        self._track_cost(response, model)
        return response.choices[0].message.content

    def _track_cost(self, response: openai.ChatCompletion, model: str):
        usage = getattr(response, "usage", None)
        if usage is None:
            self.model_call_counts[model] += 1
            raise ValueError("No usage data received. Tracking tokens not possible.")
        self._record_usage(model, usage.prompt_tokens, usage.completion_tokens, usage.total_tokens)
