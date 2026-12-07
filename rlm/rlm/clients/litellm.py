from typing import Any

import litellm

from rlm.clients.base_lm import BaseLM


class LiteLLMClient(BaseLM):
    """LM Client for running models with LiteLLM."""

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs,
    ):
        super().__init__(model_name=model_name, **kwargs)
        self.api_key = api_key
        self.api_base = api_base

    def _build_kwargs(self, prompt: str | list[dict[str, Any]], model: str | None) -> tuple[str, dict[str, Any]]:
        messages = self._normalize_messages(prompt)
        resolved = self._resolve_model(model, "LiteLLM")
        kwargs: dict[str, Any] = {"model": resolved, "messages": messages}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.api_base:
            kwargs["api_base"] = self.api_base
        return resolved, kwargs

    def completion(self, prompt: str | list[dict[str, Any]], model: str | None = None) -> str:
        model, kwargs = self._build_kwargs(prompt, model)
        response = litellm.completion(**kwargs)
        self._track_cost(response, model)
        return response.choices[0].message.content

    async def acompletion(
        self, prompt: str | list[dict[str, Any]], model: str | None = None
    ) -> str:
        model, kwargs = self._build_kwargs(prompt, model)
        response = await litellm.acompletion(**kwargs)
        self._track_cost(response, model)
        return response.choices[0].message.content

    def _track_cost(self, response, model: str):
        self._record_usage(
            model,
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
            response.usage.total_tokens,
        )
