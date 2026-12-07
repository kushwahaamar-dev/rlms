from typing import Any

import anthropic

from rlm.clients.base_lm import BaseLM


class AnthropicClient(BaseLM):
    """LM Client for running models with the Anthropic API."""

    def __init__(
        self,
        api_key: str,
        model_name: str | None = None,
        max_tokens: int = 32768,
        **kwargs,
    ):
        super().__init__(model_name=model_name, **kwargs)
        self.client = anthropic.Anthropic(api_key=api_key)
        self.async_client = anthropic.AsyncAnthropic(api_key=api_key)
        self.max_tokens = max_tokens

    def _build_kwargs(self, prompt: str | list[dict[str, Any]], model: str | None) -> tuple[str, dict[str, Any]]:
        messages, system = self._prepare_messages(prompt)
        resolved = self._resolve_model(model, "Anthropic")
        kwargs: dict[str, Any] = {"model": resolved, "max_tokens": self.max_tokens, "messages": messages}
        if system:
            kwargs["system"] = system
        return resolved, kwargs

    def completion(self, prompt: str | list[dict[str, Any]], model: str | None = None) -> str:
        model, kwargs = self._build_kwargs(prompt, model)
        response = self.client.messages.create(**kwargs)
        self._track_cost(response, model)
        return response.content[0].text

    async def acompletion(
        self, prompt: str | list[dict[str, Any]], model: str | None = None
    ) -> str:
        model, kwargs = self._build_kwargs(prompt, model)
        response = await self.async_client.messages.create(**kwargs)
        self._track_cost(response, model)
        return response.content[0].text

    def _prepare_messages(
        self, prompt: str | list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Prepare messages and extract system prompt for Anthropic API."""
        system = None
        if isinstance(prompt, str):
            return [{"role": "user", "content": prompt}], None
        if isinstance(prompt, list) and all(isinstance(item, dict) for item in prompt):
            messages = []
            for msg in prompt:
                if msg.get("role") == "system":
                    system = msg.get("content")
                else:
                    messages.append(msg)
            return messages, system
        raise ValueError(f"Invalid prompt type: {type(prompt)}")

    def _track_cost(self, response: anthropic.types.Message, model: str):
        self._record_usage(model, response.usage.input_tokens, response.usage.output_tokens)
