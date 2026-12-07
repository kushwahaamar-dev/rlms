import os
from typing import Any

from google import genai
from google.genai import types

from rlm.clients.base_lm import BaseLM

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

DEFAULT_GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


class GeminiClient(BaseLM):
    """LM Client for running models with the Google Gemini API (google-genai SDK)."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = "gemini-2.5-flash",
        **kwargs,
    ):
        super().__init__(model_name=model_name, **kwargs)
        api_key = api_key if api_key is not None else DEFAULT_GEMINI_API_KEY
        if api_key is None:
            raise ValueError(
                "Gemini API key is required. Set GEMINI_API_KEY env var or pass api_key."
            )
        self.client = genai.Client(api_key=api_key)

    def _build_request(self, prompt: str | list[dict[str, Any]], model: str | None):
        contents, system_instruction = self._prepare_contents(prompt)
        resolved = self._resolve_model(model, "Gemini")
        config = (
            types.GenerateContentConfig(system_instruction=system_instruction)
            if system_instruction
            else None
        )
        return resolved, contents, config

    def completion(self, prompt: str | list[dict[str, Any]], model: str | None = None) -> str:
        model, contents, config = self._build_request(prompt, model)
        response = self.client.models.generate_content(model=model, contents=contents, config=config)
        self._track_cost(response, model)
        return response.text

    async def acompletion(
        self, prompt: str | list[dict[str, Any]], model: str | None = None
    ) -> str:
        model, contents, config = self._build_request(prompt, model)
        response = await self.client.aio.models.generate_content(
            model=model, contents=contents, config=config
        )
        self._track_cost(response, model)
        return response.text

    def _prepare_contents(
        self, prompt: str | list[dict[str, Any]]
    ) -> tuple[list[types.Content] | str, str | None]:
        """Prepare contents and extract system instruction for Gemini API."""
        if isinstance(prompt, str):
            return prompt, None

        if isinstance(prompt, list) and all(isinstance(item, dict) for item in prompt):
            system_instruction = None
            contents = []
            for msg in prompt:
                role = msg.get("role")
                content = msg.get("content", "")
                if role == "system":
                    system_instruction = content
                else:
                    gemini_role = "model" if role == "assistant" else "user"
                    contents.append(types.Content(role=gemini_role, parts=[types.Part(text=content)]))
            return contents, system_instruction

        raise ValueError(f"Invalid prompt type: {type(prompt)}")

    def _track_cost(self, response: types.GenerateContentResponse, model: str):
        usage = response.usage_metadata
        if usage:
            self._record_usage(
                model,
                usage.prompt_token_count or 0,
                usage.candidates_token_count or 0,
            )
        else:
            self.model_call_counts[model] += 1
            self.last_prompt_tokens = 0
            self.last_completion_tokens = 0
