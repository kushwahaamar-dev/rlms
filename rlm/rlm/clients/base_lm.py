from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any

from rlm.core.types import ModelUsageSummary, UsageSummary


class BaseLM(ABC):
    """
    Base class for all language model routers / clients. When the RLM makes sub-calls, it currently
    does so in a model-agnostic way, so this class provides a base interface for all language models.
    """

    def __init__(self, model_name: str | None, **kwargs):
        self.model_name = model_name
        self.kwargs = kwargs
        self.model_call_counts: dict[str, int] = defaultdict(int)
        self.model_input_tokens: dict[str, int] = defaultdict(int)
        self.model_output_tokens: dict[str, int] = defaultdict(int)
        self.model_total_tokens: dict[str, int] = defaultdict(int)
        self.last_prompt_tokens: int = 0
        self.last_completion_tokens: int = 0

    @staticmethod
    def _normalize_messages(prompt: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
        if isinstance(prompt, str):
            return [{"role": "user", "content": prompt}]
        if isinstance(prompt, list) and all(isinstance(item, dict) for item in prompt):
            return prompt
        raise ValueError(f"Invalid prompt type: {type(prompt)}")

    def _resolve_model(self, model: str | None, client_label: str) -> str:
        resolved = model or self.model_name
        if not resolved:
            raise ValueError(f"Model name is required for {client_label} client.")
        return resolved

    def _record_usage(
        self, model: str, input_tokens: int, output_tokens: int, total_tokens: int | None = None
    ) -> None:
        self.model_call_counts[model] += 1
        self.model_input_tokens[model] += input_tokens
        self.model_output_tokens[model] += output_tokens
        self.model_total_tokens[model] += (
            total_tokens if total_tokens is not None else input_tokens + output_tokens
        )
        self.last_prompt_tokens = input_tokens
        self.last_completion_tokens = output_tokens

    @abstractmethod
    def completion(self, prompt: str | dict[str, Any]) -> str:
        raise NotImplementedError

    @abstractmethod
    async def acompletion(self, prompt: str | dict[str, Any]) -> str:
        raise NotImplementedError

    def get_usage_summary(self) -> UsageSummary:
        """Get cost summary for all model calls."""
        return UsageSummary(
            model_usage_summaries={
                model: ModelUsageSummary(
                    total_calls=self.model_call_counts[model],
                    total_input_tokens=self.model_input_tokens[model],
                    total_output_tokens=self.model_output_tokens[model],
                )
                for model in self.model_call_counts
            }
        )

    def get_last_usage(self) -> ModelUsageSummary:
        """Get the last cost summary of the model."""
        return ModelUsageSummary(
            total_calls=1,
            total_input_tokens=self.last_prompt_tokens,
            total_output_tokens=self.last_completion_tokens,
        )
