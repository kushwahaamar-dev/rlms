"""Cost estimation utilities for RLM API usage tracking."""

from typing import Any


# Pricing per 1M tokens (input cost, output cost) in USD
# Updated as of January 2025 - prices may change
MODEL_PRICING: dict[str, tuple[float, float]] = {
    # OpenAI models
    "gpt-4": (30.0, 60.0),
    "gpt-4-turbo": (10.0, 30.0),
    "gpt-4o": (5.0, 15.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-3.5-turbo": (0.50, 1.50),
    "o1": (15.0, 60.0),
    "o1-mini": (3.0, 12.0),
    # Anthropic models
    "claude-3-opus": (15.0, 75.0),
    "claude-3-sonnet": (3.0, 15.0),
    "claude-3-haiku": (0.25, 1.25),
    "claude-3.5-sonnet": (3.0, 15.0),
    "claude-3.5-haiku": (0.80, 4.0),
    # Google Gemini models
    "gemini-1.5-pro": (1.25, 5.0),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.0-flash-thinking": (0.10, 0.40),
    # Default for unknown models
    "default": (1.0, 3.0),
}


_SORTED_PRICING: tuple[tuple[str, tuple[float, float]], ...] = tuple(
    sorted(
        ((k, v) for k, v in MODEL_PRICING.items() if k != "default"),
        key=lambda item: len(item[0]),
        reverse=True,
    )
)


def get_model_pricing(model_name: str) -> tuple[float, float]:
    """
    Get the pricing for a given model.

    Uses exact match first, then longest-key partial match (so e.g.
    "gpt-4o-mini-2024-07-18" matches "gpt-4o-mini" rather than "gpt-4").

    Args:
        model_name: Name of the model.

    Returns:
        Tuple of (input_cost_per_1m, output_cost_per_1m) in USD.
    """
    if model_name in MODEL_PRICING:
        return MODEL_PRICING[model_name]

    model_lower = model_name.lower()
    if model_lower in MODEL_PRICING:
        return MODEL_PRICING[model_lower]

    for known_model, pricing in _SORTED_PRICING:
        if known_model in model_lower:
            return pricing

    return MODEL_PRICING["default"]


def estimate_cost(
    model_name: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """
    Estimate the cost for a given model and token usage.

    Args:
        model_name: Name of the model.
        input_tokens: Number of input tokens.
        output_tokens: Number of output tokens.

    Returns:
        Estimated cost in USD.
    """
    input_price, output_price = get_model_pricing(model_name)

    # Convert from per-1M to actual tokens
    input_cost = (input_tokens / 1_000_000) * input_price
    output_cost = (output_tokens / 1_000_000) * output_price

    return input_cost + output_cost


class CostEstimate:
    """Cost estimate for an RLM completion."""

    def __init__(
        self,
        total_cost: float = 0.0,
        cost_breakdown: dict[str, float] | None = None,
    ):
        """
        Initialize cost estimate.

        Args:
            total_cost: Total estimated cost in USD.
            cost_breakdown: Per-model cost breakdown.
        """
        self.total_cost = total_cost
        self.cost_breakdown = cost_breakdown or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cost": self.total_cost,
            "total_cost_formatted": f"${self.total_cost:.6f}",
            "cost_breakdown": self.cost_breakdown,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CostEstimate":
        return cls(
            total_cost=data.get("total_cost", 0.0),
            cost_breakdown=data.get("cost_breakdown", {}),
        )

    def __repr__(self) -> str:
        return f"CostEstimate(total=${self.total_cost:.6f}, models={list(self.cost_breakdown.keys())})"


def estimate_from_usage_summary(usage_summary: Any) -> CostEstimate:
    """
    Calculate cost estimate from a UsageSummary object.

    Args:
        usage_summary: UsageSummary with model_usage_summaries dict.

    Returns:
        CostEstimate with total cost and per-model breakdown.
    """
    total_cost = 0.0
    cost_breakdown: dict[str, float] = {}

    if hasattr(usage_summary, "model_usage_summaries"):
        for model_name, model_usage in usage_summary.model_usage_summaries.items():
            model_cost = estimate_cost(
                model_name=model_name,
                input_tokens=model_usage.total_input_tokens,
                output_tokens=model_usage.total_output_tokens,
            )
            cost_breakdown[model_name] = model_cost
            total_cost += model_cost

    return CostEstimate(total_cost=total_cost, cost_breakdown=cost_breakdown)
