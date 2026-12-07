"""
Parsing utilities for RLM trajectories.
"""

import re
from typing import TYPE_CHECKING

from rlm.core.types import REPLResult, RLMIteration

if TYPE_CHECKING:
    from rlm.environments.base_env import BaseEnv

_CODE_BLOCK_RE = re.compile(r"```repl\s*\n(.*?)\n```", re.DOTALL)
_FINAL_VAR_RE = re.compile(r"^\s*FINAL_VAR\((.*?)\)", re.MULTILINE | re.DOTALL)
_FINAL_RE = re.compile(r"^\s*FINAL\((.*?)\)", re.MULTILINE | re.DOTALL)
_DISPLAY_TYPES = (str, int, float, bool, list, dict, tuple)


def find_code_blocks(text: str) -> list[str]:
    """Find REPL code blocks wrapped in ```repl ... ``` fences."""
    if "```repl" not in text:
        return []
    return [m.group(1).strip() for m in _CODE_BLOCK_RE.finditer(text)]


def find_final_answer(text: str, environment: "BaseEnv | None" = None) -> str | None:
    """
    Find FINAL(...) or FINAL_VAR(...) statement in response and return the final answer string.

    If FINAL_VAR is found and an environment is provided, executes code to retrieve the variable value.
    Returns None if neither pattern is found.
    """
    if "FINAL" not in text:
        return None

    # Check for FINAL_VAR pattern first - must be at start of line
    if "FINAL_VAR(" in text:
        match = _FINAL_VAR_RE.search(text)
        if match:
            variable_name = match.group(1).strip().strip('"').strip("'")
            if environment is not None:
                result = environment.execute_code(f"print(FINAL_VAR({variable_name!r}))")
                final_answer = result.stdout.strip()
                if final_answer == "":
                    final_answer = result.stderr.strip() or ""
                return final_answer
            return None

    # Check for FINAL pattern - must be at start of line
    match = _FINAL_RE.search(text)
    if match:
        return match.group(1).strip()

    return None


def format_iteration(
    iteration: RLMIteration, max_character_length: int = 20000
) -> list[dict[str, str]]:
    """
    Format an RLM iteration (including all code blocks) to append to the message history for
    the prompt of the LM in the next iteration. Truncates code execution results that exceed
    max_character_length.
    """
    max_character_length = max(0, max_character_length)
    messages = [{"role": "assistant", "content": iteration.response}]

    for code_block in iteration.code_blocks:
        result = format_execution_result(code_block.result)
        if len(result) > max_character_length:
            result = (
                f"{result[:max_character_length]}"
                f"... + [{len(result) - max_character_length} chars...]"
            )

        messages.append(
            {
                "role": "user",
                "content": f"Code executed:\n```python\n{code_block.code}\n```\n\nREPL output:\n{result}",
            }
        )
    return messages


def format_execution_result(result: REPLResult) -> str:
    """Format the execution result as a string for display."""
    result_parts = []

    if result.stdout:
        result_parts.append(f"\n{result.stdout}")

    if result.stderr:
        result_parts.append(f"\n{result.stderr}")

    important_vars = [
        key
        for key, value in result.locals.items()
        if not key.startswith("_") and isinstance(value, _DISPLAY_TYPES)
    ]
    if important_vars:
        result_parts.append(f"REPL variables: {important_vars}\n")

    return "\n\n".join(result_parts) if result_parts else "No output"


def convert_context_for_repl(context):
    """Convert REPL context to (context_data, context_str) tuple."""
    if isinstance(context, str):
        return None, context
    if isinstance(context, list) and context and isinstance(context[0], dict) and "content" in context[0]:
        return [msg.get("content", "") for msg in context], None
    return context, None
