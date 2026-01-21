"""Timeout utilities for RLM execution."""

import signal
from contextlib import contextmanager
from typing import Any, Generator


class TimeoutError(Exception):
    """Raised when an operation times out."""

    def __init__(self, message: str = "Operation timed out", timeout: float | None = None):
        self.timeout = timeout
        super().__init__(message)


@contextmanager
def timeout_context(seconds: float | None) -> Generator[None, None, None]:
    """
    Context manager that raises TimeoutError after the specified seconds.

    This uses SIGALRM on Unix systems and is not available on Windows.
    If seconds is None or <= 0, no timeout is applied.

    Args:
        seconds: Maximum time in seconds for the operation. None or <= 0 means no timeout.

    Raises:
        TimeoutError: If the operation exceeds the specified time limit.

    Example:
        with timeout_context(30.0):
            result = slow_operation()
    """
    if seconds is None or seconds <= 0:
        yield
        return

    def timeout_handler(signum: int, frame: Any) -> None:
        raise TimeoutError(f"Operation timed out after {seconds}s", timeout=seconds)

    # Store the old handler
    old_handler = signal.signal(signal.SIGALRM, timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)

    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


class TimeoutConfig:
    """Configuration for timeout behavior in RLM operations."""

    def __init__(
        self,
        code_execution_timeout: float | None = 300.0,
        llm_query_timeout: float | None = 120.0,
        total_completion_timeout: float | None = None,
    ):
        """
        Initialize timeout configuration.

        Args:
            code_execution_timeout: Max seconds for each code execution. Default 300s (5 min).
            llm_query_timeout: Max seconds for each LLM query. Default 120s (2 min).
            total_completion_timeout: Max seconds for entire completion call. None means no limit.
        """
        self.code_execution_timeout = code_execution_timeout
        self.llm_query_timeout = llm_query_timeout
        self.total_completion_timeout = total_completion_timeout

    def to_dict(self) -> dict[str, Any]:
        return {
            "code_execution_timeout": self.code_execution_timeout,
            "llm_query_timeout": self.llm_query_timeout,
            "total_completion_timeout": self.total_completion_timeout,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimeoutConfig":
        return cls(
            code_execution_timeout=data.get("code_execution_timeout", 300.0),
            llm_query_timeout=data.get("llm_query_timeout", 120.0),
            total_completion_timeout=data.get("total_completion_timeout"),
        )

    @classmethod
    def no_timeout(cls) -> "TimeoutConfig":
        """Create a configuration with no timeouts."""
        return cls(
            code_execution_timeout=None,
            llm_query_timeout=None,
            total_completion_timeout=None,
        )
