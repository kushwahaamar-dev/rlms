"""Hypothesis property-based tests for RLM invariants and git-history regressions.

Covers commits:
- 70a6e09: iteration statistics tracking (RLMChatCompletion.average_iteration_time, serialization)
- ded6f7f: retry logic with exponential backoff (+ clamped jitter bound bug fix)
- 2aacfcf: configurable timeout support (TimeoutConfig, timeout_context)
- 389462b: cost estimation tracking (+ longest-key partial match bug fix)
Plus core RLM invariants:
- Recursion depth termination & iteration budget bounds
- Code-block & FINAL(...) parsing soundness
- REPL output truncation bounds (+ negative max_character_length bug fix)
- QueryMetadata length conservation & LocalREPL context versioning/isolation
- Socket framing protocol under arbitrary 1-byte fragmentation (+ partial header read bug fix)
"""

from __future__ import annotations

import json
import math
import struct
from unittest.mock import Mock, patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import rlm.core.rlm as rlm_module
from rlm import RLM
from rlm.core.comms_utils import socket_recv
from rlm.core.types import (
    CodeBlock,
    ModelUsageSummary,
    QueryMetadata,
    REPLResult,
    RLMChatCompletion,
    RLMIteration,
    UsageSummary,
)
from rlm.environments.local_repl import LocalREPL
from rlm.utils.cost_estimation import (
    MODEL_PRICING,
    CostEstimate,
    estimate_cost,
    estimate_from_usage_summary,
    get_model_pricing,
)
from rlm.utils.parsing import (
    find_code_blocks,
    find_final_answer,
    format_execution_result,
    format_iteration,
)
from rlm.utils.rlm_utils import RetryConfig, filter_sensitive_keys, retry_with_backoff
from rlm.utils.timeout import TimeoutConfig, timeout_context

# ---------------------------------------------------------------------------
# 1. Commit 70a6e09: Iteration statistics & serialization invariants
# ---------------------------------------------------------------------------


@given(
    exec_time=st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
    iter_count=st.integers(min_value=-5, max_value=10_000),
    code_execs=st.integers(min_value=0, max_value=10_000),
)
def test_prop_iteration_stats_and_roundtrip(exec_time: float, iter_count: int, code_execs: int):
    usage = UsageSummary(
        model_usage_summaries={"m": ModelUsageSummary(total_calls=1, total_input_tokens=10, total_output_tokens=5)}
    )
    comp = RLMChatCompletion(
        root_model="m",
        prompt="p",
        response="r",
        usage_summary=usage,
        execution_time=exec_time,
        iteration_count=iter_count,
        total_code_executions=code_execs,
    )
    if iter_count <= 0:
        assert comp.average_iteration_time == 0.0
    else:
        assert 0.0 <= comp.average_iteration_time <= exec_time + 1e-9
        assert math.isclose(comp.average_iteration_time * iter_count, exec_time, rel_tol=1e-9, abs_tol=1e-9)

    restored = RLMChatCompletion.from_dict(comp.to_dict())
    assert restored.iteration_count == iter_count
    assert restored.total_code_executions == code_execs
    assert restored.execution_time == exec_time


# ---------------------------------------------------------------------------
# 2. Commit ded6f7f: Retry backoff & clamped jitter bound
# ---------------------------------------------------------------------------


@given(
    max_retries=st.integers(min_value=0, max_value=6),
    base_delay=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    max_delay=st.floats(min_value=0.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    exp_base=st.floats(min_value=1.0, max_value=4.0, allow_nan=False, allow_infinity=False),
    jitter=st.booleans(),
)
@settings(max_examples=80)
def test_prop_retry_backoff_never_exceeds_max_delay(
    max_retries: int, base_delay: float, max_delay: float, exp_base: float, jitter: bool
):
    sleeps: list[float] = []
    calls = 0

    @retry_with_backoff(
        max_retries=max_retries,
        base_delay=base_delay,
        max_delay=max_delay,
        exponential_base=exp_base,
        jitter=jitter,
        retryable_exceptions=(RuntimeError,),
    )
    def always_fail():
        nonlocal calls
        calls += 1
        raise RuntimeError("boom")

    with patch("rlm.utils.rlm_utils.time.sleep", side_effect=sleeps.append):
        with pytest.raises(RuntimeError):
            always_fail()

    assert calls == max_retries + 1
    assert len(sleeps) == max_retries
    for d in sleeps:
        assert 0.0 <= d <= max_delay + 1e-12


@given(
    max_retries=st.integers(min_value=0, max_value=20),
    base_delay=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    max_delay=st.floats(min_value=0.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
    exp_base=st.floats(min_value=1.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    jitter=st.booleans(),
)
def test_prop_retry_config_roundtrip(max_retries, base_delay, max_delay, exp_base, jitter):
    cfg = RetryConfig(
        max_retries=max_retries,
        base_delay=base_delay,
        max_delay=max_delay,
        exponential_base=exp_base,
        jitter=jitter,
    )
    restored = RetryConfig.from_dict(cfg.to_dict())
    assert restored.to_dict() == cfg.to_dict()


# ---------------------------------------------------------------------------
# 3. Commit 2aacfcf: TimeoutConfig & timeout_context invariants
# ---------------------------------------------------------------------------


@given(
    code_t=st.one_of(st.none(), st.floats(min_value=0.1, max_value=3600.0, allow_nan=False)),
    llm_t=st.one_of(st.none(), st.floats(min_value=0.1, max_value=3600.0, allow_nan=False)),
    total_t=st.one_of(st.none(), st.floats(min_value=0.1, max_value=7200.0, allow_nan=False)),
)
def test_prop_timeout_config_roundtrip(code_t, llm_t, total_t):
    cfg = TimeoutConfig(
        code_execution_timeout=code_t,
        llm_query_timeout=llm_t,
        total_completion_timeout=total_t,
    )
    restored = TimeoutConfig.from_dict(cfg.to_dict())
    assert restored.to_dict() == cfg.to_dict()


@given(seconds=st.one_of(st.none(), st.floats(max_value=0.0, allow_nan=False, allow_infinity=False)))
def test_prop_timeout_context_nonpositive_is_noop(seconds):
    executed = False
    with timeout_context(seconds):
        executed = True
    assert executed


# ---------------------------------------------------------------------------
# 4. Commit 389462b: Cost estimation & longest-key partial match
# ---------------------------------------------------------------------------


@given(
    model=st.sampled_from(list(MODEL_PRICING.keys())),
    in1=st.integers(min_value=0, max_value=50_000_000),
    out1=st.integers(min_value=0, max_value=50_000_000),
    in2=st.integers(min_value=0, max_value=50_000_000),
    out2=st.integers(min_value=0, max_value=50_000_000),
)
def test_prop_cost_estimation_nonneg_monotonic_additive(model, in1, out1, in2, out2):
    c1 = estimate_cost(model, in1, out1)
    c2 = estimate_cost(model, in2, out2)
    c_sum = estimate_cost(model, in1 + in2, out1 + out2)
    assert c1 >= 0.0 and c2 >= 0.0
    assert c_sum >= c1 and c_sum >= c2
    assert math.isclose(c_sum, c1 + c2, rel_tol=1e-9, abs_tol=1e-12)


@given(
    base_model=st.sampled_from(
        ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo", "o1-mini", "gemini-2.0-flash-thinking"]
    ),
    suffix=st.from_regex(r"-[0-9]{4}-[0-9]{2}-[0-9]{2}", fullmatch=True),
)
def test_prop_versioned_model_matches_most_specific_key(base_model: str, suffix: str):
    """Regression: gpt-4o-mini-YYYY-MM-DD must match gpt-4o-mini, not gpt-4."""
    assert get_model_pricing(base_model + suffix) == MODEL_PRICING[base_model]


@given(
    entries=st.dictionaries(
        keys=st.sampled_from(["gpt-4o", "gpt-4o-mini", "claude-3.5-sonnet", "gemini-2.0-flash"]),
        values=st.tuples(
            st.integers(min_value=0, max_value=1_000_000),
            st.integers(min_value=0, max_value=1_000_000),
        ),
        min_size=0,
        max_size=4,
    )
)
def test_prop_usage_summary_cost_conservation(entries):
    summary = UsageSummary(
        model_usage_summaries={
            m: ModelUsageSummary(total_calls=1, total_input_tokens=i, total_output_tokens=o)
            for m, (i, o) in entries.items()
        }
    )
    est = estimate_from_usage_summary(summary)
    assert math.isclose(est.total_cost, sum(est.cost_breakdown.values()), rel_tol=1e-9, abs_tol=1e-12)
    restored = CostEstimate.from_dict(est.to_dict())
    assert restored.total_cost == est.total_cost
    assert restored.cost_breakdown == est.cost_breakdown


# ---------------------------------------------------------------------------
# 5. Core parsing & REPL output truncation invariants
# ---------------------------------------------------------------------------


_SAFE_CODE_LINE = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N", "Zs"), blacklist_characters="`"),
    min_size=1,
    max_size=40,
).filter(lambda s: s.strip() != "" and "```" not in s)


@given(blocks=st.lists(_SAFE_CODE_LINE, min_size=0, max_size=5))
def test_prop_find_code_blocks_roundtrip(blocks: list[str]):
    parts = [f"Intro text\n```python\nignored = 1\n```\n"]
    for b in blocks:
        parts.append(f"```repl\n{b}\n```\n")
    text = "\n".join(parts)
    extracted = find_code_blocks(text)
    assert extracted == [b.strip() for b in blocks]


@given(
    answer=st.text(
        alphabet=st.characters(whitelist_categories=("L", "N", "Zs"), blacklist_characters="()"),
        min_size=1,
        max_size=80,
    ).filter(lambda s: s.strip() != "")
)
def test_prop_find_final_answer_line_anchored(answer: str):
    text = f"Some reasoning\nFINAL({answer})\nTrailing"
    assert find_final_answer(text) == answer.strip()
    inline_only = f"Here is not line-start FINAL({answer})"
    assert find_final_answer(inline_only) is None


@given(
    stdout=st.text(min_size=0, max_size=500),
    max_len=st.integers(min_value=-20, max_value=600),
)
def test_prop_format_iteration_truncation_bound(stdout: str, max_len: int):
    res = REPLResult(stdout=stdout, stderr="", locals={})
    formatted = format_execution_result(res)
    iteration = RLMIteration(
        prompt="p",
        response="r",
        code_blocks=[CodeBlock(code="print(x)", result=res)],
    )
    msgs = format_iteration(iteration, max_character_length=max_len)
    assert len(msgs) == 2
    output_section = msgs[1]["content"].split("REPL output:\n", 1)[1]
    effective_max = max(0, max_len)
    if len(formatted) <= effective_max:
        assert output_section == formatted
    else:
        omitted = len(formatted) - effective_max
        expected = f"{formatted[:effective_max]}... + [{omitted} chars...]"
        assert output_section == expected


# ---------------------------------------------------------------------------
# 6. Recursion depth termination, QueryMetadata & LocalREPL invariants
# ---------------------------------------------------------------------------


@given(
    depth=st.integers(min_value=1, max_value=5),
    max_depth=st.integers(min_value=1, max_value=5),
    max_iterations=st.integers(min_value=1, max_value=4),
)
@settings(max_examples=20, deadline=None)
def test_prop_rlm_depth_and_iteration_termination_bound(depth: int, max_depth: int, max_iterations: int):
    mock_lm = Mock()
    mock_lm.model_name = "mock"
    mock_lm.completion.return_value = "No final answer yet"
    mock_lm.get_usage_summary.return_value = UsageSummary(
        model_usage_summaries={"mock": ModelUsageSummary(1, 10, 5)}
    )
    mock_lm.get_last_usage.return_value = mock_lm.get_usage_summary.return_value

    with patch.object(rlm_module, "get_client", return_value=mock_lm):
        rlm = RLM(
            backend="openai",
            backend_kwargs={"model_name": "mock"},
            depth=depth,
            max_depth=max_depth,
            max_iterations=max_iterations,
        )
        result = rlm.completion("hello context")

    if depth >= max_depth:
        assert result == "No final answer yet"
        assert mock_lm.completion.call_count == 1
    else:
        assert isinstance(result, RLMChatCompletion)
        assert result.iteration_count == max_iterations
        assert mock_lm.completion.call_count == max_iterations + 1


@given(
    prompt=st.one_of(
        st.text(max_size=200),
        st.lists(st.text(max_size=50), max_size=20),
        st.dictionaries(st.text(min_size=1, max_size=10), st.text(max_size=50), max_size=10),
    )
)
def test_prop_query_metadata_length_conservation(prompt):
    meta = QueryMetadata(prompt)
    assert meta.context_total_length == sum(meta.context_lengths)
    assert all(n >= 0 for n in meta.context_lengths)


@given(
    payloads=st.lists(
        st.one_of(st.text(max_size=50), st.dictionaries(st.text(min_size=1, max_size=8), st.integers(), max_size=5)),
        min_size=1,
        max_size=5,
    )
)
@settings(max_examples=25, deadline=None)
def test_prop_local_repl_context_versioning_and_isolation(payloads):
    with LocalREPL() as repl:
        for i, p in enumerate(payloads):
            idx = repl.add_context(p)
            assert idx == i
            assert repl.get_context_count() == i + 1
            if isinstance(p, dict):
                p["__mutated_after_add__"] = 999
                assert "__mutated_after_add__" not in repl.locals[f"context_{i}"]
        assert repl.locals["context"] == repl.locals["context_0"]


# ---------------------------------------------------------------------------
# 7. Socket framing protocol under arbitrary byte fragmentation + sensitive keys
# ---------------------------------------------------------------------------


class _FragmentedSocket:
    """Fake socket delivering at most `step` bytes per recv_into call."""

    def __init__(self, data: bytes, step: int):
        self._data = data
        self._pos = 0
        self._step = step

    def recv_into(self, view: memoryview) -> int:
        if self._pos >= len(self._data):
            return 0
        n = min(len(view), self._step, len(self._data) - self._pos)
        view[:n] = self._data[self._pos : self._pos + n]
        self._pos += n
        return n


@given(
    payload=st.dictionaries(
        st.text(min_size=1, max_size=12),
        st.one_of(st.integers(-1000, 1000), st.text(max_size=40), st.booleans()),
        max_size=8,
    ),
    step=st.integers(min_value=1, max_value=17),
)
def test_prop_socket_recv_handles_arbitrary_fragmentation(payload: dict, step: int):
    raw = json.dumps(payload).encode("utf-8")
    wire = struct.pack(">I", len(raw)) + raw
    fake_sock = _FragmentedSocket(wire, step=step)
    assert socket_recv(fake_sock) == payload


@given(
    kwargs=st.dictionaries(
        st.sampled_from(["api_key", "OPENAI_API_KEY", "my_api_Key", "model_name", "temperature", "base_url"]),
        st.text(max_size=20),
    )
)
def test_prop_filter_sensitive_keys_strips_all_api_keys(kwargs: dict[str, str]):
    filtered = filter_sensitive_keys(kwargs)
    for k in filtered:
        assert not ("api" in k.lower() and "key" in k.lower())
    for k, v in kwargs.items():
        if not ("api" in k.lower() and "key" in k.lower()):
            assert filtered[k] == v
