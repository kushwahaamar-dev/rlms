"""Formal verification of core RLM domain invariants using Z3.

Each invariant is proved by asserting its negation and checking UNSAT.
Also documents concrete counterexamples exposed in pre-fix formulas
(e.g. unclamped jitter exceeding max_delay; negative max_character_length slicing)
and proves the fixed implementations satisfy all bounds.

Run with:
    /Users/amar/Codes/ak/_overhaul/.venv/bin/python verify/invariants.py
"""

from __future__ import annotations

import sys

from z3 import And, BitVec, If, Int, Not, Or, Real, Solver, unsat


def _prove(name: str, solver: Solver) -> None:
    res = solver.check()
    if res != unsat:
        model = solver.model() if str(res) == "sat" else None
        raise AssertionError(f"FAILED invariant '{name}': expected UNSAT, got {res} (model={model})")
    print(f"[PROVED UNSAT] {name}")


def verify_recursion_depth_termination() -> None:
    """Invariant 1: Recursion depth strictly advances and completion terminates within budget."""
    depth, max_depth, max_iterations = Int("depth"), Int("max_depth"), Int("max_iterations")
    found_iter = Int("found_iter")  # 0..max_iterations-1 if found, else max_iterations (exhausted)

    # 1a. Depth progress: when depth < max_depth, spawned env has env_depth = depth + 1 > depth
    #     and remaining depth budget strictly decreases: (max_depth - env_depth) < (max_depth - depth).
    s = Solver()
    env_depth = depth + 1
    s.add(depth >= 0, max_depth >= 1, depth < max_depth)
    s.add(Not(And(env_depth > depth, max_depth - env_depth < max_depth - depth, env_depth <= max_depth)))
    _prove("1a. strict_depth_progress_toward_max_depth", s)

    # 1b. Root LM call count bound:
    #     - if depth >= max_depth: fallback makes exactly 1 call
    #     - if depth < max_depth and found at iteration k in [0, max_iterations-1]: k+1 calls
    #     - if depth < max_depth and exhausted (found_iter == max_iterations): max_iterations + 1 calls
    s2 = Solver()
    s2.add(depth >= 0, max_depth >= 1, max_iterations >= 1)
    s2.add(found_iter >= 0, found_iter <= max_iterations)
    root_calls = If(
        depth >= max_depth,
        1,
        If(found_iter < max_iterations, found_iter + 1, max_iterations + 1),
    )
    # Negate: root_calls < 1 or root_calls > max_iterations + 1
    s2.add(Or(root_calls < 1, root_calls > max_iterations + 1))
    _prove("1b. root_lm_call_termination_bound", s2)


def verify_repl_output_truncation_bound() -> None:
    """Invariant 2: format_iteration truncation never exceeds budget + marker overhead, even for M <= 0."""
    L = Int("L")  # len(formatted_result) >= 0
    M_raw = Int("M_raw")  # caller-provided max_character_length (any int)
    M = If(M_raw < 0, 0, M_raw)  # fixed clamping: max(0, max_character_length)

    # Prefix length after fixed truncation:
    # If L <= M: prefix_len = L (no truncation)
    # If L > M:  prefix_len = M, omitted = L - M > 0
    prefix_len = If(L <= M, L, M)
    omitted = If(L <= M, 0, L - M)

    s = Solver()
    s.add(L >= 0)
    # Prove: 0 <= prefix_len <= M, prefix_len + omitted == L, omitted >= 0, and (L > M) <=> (omitted > 0)
    inv = And(
        prefix_len >= 0,
        prefix_len <= M,
        prefix_len + omitted == L,
        omitted >= 0,
        If(L > M, omitted > 0, omitted == 0),
    )
    s.add(Not(inv))
    _prove("2. repl_output_truncation_conservation_and_bound", s)


def verify_iteration_stats_soundness() -> None:
    """Invariant 3: RLMChatCompletion.average_iteration_time is total, non-negative, and exact."""
    exec_time = Real("exec_time")
    iter_count = Int("iter_count")

    avg = If(iter_count <= 0, Real("zero"), exec_time / iter_count)

    s = Solver()
    s.add(Real("zero") == 0)
    s.add(exec_time >= 0)
    # For any integer iter_count (including 0 or negative):
    # - if iter_count <= 0: avg == 0
    # - if iter_count > 0:  0 <= avg <= exec_time and avg * iter_count == exec_time
    inv = If(
        iter_count <= 0,
        avg == 0,
        And(avg >= 0, avg <= exec_time, avg * iter_count == exec_time),
    )
    s.add(Not(inv))
    _prove("3. average_iteration_time_soundness", s)


def verify_retry_backoff_bound() -> None:
    """Invariant 4: Clamped exponential backoff with jitter always satisfies 0 <= delay <= max_delay."""
    base_delay = Real("base_delay")
    max_delay = Real("max_delay")
    exp_factor = Real("exp_factor")  # exponential_base ** attempt >= 1
    rand_u = Real("rand_u")  # random.random() in [0, 1)

    raw_delay = base_delay * exp_factor
    capped = If(raw_delay <= max_delay, raw_delay, max_delay)
    jittered = capped * (0.75 + rand_u * 0.5)
    fixed_delay = If(jittered <= max_delay, jittered, max_delay)

    # 4a. Confirm pre-fix unclamped jitter CAN violate delay <= max_delay (counterexample check)
    s_bug = Solver()
    s_bug.add(base_delay > 0, max_delay > 0, exp_factor >= 1, rand_u >= 0, rand_u < 1)
    s_bug.add(jittered > max_delay)
    assert str(s_bug.check()) == "sat", "Expected counterexample for unclamped jitter"
    print(f"[COUNTEREXAMPLE CONFIRMED (pre-fix bug)] unclamped jitter violates delay <= max_delay: {s_bug.model()}")

    # 4b. Prove fixed clamped delay satisfies 0 <= fixed_delay <= max_delay
    s_fix = Solver()
    s_fix.add(base_delay >= 0, max_delay >= 0, exp_factor >= 1, rand_u >= 0, rand_u < 1)
    s_fix.add(Not(And(fixed_delay >= 0, fixed_delay <= max_delay)))
    _prove("4. retry_backoff_with_jitter_clamped_bound", s_fix)


def verify_cost_estimation_invariants() -> None:
    """Invariant 5: Cost estimation is non-negative, monotonic, and additive across models."""
    in1, out1 = Int("in1"), Int("out1")
    in2, out2 = Int("in2"), Int("out2")
    p_in, p_out = Real("p_in"), Real("p_out")

    def cost(i, o):
        return (i / Real("million")) * p_in + (o / Real("million")) * p_out

    s = Solver()
    s.add(Real("million") == 1_000_000)
    s.add(in1 >= 0, out1 >= 0, in2 >= 0, out2 >= 0, p_in >= 0, p_out >= 0)

    c1 = cost(in1, out1)
    c2 = cost(in2, out2)
    c_sum = cost(in1 + in2, out1 + out2)

    # Non-negativity + additivity + monotonicity (adding non-negative tokens never decreases cost)
    inv = And(c1 >= 0, c2 >= 0, c_sum == c1 + c2, c_sum >= c1, c_sum >= c2)
    s.add(Not(inv))
    _prove("5. cost_estimation_nonneg_monotonic_additive", s)


def verify_context_versioning_invariants() -> None:
    """Invariant 6: Persistent LocalREPL context_count is monotonic and auto-increment never collides."""
    count0 = Int("count0")
    explicit_idx = Int("explicit_idx")

    # Case A: auto-increment (index = count0), count1 = max(count0, count0 + 1) = count0 + 1
    s_auto = Solver()
    s_auto.add(count0 >= 0)
    idx_auto = count0
    count1_auto = If(count0 >= idx_auto + 1, count0, idx_auto + 1)
    # Next auto-increment index is count1_auto > idx_auto (no collision) and count1_auto == count0 + 1
    s_auto.add(Not(And(count1_auto == count0 + 1, count1_auto > idx_auto, idx_auto >= 0)))
    _prove("6a. context_auto_increment_strict_monotonicity", s_auto)

    # Case B: explicit index >= 0, count1 = max(count0, explicit_idx + 1)
    s_exp = Solver()
    s_exp.add(count0 >= 0, explicit_idx >= 0)
    count1_exp = If(count0 >= explicit_idx + 1, count0, explicit_idx + 1)
    # Count never decreases and always covers explicit_idx (count1_exp >= explicit_idx + 1)
    s_exp.add(Not(And(count1_exp >= count0, count1_exp >= explicit_idx + 1)))
    _prove("6b. context_explicit_index_count_bound", s_exp)


def verify_socket_framing_protocol() -> None:
    """Invariant 7: 4-byte unsigned big-endian framing header round-trips losslessly for all 32-bit lengths."""
    L = BitVec("L", 32)
    # Encode big-endian 4 bytes and decode back
    b0 = (L >> 24) & 0xFF
    b1 = (L >> 16) & 0xFF
    b2 = (L >> 8) & 0xFF
    b3 = L & 0xFF
    decoded = (b0 << 24) | (b1 << 16) | (b2 << 8) | b3

    s = Solver()
    s.add(decoded != L)
    _prove("7. socket_4byte_big_endian_length_bijection", s)


def main() -> int:
    verify_recursion_depth_termination()
    verify_repl_output_truncation_bound()
    verify_iteration_stats_soundness()
    verify_retry_backoff_bound()
    verify_cost_estimation_invariants()
    verify_context_versioning_invariants()
    verify_socket_framing_protocol()
    print("\nAll 7 Z3 domain invariant suites PROVED (UNSAT on negation).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
