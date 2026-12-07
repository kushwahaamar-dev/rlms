"""Repeatable benchmark suite for RLM core hot paths.

Measures:
1. Parser hot path: find_code_blocks + find_final_answer (non-final & final) + format_iteration
2. LocalREPL context loading (500KB string + 2000-item dict)
3. LocalREPL code execution loop (100 sequential steps)
4. Socket IPC round-trip (2MB payload over loopback TCP)
5. RLMLogger trajectory JSONL logging (200 iterations)
6. LMHandler start/stop lifecycle (10 cycles)
"""

from __future__ import annotations

import socket
import statistics
import tempfile
import threading
import time
from typing import Callable

from rlm.clients.base_lm import BaseLM
from rlm.core.comms_utils import socket_recv, socket_send
from rlm.core.lm_handler import LMHandler
from rlm.core.types import (
    CodeBlock,
    ModelUsageSummary,
    REPLResult,
    RLMIteration,
    UsageSummary,
)
from rlm.environments.local_repl import LocalREPL
from rlm.logger.rlm_logger import RLMLogger
from rlm.utils.parsing import find_code_blocks, find_final_answer, format_iteration


class _NoOpLM(BaseLM):
    def __init__(self):
        super().__init__(model_name="noop")

    def completion(self, prompt):
        return "ok"

    async def acompletion(self, prompt):
        return "ok"

    def get_usage_summary(self):
        return UsageSummary(
            model_usage_summaries={"noop": ModelUsageSummary(0, 0, 0)}
        )

    def get_last_usage(self):
        return self.get_usage_summary()


def bench(name: str, fn: Callable[[], None], runs: int = 9, warmup: int = 2) -> dict:
    for _ in range(warmup):
        fn()
    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    med = statistics.median(samples_ms)
    lo = min(samples_ms)
    hi = max(samples_ms)
    print(f"{name:38s}  median={med:8.3f} ms  (min={lo:7.3f}, max={hi:7.3f}, runs={runs})")
    return {"name": name, "median_ms": med, "min_ms": lo, "max_ms": hi, "runs": runs}


def main() -> None:
    # 1. Parser hot path: 20KB non-final response with 3 repl blocks + large REPL output
    filler = "Reasoning about the context chunk and analyzing intermediate results. " * 250
    sample_response = (
        f"{filler}\n"
        "```repl\nx = len(context)\nprint(x)\n```\n"
        f"{filler[:2000]}\n"
        "```repl\nchunks = [context[i:i+1000] for i in range(0, 10000, 1000)]\n```\n"
        f"{filler[:2000]}\n"
        "```repl\nprint(len(chunks))\n```\n"
    )
    large_result = REPLResult(
        stdout="line of output\n" * 4000,  # ~60KB > 20KB truncation limit
        stderr="",
        locals={f"var_{i}": i for i in range(30)} | {"_internal": 1, "__builtins__": {}},
        execution_time=0.01,
    )
    sample_iter = RLMIteration(
        prompt="test",
        response=sample_response,
        code_blocks=[CodeBlock(code="print(x)", result=large_result)],
    )

    def bench_parser():
        for _ in range(200):
            find_code_blocks(sample_response)
            find_final_answer(sample_response)
            format_iteration(sample_iter)

    # 2. LocalREPL context loading (500KB str + 2000-entry dict)
    big_str = "A" * 500_000
    big_dict = {f"doc_{i}": f"content payload number {i} " * 5 for i in range(2000)}

    def bench_add_context():
        repl = LocalREPL()
        try:
            repl.add_context(big_str)
            repl.add_context(big_dict)
        finally:
            repl.cleanup()

    # 3. LocalREPL code execution loop (100 steps)
    repl_exec = LocalREPL(context_payload="hello world " * 1000)

    def bench_repl_exec():
        for i in range(100):
            repl_exec.execute_code(f"acc_{i % 10} = {i} * 2\nprint(acc_{i % 10})")

    # 4. Socket IPC round-trip (2MB payload)
    big_payload = {"prompt": "X" * 2_000_000, "depth": 1}

    def bench_socket_ipc():
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        received = {}

        def server_fn():
            conn, _ = srv.accept()
            with conn:
                received["data"] = socket_recv(conn)
                socket_send(conn, {"ok": True})

        t = threading.Thread(target=server_fn, daemon=True)
        t.start()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as cli:
            cli.connect(("127.0.0.1", port))
            socket_send(cli, big_payload)
            _ = socket_recv(cli)
        t.join()
        srv.close()

    # 5. RLMLogger trajectory JSONL logging (200 iterations)
    log_iter = RLMIteration(
        prompt=[{"role": "user", "content": "q" * 500}],
        response="r" * 1000,
        code_blocks=[
            CodeBlock(
                code="x = 1",
                result=REPLResult(stdout="1\n", stderr="", locals={"x": 1}, execution_time=0.001),
            )
        ],
        iteration_time=0.05,
    )

    def bench_logger():
        with tempfile.TemporaryDirectory() as d:
            logger = RLMLogger(log_dir=d)
            for _ in range(200):
                logger.log(log_iter)

    # 6. LMHandler start/stop lifecycle (5 cycles)
    lm = _NoOpLM()

    def bench_lm_handler_lifecycle():
        for _ in range(5):
            h = LMHandler(lm)
            h.start()
            h.stop()

    print("=== RLM Hot Path Benchmarks ===")
    bench("1. parser_x200", bench_parser, runs=9, warmup=2)
    bench("2. repl_add_context_500KB+2Kdict", bench_add_context, runs=9, warmup=2)
    bench("3. repl_execute_code_x100", bench_repl_exec, runs=9, warmup=2)
    bench("4. socket_ipc_2MB", bench_socket_ipc, runs=9, warmup=2)
    bench("5. rlm_logger_x200", bench_logger, runs=9, warmup=2)
    bench("6. lm_handler_start_stop_x5", bench_lm_handler_lifecycle, runs=5, warmup=1)
    repl_exec.cleanup()


if __name__ == "__main__":
    main()
