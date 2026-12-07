"""
Logger for RLM iterations.

Writes RLMIteration data to JSON-lines files for analysis and debugging.
"""

import json
import os
import uuid
from datetime import datetime

from rlm.core.types import RLMIteration, RLMMetadata


class RLMLogger:
    """Logger that writes RLMIteration data to a JSON-lines file."""

    def __init__(self, log_dir: str, file_name: str = "rlm"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_id = str(uuid.uuid4())[:8]
        self.log_file_path = os.path.join(log_dir, f"{file_name}_{timestamp}_{run_id}.jsonl")

        self._iteration_count = 0
        self._metadata_logged = False
        self._file = None

    def _write_entry(self, entry: dict) -> None:
        if self._file is None or self._file.closed:
            self._file = open(self.log_file_path, "a", encoding="utf-8")
        self._file.write(json.dumps(entry) + "\n")
        self._file.flush()

    def log_metadata(self, metadata: RLMMetadata):
        """Log RLM metadata as the first entry in the file."""
        if self._metadata_logged:
            return

        self._write_entry(
            {
                "type": "metadata",
                "timestamp": datetime.now().isoformat(),
                **metadata.to_dict(),
            }
        )
        self._metadata_logged = True

    def log(self, iteration: RLMIteration):
        """Log an RLMIteration to the file."""
        self._iteration_count += 1

        self._write_entry(
            {
                "type": "iteration",
                "iteration": self._iteration_count,
                "timestamp": datetime.now().isoformat(),
                **iteration.to_dict(),
            }
        )

    def close(self) -> None:
        if self._file is not None and not self._file.closed:
            self._file.close()
            self._file = None

    def __del__(self) -> None:
        self.close()

    @property
    def iteration_count(self) -> int:
        return self._iteration_count
