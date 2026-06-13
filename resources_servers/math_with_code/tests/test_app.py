# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from unittest.mock import MagicMock

from app import (
    _TRACEBACK_MARKER,
    PythonExecutorResourcesServer,
    PythonExecutorResourcesServerConfig,
    _SessionHandle,
    _truncate_output,
)

from nemo_gym.server_utils import ServerClient


class TestApp:
    """Tests for the Python Executor server."""

    SERVER_NAME = "math_with_code"

    def test_sanity(self) -> None:
        """Basic instantiation test - always runs."""
        config = PythonExecutorResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
        )
        PythonExecutorResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

    def test_executor_has_common_math_namespace(self) -> None:
        handle = _SessionHandle(max_execution_time=10)
        try:
            stdout, stderr, result = handle.exec(
                """
xs = [3, 1, 2]
print(sorted(xs))
print(all(x > 0 for x in xs))
print(pow(2, 10), round(1.2345, 2))
print(math.gcd(12, 18))
print(Fraction(1, 3) + Fraction(1, 6))
print(list(itertools.combinations([1, 2, 3], 2)))

y = 41
def f():
    return y + 1
print(f())

print(len(str(10**5000)))
"""
            )
        finally:
            handle.close()

        assert stderr == ""
        assert result is None
        assert "[1, 2, 3]" in stdout
        assert "True" in stdout
        assert "1024 1.23" in stdout
        assert "\n6\n" in stdout
        assert "\n1/2\n" in stdout
        assert "[(1, 2), (1, 3), (2, 3)]" in stdout
        assert "\n42\n" in stdout
        assert "\n5001\n" in stdout


class TestTruncateOutput:
    """Tests for the tool-output truncation that bounds context flooding."""

    LIMIT = 100

    def test_passthrough(self) -> None:
        # None, within-limit, and disabled (limit <= 0) are returned unchanged.
        assert _truncate_output(None, self.LIMIT) is None
        assert _truncate_output("short", self.LIMIT) == "short"
        big = "x" * 999
        assert _truncate_output(big, 0) == big

    def test_head_tail_when_no_traceback(self) -> None:
        big = "A" * 500 + "B" * 500
        out = _truncate_output(big, self.LIMIT)
        assert "truncated" in out
        assert out.startswith("A" * 60)  # head = 60% of limit
        assert out.endswith("B" * 40)  # tail = remainder
        assert len(out) <= self.LIMIT + 40  # marker overhead only

    def test_keeps_last_traceback_dropping_preamble(self) -> None:
        s = "PRINTED " * 2000 + _TRACEBACK_MARKER + "\n  File ...\nValueError: boom"
        out = _truncate_output(s, self.LIMIT)
        assert out.startswith("[... ") and "before final traceback" in out
        assert _TRACEBACK_MARKER in out
        assert out.rstrip().endswith("ValueError: boom")

    def test_keeps_only_the_last_of_multiple_tracebacks(self) -> None:
        s = f"{_TRACEBACK_MARKER}\nFIRST: nope\n" + "x" * 300 + f"\n{_TRACEBACK_MARKER}\nNameError: second"
        out = _truncate_output(s, 80)
        assert out.count(_TRACEBACK_MARKER) == 1
        assert "FIRST" not in out
        assert out.rstrip().endswith("NameError: second")

    def test_overlong_traceback_keeps_tail_with_exception_line(self) -> None:
        s = _TRACEBACK_MARKER + "\n" + "frame\n" * 500 + "KeyError: 'k'"
        out = _truncate_output(s, 50)
        assert out.startswith("[... output truncated to last 50 chars ...]")
        assert out.rstrip().endswith("KeyError: 'k'")
