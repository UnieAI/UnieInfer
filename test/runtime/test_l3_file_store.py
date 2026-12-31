# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""The local directory backend of L3: what its extra config accepts, and that
its blocks outlive the process that wrote them."""

from __future__ import annotations

import signal
import subprocess
import sys
from pathlib import Path

import pytest

from tokenspeed.runtime.cache.l3.config import FileStoreSettings

REPOSITORY = Path(__file__).resolve().parents[2]


def config(**changes) -> dict:
    values = {
        "path": "/nvme/l3",
        "capacity_gb": 200,
        "min_free_gb": 0,
        "write_mbps": 500,
    }
    return {**values, **changes}


def test_ranks_use_their_own_directories():
    first, second = (
        FileStoreSettings.resolve(config(), global_rank=rank) for rank in (0, 1)
    )
    assert first.directory != second.directory
    assert (first.capacity_bytes, first.min_free_bytes) == (200 * 10**9, 0)
    assert first.write_bytes_per_second == 500 * 10**6


def test_executor_tuning_is_not_a_store_setting():
    tuned = config(**{"async": {"read_workers": 4}})
    assert FileStoreSettings.resolve(tuned, global_rank=0) == (
        FileStoreSettings.resolve(config(), global_rank=0)
    )


@pytest.mark.parametrize(
    "missing", ["path", "capacity_gb", "min_free_gb", "write_mbps"]
)
def test_every_setting_is_required(missing):
    incomplete = config()
    del incomplete[missing]
    with pytest.raises(ValueError, match="takes exactly"):
        FileStoreSettings.resolve(incomplete, global_rank=0)


@pytest.mark.parametrize(
    "changes",
    [
        {"tenant_id": "x"},
        {"path": "relative"},
        {"path": None},
        {"capacity_gb": 0},
        {"capacity_gb": 1.5},
        {"min_free_gb": -1},
        {"write_mbps": 0},
        {"write_mbps": True},
    ],
)
def test_bad_settings_are_refused(changes):
    with pytest.raises(ValueError, match="file"):
        FileStoreSettings.resolve(config(**changes), global_rank=0)


WORKER = """
import os, signal, sys
import torch
from tokenspeed_engine.scheduler import StorageKind
from test.l3_test_utils import StorageOp, run_storage, start_l3_executor
from tokenspeed.runtime.cache.l3.config import FileStoreSettings

phase, directory, deployment = sys.argv[1:]
host = torch.zeros(4 * 4096, dtype=torch.uint8)
expected = torch.arange(2 * 4096).remainder(251).to(torch.uint8)
if phase == "put":
    host[: 2 * 4096] = expected
executor = start_l3_executor(
    host,
    groups=((1, 4096, 1),),
    lcm_block_bytes=4096,
    owner_rank=0,
    tp_rank=0,
    deployment_id=deployment,
    mooncake=None,
    file=FileStoreSettings(directory, 10**9, 0, 10**9),
)
kind = StorageKind.Put if phase == "put" else StorageKind.Get
operation = StorageOp(1, kind, [(0, "aa", 0), (0, "bb", 0)], [1, 2])
_, success, retired, _ = run_storage(executor, operation)
assert retired
if phase == "put":
    assert all(success)
    os.kill(os.getpid(), signal.SIGKILL)
hit = all(success) and torch.equal(host[: 2 * 4096], expected)
print("hit" if hit else "miss" if not any(success) else "wrong", flush=True)
"""


def test_blocks_survive_a_killed_server_within_their_deployment(tmp_path):
    def run(phase: str, deployment: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-c", WORKER, phase, str(tmp_path / "l3"), deployment],
            cwd=REPOSITORY,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    put = run("put", "model-a")
    assert put.returncode == -signal.SIGKILL, put.stderr
    for deployment, outcome in (("model-a", "hit"), ("model-b", "miss")):
        got = run("get", deployment)
        assert got.returncode == 0, got.stderr
        assert got.stdout.split()[-1] == outcome
