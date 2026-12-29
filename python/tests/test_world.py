# SPDX-License-Identifier: MIT OR Apache-2.0
"""Integration tests for the Python `World`, `WorldSnapshot`, and `WorldSubSnapshot` bindings."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from gndli import (  # noqa: E402
    GndliError,
    GndliStatus,
    World,
    WorldSnapshot,
    WorldSubSnapshot,
)


def _sleigh_dir() -> Path | str:
    """External SLEIGH dir from the environment, else `""` (built-in Tier-1 bundle).

    Every ISA these tests use (x86-64, AArch64, ARM, and the bundled boards) is Tier-1, so they
    run without any external Ghidra specs; only non-Tier-1 ISAs would need to skip.
    """
    for key in ("GONDELI_SLEIGH_DIR", "GONDELI_GHIDRA_SLA_DIR"):
        raw = os.environ.get(key)
        if raw and Path(raw).is_dir():
            return Path(raw)
    return ""


class TestWorldBindings(unittest.TestCase):
    def test_empty_world_lifecycle_and_snapshot_bytes(self) -> None:
        with World(quantum_ps=1000) as world:
            status = world.status()
            self.assertEqual(status["machines"], [])
            world.stop()
            self.assertTrue(world.is_stopped())
            step_rep = world.step_world(1)
            self.assertIn("state_digest", step_rep)
            self.assertTrue(world.is_stopped())
            world.start()
            self.assertFalse(world.is_stopped())
            run_rep = world.run_quanta(2)
            self.assertIn("exit", run_rep)

            with world.snapshot() as snap:
                blob = snap.to_bytes()
                self.assertGreater(len(blob), 0)
                with WorldSnapshot.from_bytes(blob) as loaded, World(quantum_ps=1000) as other:
                    other.restore(loaded)
                # Tampered snapshot fails cleanly.
                tampered = bytearray(blob)
                tampered[0] ^= 0xFF
                with self.assertRaises(GndliError):
                    WorldSnapshot.from_bytes(bytes(tampered))

            world.reset()
            # Idempotent close inside context manager.
            world.close()
            world.close()
            with self.assertRaises(ValueError):
                world.status()

    def test_from_spec_json_and_toml_boardless(self) -> None:
        with World.from_spec({"quantum_ps": 2000, "stopped": True}) as wj:
            self.assertTrue(wj.is_stopped())
        with World.from_spec("quantum_ps = 3000\nstopped = false\n") as wt:
            self.assertFalse(wt.is_stopped())
        with World.from_spec({"machines": [{"name": "m0", "board": "aarch64_virt"}]}) as wb:
            self.assertEqual(len(wb.status()["machines"]), 1)
        with self.assertRaises(GndliError):
            World.from_spec(
                {
                    "machines": [
                        {
                            "name": "m0",
                            "chips": [
                                {
                                    "id": 0,
                                    "name": "c0",
                                    "isa": "Toy:LE:32:default",
                                    "clock_hz": 1000,
                                }
                            ],
                        }
                    ]
                }
            )

    def test_sub_snapshots_and_cross_world_rejection(self) -> None:
        sd = _sleigh_dir()
        spec = {
            "quantum_ps": 1000,
            "machines": [
                {
                    "name": "m0",
                    "board": "aarch64_virt",
                    "clusters": [
                        {"name": "c0", "kind": "homogeneous_smp", "chips": [0]},
                    ],
                }
            ],
        }
        with tempfile.TemporaryDirectory(prefix="gndli-py-world-") as cd:
            with (
                World.from_spec(spec, sleigh_dir=sd, cache_dir=cd) as w1,
                World.from_spec(spec, sleigh_dir=sd, cache_dir=cd) as w2,
            ):
                w1.pause_machine("m0")
                w1.resume_machine("m0")
                w1.pause_cluster("m0", "c0")
                w1.resume_cluster("m0", "c0")
                w1.pause_chip("m0", 0)
                w1.resume_chip("m0", 0)

                with (
                    w1.snapshot_machine("m0") as ms,
                    w1.snapshot_cluster("m0", "c0") as cls,
                    w1.snapshot_chip("m0", 0) as cs,
                ):
                    self.assertIsInstance(ms, WorldSubSnapshot)
                    self.assertEqual(ms.kind, "machine")
                    self.assertEqual(cls.kind, "cluster")
                    self.assertEqual(cs.kind, "chip")

                    w1.step_chip("m0", 0, 1)
                    w1.step_machine("m0", 1)

                    with self.assertRaises(GndliError) as ctx_m:
                        w2.restore_machine("m0", ms)
                    self.assertEqual(ctx_m.exception.status_enum, GndliStatus.INVALID_ARG)
                    with self.assertRaises(GndliError) as ctx_cl:
                        w2.restore_cluster("m0", "c0", cls)
                    self.assertEqual(ctx_cl.exception.status_enum, GndliStatus.INVALID_ARG)
                    with self.assertRaises(GndliError) as ctx_c:
                        w2.restore_chip("m0", 0, cs)
                    self.assertEqual(ctx_c.exception.status_enum, GndliStatus.INVALID_ARG)

                    w1.restore_chip("m0", 0, cs)
                    w1.restore_cluster("m0", "c0", cls)
                    w1.restore_machine("m0", ms)

                    self.assertIsInstance(w1.serial_drain("m0", 0), bytes)


if __name__ == "__main__":
    unittest.main()
