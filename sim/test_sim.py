"""Correctness and accounting tests for the simulator (stdlib unittest)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine import (ACT_BYTES, INPUT_BYTES, STEM_W_BYTES, Simulator)
from model import TinyModel, make_inputs, choose_heads
from run_experiment import poisson_arrivals


def build_fixture(n=24, rate=0.4, seed=2026):
    model = TinyModel()
    inputs = make_inputs(n)
    head_ids = choose_heads(n)
    goldens = [model.full_forward(x, h) for x, h in zip(inputs, head_ids)]
    arrivals = poisson_arrivals(n, rate=rate, seed=seed)
    return model, inputs, head_ids, goldens, arrivals


class TestModelDeterminism(unittest.TestCase):
    def test_split_equals_full(self):
        m = TinyModel()
        x = make_inputs(3, seed=5)
        for xi in x:
            for h in (0, 1):
                self.assertEqual(m.full_forward(xi, h),
                                 m.head(m.stem(xi), h))

    def test_two_models_identical(self):
        a, b = TinyModel(), TinyModel()
        x = make_inputs(1)[0]
        self.assertEqual(a.full_forward(x, 0), b.full_forward(x, 0))


class TestPoliciesCorrect(unittest.TestCase):
    def setUp(self):
        self.model, self.inputs, self.heads, self.gold, self.arr = build_fixture()

    def _run(self, policy, **kw):
        sim = Simulator(policy, self.model, self.arr, self.heads,
                        self.inputs, self.gold,
                        ack_loss_prob=0.15,
                        degrade_start=15.0, degrade_end=30.0, **kw)
        res = sim.run()
        return res

    def test_retain_matches_golden(self):
        res = self._run("retain", force_lost_ack=7)
        self.assertEqual(res.corrupted_ids, [])
        self.assertEqual(res.leaks, 0)

    def test_offload_matches_golden(self):
        res = self._run("offload", force_lost_ack=7)
        self.assertEqual(res.corrupted_ids, [])
        self.assertEqual(res.leaks, 0)
        self.assertGreater(res.total_retx, 0)   # forced loss really fired

    def test_recompute_matches_golden(self):
        res = self._run("recompute", force_lost_ack=7)
        self.assertEqual(res.corrupted_ids, [])
        self.assertEqual(res.leaks, 0)
        # every request re-runs the stem on its head
        self.assertAlmostEqual(res.re_stem_time, len(self.arr) * 1.0)

    def test_overwrite_negative_control_fails(self):
        res = self._run("overwrite", force_lost_ack=7)
        self.assertGreater(len(res.corrupted_ids), 0)
        self.assertGreater(res.total_overwrites, 0)


class TestMemoryRules(unittest.TestCase):
    def setUp(self):
        self.model, self.inputs, self.heads, self.gold, self.arr = build_fixture()

    def test_recompute_pays_weight_footprint(self):
        sim = Simulator("recompute", self.model, self.arr, self.heads,
                        self.inputs, self.gold, ack_loss_prob=0.0)
        res = sim.run()
        for loc in ("head0_device", "head1_device"):
            self.assertGreaterEqual(res.memories[loc].peak,
                                    STEM_W_BYTES + ACT_BYTES)

    def test_retain_never_uses_host(self):
        sim = Simulator("retain", self.model, self.arr, self.heads,
                        self.inputs, self.gold, ack_loss_prob=0.0)
        res = sim.run()
        self.assertEqual(res.memories["host_memory"].peak, 0)

    def test_offload_uses_host_and_frees_stem(self):
        sim = Simulator("offload", self.model, self.arr, self.heads,
                        self.inputs, self.gold, ack_loss_prob=0.0)
        res = sim.run()
        self.assertGreater(res.memories["host_memory"].peak, 0)
        # stem ends with zero activation bytes resident (ACKs all delivered)
        self.assertEqual(res.memories["stem_device"].current,
                         res.memories["stem_device"].static_bytes)

    def test_inflight_copy_not_overwritten_in_correct_policies(self):
        # With ACK losses, pinned S buffers must survive until ACK; correct
        # policies never report corruption or overwrites.
        for p in ("retain", "offload", "recompute"):
            sim = Simulator(p, self.model, self.arr, self.heads,
                            self.inputs, self.gold, ack_loss_prob=0.3,
                            force_lost_ack=3)
            res = sim.run()
            self.assertEqual(res.corrupted_ids, [], p)
            self.assertEqual(res.total_overwrites, 0, p)
            self.assertEqual(res.leaks, 0, p)


class TestBackpressure(unittest.TestCase):
    def test_degraded_window_causes_stem_wait(self):
        model, inputs, heads, gold, arr = build_fixture(n=40, rate=0.9)
        sim = Simulator("retain", model, arr, heads, inputs, gold,
                        ack_loss_prob=0.0,
                        s_cap_bytes=4 * ACT_BYTES,
                        degrade_start=10.0, degrade_end=25.0,
                        degrade_mem_fraction=0.5, verbose=True)
        res = sim.run()
        self.assertGreater(res.backpressure_events, 0)
        backpressure = [m for _, m in res.events_log if "backpressure" in m]
        self.assertTrue(backpressure)
        self.assertEqual(res.leaks, 0)

    def test_default_capacity_backpressures_under_stress(self):
        # The main stress configuration must exhibit memory backpressure,
        # otherwise the three perturbations do not actually collide.
        model, inputs, heads, gold, arr = build_fixture(n=80, rate=0.42)
        sim = Simulator("offload", model, arr, heads, inputs, gold,
                        ack_loss_prob=0.15,
                        degrade_start=40.0, degrade_end=70.0,
                        force_lost_ack=18)
        res = sim.run()
        self.assertGreater(res.backpressure_events, 0)
        self.assertEqual(res.corrupted_ids, [])
        self.assertEqual(res.leaks, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
