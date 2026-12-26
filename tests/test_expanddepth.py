import random
import unittest
from fractions import Fraction

from expanddepth.core import (
    depth_for_error, diameter, eccentricity, exact_mean, expander3_preds,
    expander_self_preds, grid_check, hypercube_preds, matching_condition,
    min_error_floor, parameter_count, random_regular_preds, ring4_preds,
    ring_preds, run_aggregation, seen_count, signed_failure_demo,
    spectral_gap, two_rings_preds, vertex_expansion, with_self,
)


class TestDependencyDepth(unittest.TestCase):
    def test_ring_eccentricity_is_half_n(self):
        for n in (8, 16, 64, 256):
            self.assertEqual(eccentricity(ring_preds(n), 0), n // 2)

    def test_antipodal_circulant_only_factor_two(self):
        # C_n(1, n/2) looks like an expander but is not: eccentricity n/4.
        for n in (16, 64, 256, 1024):
            self.assertEqual(eccentricity(expander3_preds(n), 0), n // 4)

    def test_random_3regular_log_depth(self):
        for n, bound in ((64, 10), (256, 12), (1024, 15)):
            for seed in range(5):
                ecc = eccentricity(random_regular_preds(n, 3, seed), 0)
                self.assertLessEqual(ecc, bound)
                self.assertLess(ecc, n // 8)

    def test_degree_matched_ring_still_linear(self):
        self.assertEqual(eccentricity(ring4_preds(256), 0), 64)

    def test_hypercube_depth(self):
        self.assertEqual(eccentricity(hypercube_preds(8), 0), 8)
        self.assertEqual(diameter(hypercube_preds(6)), 6)

    def test_disconnected_mask_never_sees_all(self):
        self.assertIsNone(eccentricity(two_rings_preds(16), 0))
        self.assertEqual(seen_count(two_rings_preds(16), 0, 100), 8)

    def test_seen_count_ring_interval(self):
        # radius-L interval on the ring: 2L+1 inputs
        for layers in range(0, 8):
            self.assertEqual(seen_count(ring_preds(64), 0, layers),
                             2 * layers + 1)


class TestErrorFloor(unittest.TestCase):
    def test_floor_exact_values(self):
        self.assertEqual(min_error_floor(64, 64), 0)
        self.assertEqual(min_error_floor(64, 32), Fraction(1, 4))
        self.assertEqual(min_error_floor(64, 0), Fraction(1, 2))

    def test_ring_depth_for_quarter_error(self):
        # error < 1/4 needs seeing > n/2 inputs: depth n/4 on the ring
        self.assertEqual(depth_for_error(ring_preds(256), 0, Fraction(1, 4)), 64)
        self.assertEqual(depth_for_error(ring_preds(256), 0, Fraction(1, 10)), 102)

    def test_expander_depth_for_error_is_log(self):
        preds = random_regular_preds(1024, 3, 0)
        self.assertLessEqual(depth_for_error(preds, 0, Fraction(1, 10)), 15)
        self.assertLess(depth_for_error(preds, 0, Fraction(1, 100)),
                        depth_for_error(ring_preds(1024), 0, Fraction(1, 100)) // 10)


class TestExactMean(unittest.TestCase):
    def test_grid_expander_self(self):
        checked, bad = grid_check(expander_self_preds(8), 0)
        self.assertEqual((checked, bad), (6561, 0))

    def test_grid_ring(self):
        checked, bad = grid_check(ring_preds(6), 0)
        self.assertEqual((checked, bad), (729, 0))

    def test_grid_random_regular_with_self(self):
        checked, bad = grid_check(with_self(random_regular_preds(8, 3, 1)), 0)
        self.assertEqual(bad, 0)
        self.assertEqual(checked, 6561)

    def test_exact_mean_random_fractions(self):
        rng = random.Random(7)
        for n in (16, 64):
            preds = with_self(random_regular_preds(n, 3, 3))
            xs = [Fraction(rng.randrange(0, 1000), 999) for _ in range(n)]
            self.assertEqual(exact_mean(preds, 0, xs), sum(xs) / n)

    def test_aggregation_depth_equals_eccentricity(self):
        preds = with_self(random_regular_preds(256, 3, 0))
        xs = [Fraction(1)] + [Fraction(0)] * 255
        self.assertEqual(run_aggregation(preds, 0, xs), 1)
        self.assertLessEqual(eccentricity(preds, 0), 12)

    def test_root_without_self_loop_rejected(self):
        with self.assertRaises(AssertionError):
            run_aggregation(expander3_preds(8), 0, [Fraction(1)] * 8)

    def test_signed_inputs_need_two_channels(self):
        naive, two_channel, truth = signed_failure_demo()
        self.assertEqual(truth, Fraction(-1, 8))
        self.assertEqual(naive, 0)          # ReLU clips the negative token
        self.assertEqual(two_channel, truth)


class TestExpansion(unittest.TestCase):
    def test_vertex_expansion_ring_vs_circulant(self):
        ring_best, _ = vertex_expansion(ring_preds(16))
        circ_best, _ = vertex_expansion(expander3_preds(16))
        self.assertEqual(ring_best, Fraction(1, 4))
        self.assertEqual(circ_best, Fraction(1, 2))

    def test_vertex_expansion_random_regular(self):
        best, _ = vertex_expansion(random_regular_preds(16, 3, 0))
        self.assertGreater(best, Fraction(1, 4))

    def test_spectral_ring_near_one(self):
        self.assertGreater(spectral_gap(ring_preds(256)), 0.999)
        self.assertLess(spectral_gap(random_regular_preds(256, 3, 0)), 0.95)


class TestMatchingCondition(unittest.TestCase):
    def test_connected_mask_satisfies_condition(self):
        rng = random.Random(0)
        for mk in (ring_preds, expander3_preds):
            preds = mk(12)
            for _ in range(50):
                matching = list(range(12))
                rng.shuffle(matching)
                assigned = set(rng.sample(range(12), 11))
                self.assertTrue(matching_condition(preds, matching, assigned, 0))

    def test_disconnected_mask_fails_condition(self):
        preds = two_rings_preds(16)
        self.assertFalse(matching_condition(
            preds, list(range(16)), set(range(15)), 0))

    def test_parameter_count(self):
        self.assertEqual(parameter_count(256, 3, 10), 7680)
        # ring exact mean touches ~n^2/2 weight slots, expander ~n log n
        ring_w = parameter_count(1024, 3, eccentricity(ring_preds(1024), 0))
        exp_w = parameter_count(
            1024, 4, eccentricity(with_self(random_regular_preds(1024, 3, 0)), 0))
        self.assertGreater(ring_w, 20 * exp_w)


if __name__ == "__main__":
    unittest.main()
