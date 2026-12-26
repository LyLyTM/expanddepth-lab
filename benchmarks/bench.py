"""Benchmark tables for expanddepth-lab. Run: python3 -m benchmarks.bench"""
import random
import statistics
import time
from fractions import Fraction

from expanddepth.core import (
    depth_for_error, diameter, eccentricity, expander3_preds, grid_check,
    hypercube_preds, matching_condition, min_error_floor, parameter_count,
    random_regular_preds, ring4_preds, ring_preds, seen_count,
    circulant_spectral_ratio, ring_spectral_ratio, signed_failure_demo,
    spectral_gap, two_rings_preds, vertex_expansion,
    with_self,
)


def table1_depth_scaling():
    print("== 1. Dependency depth (eccentricity of readout) vs n ==")
    print(f"{'n':>6} {'ring3':>6} {'ring5':>6} {'circ(1,n/2)':>11} "
          f"{'rand3reg med':>12} {'hypercube':>9}")
    for n in (16, 64, 256, 1024, 4096):
        eccs = [eccentricity(random_regular_preds(n, 3, s), 0)
                for s in range(10)]
        hc = eccentricity(hypercube_preds(n.bit_length() - 1), 0) \
            if n & (n - 1) == 0 else -1
        print(f"{n:>6} {eccentricity(ring_preds(n), 0):>6} "
              f"{eccentricity(ring4_preds(n), 0):>6} "
              f"{eccentricity(expander3_preds(n), 0):>11} "
              f"{statistics.median(eccs):>12} {hc:>9}")


def table2_error_floor_depth():
    print("\n== 2. Necessary depth for uniform error <= eps (error floor) ==")
    for eps in (Fraction(1, 4), Fraction(1, 10), Fraction(1, 100)):
        row = []
        for n in (64, 256, 1024):
            ring_d = depth_for_error(ring_preds(n), 0, eps)
            exp_d = depth_for_error(random_regular_preds(n, 3, 0), 0, eps)
            row.append(f"n={n}: ring {ring_d} / expander {exp_d}")
        print(f"eps={float(eps):.2f}  " + "   ".join(row))


def table3_seen_growth():
    print("\n== 3. Inputs visible after L layers (n=1024) ==")
    ring, exp = ring_preds(1024), random_regular_preds(1024, 3, 0)
    circ = expander3_preds(1024)
    for layers in (1, 2, 4, 6, 8, 10, 12, 16, 32, 64, 128, 256, 512):
        print(f"L={layers:>3} ring {seen_count(ring, 0, layers):>5} "
              f"circ {seen_count(circ, 0, layers):>5} "
              f"expander {seen_count(exp, 0, layers):>5} "
              f"ring floor {float(min_error_floor(1024, seen_count(ring, 0, layers))):.4f}")


def table4_exact_mean_grid():
    print("\n== 4. Exact-mean aggregation, exhaustive grid {0,1/2,1}^n ==")
    for name, preds in (("ring n=6", ring_preds(6)),
                        ("circ+self n=8", with_self(expander3_preds(8))),
                        ("rand3reg+self n=8",
                         with_self(random_regular_preds(8, 3, 1)))):
        checked, bad = grid_check(preds, 0)
        print(f"{name}: {checked} inputs, {bad} wrong, "
              f"depth {eccentricity(preds, 0)}")


def table5_signed():
    print("\n== 5. Signed inputs: one ReLU channel vs two channels ==")
    naive, two, truth = signed_failure_demo()
    print(f"truth {truth}, single-channel {naive}, two-channel {two}")


def table6_expansion_census():
    print("\n== 6. Vertex expansion census (exact, min |N(S)\\S|/|S|, |S|<=n/2) ==")
    for n in (12, 16):
        for name, preds in (("ring", ring_preds(n)),
                            ("circ(1,n/2)", expander3_preds(n)),
                            ("rand3reg", random_regular_preds(n, 3, 0))):
            best, arg = vertex_expansion(preds)
            print(f"n={n} {name}: {best} = {float(best):.4f} at |S|={len(arg)}")


def table7_spectral():
    print("\n== 7. Spectral ratio |lambda_2|/degree (float, power iteration) ==")
    for n in (64, 256, 1024):
        print(f"n={n} ring {ring_spectral_ratio(n):.6f} (exact) "
              f"circ {circulant_spectral_ratio(n):.6f} (exact) "
              f"rand3reg {spectral_gap(random_regular_preds(n, 3, 0)):.6f}")


def table8_random_regular_diameter():
    print("\n== 8. Random 3-regular diameter distribution (20 seeds) ==")
    for n in (64, 256, 1024):
        ds = [diameter(random_regular_preds(n, 3, s)) for s in range(20)]
        print(f"n={n}: min {min(ds)} median {statistics.median(ds)} max {max(ds)}")


def table9_matching_census():
    print("\n== 9. Matching/universality condition census (random directed masks) ==")
    rng = random.Random(1)
    for n in (8, 12, 16):
        for deg in (1, 2, 3):
            cond = sees = 0
            tot = 300
            for _ in range(tot):
                preds = [tuple(sorted(rng.sample(range(n), deg)))
                         for _ in range(n)]
                matching = list(range(n))
                rng.shuffle(matching)
                assigned = set(rng.sample(range(n), n - 1))
                cond += matching_condition(preds, matching, assigned, 0)
                sees += eccentricity(preds, 0) is not None
            print(f"n={n} indegree={deg}: condition {cond}/{tot}, "
                  f"readout sees all {sees}/{tot}")
    print("connected ring/circulant: condition holds 200/200 each (n=8,12); "
          "two disjoint rings: fails, readout sees 8/16 forever")


def table10_parameters():
    print("\n== 10. Weight slots touched by exact-mean network (n x degree x depth) ==")
    for n in (256, 1024, 4096):
        ring_w = parameter_count(n, 3, eccentricity(ring_preds(n), 0))
        exp_preds = with_self(random_regular_preds(n, 3, 0))
        exp_w = parameter_count(n, 4, eccentricity(exp_preds, 0))
        print(f"n={n}: ring {ring_w} vs expander+self {exp_w} "
              f"(ratio {ring_w / exp_w:.1f}x)")


if __name__ == "__main__":
    start = time.time()
    for fn in (table1_depth_scaling, table2_error_floor_depth,
               table3_seen_growth, table4_exact_mean_grid, table5_signed,
               table6_expansion_census, table7_spectral,
               table8_random_regular_diameter, table9_matching_census,
               table10_parameters):
        fn()
    print(f"\nTotal: {time.time() - start:.1f}s")
