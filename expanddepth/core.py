"""Expander vs ring masks: dependency depth, exact-mean aggregation, error floors.

Own formalisation inspired by arXiv:2612.41170 (abstract only). A mask is a
fixed set of predecessor positions per neuron, repeated every layer; weights
may change per layer. Inputs x_j in [0,1] sit at positions 0..n-1 at layer 0.
A readout position after L layers can only depend on inputs within graph
distance L (dependency BFS). All exact quantities use Fraction.
"""
from collections import deque
from fractions import Fraction
import itertools
import math
import random


# ---------------------------------------------------------------- masks
def ring_preds(n):
    """3 connections per neuron: self and both neighbours."""
    return [tuple(sorted({(i - 1) % n, i, (i + 1) % n})) for i in range(n)]


def ring4_preds(n):
    """Degree-matched control: self, +-1, +-2 (5 slots, still local)."""
    return [tuple(sorted({(i + d) % n for d in (-2, -1, 0, 1, 2)})) for i in range(n)]


def expander3_preds(n):
    """3-regular circulant C_n(1, n/2): neighbours +-1 and antipode, no self."""
    assert n % 2 == 0 and n >= 6
    return [tuple(sorted({(i - 1) % n, (i + 1) % n, (i + n // 2) % n}))
            for i in range(n)]


def expander_self_preds(n):
    """Expander plus self-loop (4 slots): supports exact aggregation below."""
    assert n % 2 == 0 and n >= 6
    return [tuple(sorted({(i - 1) % n, (i + 1) % n, i, (i + n // 2) % n}))
            for i in range(n)]


def hypercube_preds(d):
    n = 1 << d
    return [tuple(sorted({i} | {i ^ (1 << k) for k in range(d)}))
            for i in range(n)]


def random_regular_preds(n, deg, seed):
    """Seeded random deg-regular graph (configuration model, reject loops/multi)."""
    rng = random.Random(seed)
    while True:
        stubs = [i for i in range(n) for _ in range(deg)]
        rng.shuffle(stubs)
        adj = [set() for _ in range(n)]
        ok = True
        for a, b in zip(stubs[::2], stubs[1::2]):
            if a == b or b in adj[a]:
                ok = False
                break
            adj[a].add(b)
            adj[b].add(a)
        if ok:
            return [tuple(sorted(s)) for s in adj]


# ---------------------------------------------------------------- BFS
def distances_from(preds, root):
    """Distance from root to every position following predecessor links.

    dist[j] = layers until readout at root can depend on input j.
    """
    dist = {root: 0}
    dq = deque([root])
    while dq:
        u = dq.popleft()
        for v in preds[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                dq.append(v)
    return dist


def eccentricity(preds, root):
    d = distances_from(preds, root)
    return max(d.values()) if len(d) == len(preds) else None


def diameter(preds):
    return max(eccentricity(preds, r) for r in range(len(preds)))


def seen_count(preds, root, layers):
    d = distances_from(preds, root)
    return sum(1 for v in d.values() if v <= layers)


def min_error_floor(n, seen):
    """Uniform-error floor for the mean when only `seen` inputs are visible.

    Unseen inputs can swing the mean by (n-seen)/n while the network output
    is unchanged, so some input forces error >= (n-seen)/(2n). Exact.
    """
    return Fraction(n - seen, 2 * n)


def depth_for_error(preds, root, eps):
    """Smallest L whose error floor is <= eps (necessary depth)."""
    n = len(preds)
    d = distances_from(preds, root)
    for layers in range(0, max(d.values()) + 1):
        seen = sum(1 for v in d.values() if v <= layers)
        if min_error_floor(n, seen) <= eps:
            return layers
    return max(d.values())


# ------------------------------------------------- exact mean aggregation
def aggregation_schedule(preds, root):
    """BFS tree toward root; returns (parent, depth_layers).

    Requires self-loop at root for accumulation. Token rule per layer:
    non-root i outputs sum of its children's previous values (its own token
    has moved to its parent); root outputs its previous value plus its
    children's. Every input token climbs one tree edge per layer and merges,
    so after eccentricity layers root holds the exact total. Weights are
    0/1, biases 0, inputs >= 0, hence ReLU is the identity on every value.
    """
    assert root in preds[root], "root needs a self-loop to accumulate"
    parent = {root: None}
    order = [root]
    dq = deque([root])
    while dq:
        u = dq.popleft()
        for v in preds[u]:
            if v not in parent:
                parent[v] = u
                order.append(v)
                dq.append(v)
    assert len(parent) == len(preds), "mask not connected"
    children = {i: [] for i in range(len(preds))}
    for node, par in parent.items():
        if par is not None:
            children[par].append(node)
    depth = max(distances_from(preds, root).values())
    return parent, children, depth


def run_aggregation(preds, root, xs):
    """Simulate the token rule with exact Fractions; return root value."""
    _, children, depth = aggregation_schedule(preds, root)
    vals = [Fraction(x) for x in xs]
    for _ in range(depth):
        new = [Fraction(0)] * len(preds)
        for i in range(len(preds)):
            s = sum((vals[c] for c in children[i]), Fraction(0))
            if i == root:
                s += vals[root]
            new[i] = s
        vals = new
    return vals[root]


def exact_mean(preds, root, xs):
    return run_aggregation(preds, root, xs) / len(xs)


def grid_check(preds, root, values=(0, Fraction(1, 2), 1)):
    """Exhaustive exact-mean check on a value grid; returns (checked, bad)."""
    n = len(preds)
    checked = bad = 0
    for xs in itertools.product(values, repeat=n):
        checked += 1
        if exact_mean(preds, root, xs) != sum(xs, Fraction(0)) / n:
            bad += 1
    return checked, bad


def signed_failure_demo():
    """Single-channel ReLU aggregation fails on signed inputs; two channels fix it."""
    preds = expander_self_preds(8)
    xs = [Fraction(-1)] + [Fraction(0)] * 7
    # naive: ReLU applied to the (signed) token sums each layer
    _, children, depth = aggregation_schedule(preds, 0)
    vals = list(xs)
    for _ in range(depth):
        new = []
        for i in range(8):
            s = sum((vals[c] for c in children[i]), Fraction(0))
            if i == 0:
                s += vals[0]
            new.append(max(Fraction(0), s))
        vals = new
    naive = vals[0] / 8
    pos = exact_mean(preds, 0, [max(Fraction(0), x) for x in xs])
    neg = exact_mean(preds, 0, [max(Fraction(0), -x) for x in xs])
    return naive, pos - neg, sum(xs) / 8


# ------------------------------------------------------------- expansion
def vertex_expansion(preds):
    """Exact min |N(S)\\S|/|S| over 1<=|S|<=n/2 (census, small n)."""
    n = len(preds)
    best = None
    arg = None
    for size in range(1, n // 2 + 1):
        for S in itertools.combinations(range(n), size):
            sset = set(S)
            boundary = set()
            for u in S:
                boundary.update(preds[u])
            ratio = Fraction(len(boundary - sset), size)
            if best is None or ratio < best:
                best, arg = ratio, S
    return best, arg


def spectral_gap(preds, iters=2000):
    """Second-largest |eigenvalue|/degree of adjacency via power iteration
    on the deflated operator (float, for reporting only)."""
    n = len(preds)
    deg = len(preds[0])
    rng = random.Random(12345)
    v = [rng.uniform(-1, 1) for _ in range(n)]
    for _ in range(iters):
        # apply the operator twice: near-bipartite masks have eigenvalues
        # near -degree too, and plain power iteration oscillates between
        # the + and - modes instead of converging.
        for _ in range(2):
            mean = sum(v) / n
            v = [x - mean for x in v]
            v = [sum(v[j] for j in preds[i]) / deg for i in range(n)]
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        v = [x / norm for x in v]
    mean = sum(v) / n
    v = [x - mean for x in v]
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    v = [x / norm for x in v]
    w = [sum(v[j] for j in preds[i]) / deg for i in range(n)]
    return math.sqrt(sum(x * x for x in w))


# ------------------------------------------- matching / universality census
def matching_condition(preds, matching, assigned_inputs, readout):
    """Abstract's condition, formalised: some position with no assigned input
    can gather all inputs (every input position reaches it) and reach the
    readout position. `matching` is a permutation (successor per neuron);
    reachability uses predecessor links of the mask."""
    n = len(preds)
    assert sorted(matching) == list(range(n))
    # forward reachability: u -> v if u in preds[v]
    succ = [[] for _ in range(n)]
    for v in range(n):
        for u in preds[v]:
            succ[u].append(v)

    def reaches(src, dst):
        seen, dq = {src}, deque([src])
        while dq:
            u = dq.popleft()
            if u == dst:
                return True
            for w in succ[u]:
                if w not in seen:
                    seen.add(w)
                    dq.append(w)
        return False

    free = [i for i in range(n) if i not in assigned_inputs]
    return any(all(reaches(j, f) for j in assigned_inputs)
               and reaches(f, readout) for f in free)


def parameter_count(n, degree, layers):
    """Weights touched: width n x degree slots x layers (+ readout)."""
    return n * degree * layers


def with_self(preds):
    """Add a self-loop slot to every neuron (for root accumulation)."""
    return [tuple(sorted(set(p) | {i})) for i, p in enumerate(preds)]


def two_rings_preds(n):
    """Disconnected control: two separate rings, no path between halves."""
    h = n // 2
    out = []
    for i in range(n):
        base = 0 if i < h else h
        out.append(tuple(sorted({base + (i - base - 1) % h, i,
                                 base + (i - base + 1) % h})))
    return out


def circulant_spectral_ratio(n):
    """Exact |lambda_2|/3 for C_n(1, n/2): eigenvalues (2cos(2 pi k/n)+(-1)^k)/3."""
    vals = sorted((abs(2 * math.cos(2 * math.pi * k / n) + (-1) ** k) / 3
                   for k in range(1, n)), reverse=True)
    return vals[0]


def ring_spectral_ratio(n):
    """Exact |lambda_2|/3 for the ring with self-loop: (1+2cos(2 pi k/n))/3."""
    vals = sorted((abs(1 + 2 * math.cos(2 * math.pi * k / n)) / 3
                   for k in range(1, n)), reverse=True)
    return vals[0]
