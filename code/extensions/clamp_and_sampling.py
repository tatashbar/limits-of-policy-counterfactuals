"""Section 14, "Local test in the original functions" and the Hoeffding count.

(a) Clamp lemma (exact rational arithmetic on a grid of [0,1]). D(s,t) is one
    of  L|s - t|,  (M - m)(s - t)_+,  omega((s - t)_+) with omega(h) = min(a h, b).
    f satisfies f(s) - f(t) <= D(s,t). Knots (t_k, v_k) with v_k near f(t_k)
    and v_j - v_k <= D(t_j, t_k) for all j, k. With
        Lo(s) = max_k [v_k - D(t_k, s)],  Up(s) = min_k [v_k + D(s, t_k)],
        g = min(Up, max(Lo, f)),
    check: Lo <= Up; g satisfies g(s) - g(t) <= D(s,t); g(t_k) = v_k;
    max |g - f| <= max_k |v_k - f(t_k)|.
(b) Hoeffding with a union bound: n = ceil(log(2K/alpha) / (2 eps^2)) gives
    2 K exp(-2 n eps^2) <= alpha, and n - 1 does not (so the count is the
    least one this union bound certifies).
"""
import math
import random
from fractions import Fraction as Fr


def part_a(rng):
    ok = True
    G = 40
    pts = [Fr(i, G) for i in range(G + 1)]
    count = 0
    for trial in range(60):
        kind = trial % 3
        if kind == 0:
            Lc = Fr(rng.randint(1, 8), 4)
            D = lambda s, t, Lc=Lc: Lc * abs(s - t)
        elif kind == 1:
            k = Fr(rng.randint(1, 8), 4)
            D = lambda s, t, k=k: k * max(Fr(0), s - t)
        else:
            a, b = Fr(rng.randint(1, 8), 4), Fr(rng.randint(1, 8), 16)
            D = lambda s, t, a=a, b=b: min(a * max(Fr(0), s - t), b)
        # random admissible f on the grid: f = clamp of random values, built greedily
        f = {}
        for s in pts:
            lo = max([f[t] - D(t, s) for t in f], default=Fr(-1))
            hi = min([f[t] + D(s, t) for t in f], default=Fr(1))
            f[s] = lo + (hi - lo) * Fr(rng.randint(0, 8), 8)
        for s in pts:
            for t in pts:
                assert f[s] - f[t] <= D(s, t)
        # nearby feasible knots
        while True:
            ks = rng.sample(pts, rng.randint(1, 5))
            vk = {t: f[t] + Fr(rng.randint(-4, 4), 400) for t in ks}
            if all(vk[s] - vk[t] <= D(s, t) for s in ks for t in ks):
                break
        Lo = {s: max(vk[t] - D(t, s) for t in ks) for s in pts}
        Up = {s: min(vk[t] + D(s, t) for t in ks) for s in pts}
        g = {s: min(Up[s], max(Lo[s], f[s])) for s in pts}
        good = all(Lo[s] <= Up[s] for s in pts)
        good &= all(g[s] - g[t] <= D(s, t) for s in pts for t in pts)
        good &= all(g[t] == vk[t] for t in ks)
        good &= max(abs(g[s] - f[s]) for s in pts) <= max(abs(vk[t] - f[t]) for t in ks)
        count += 1
        if not good:
            ok = False
            print("clamp lemma fails", trial)
    print(f"(a) {count} random functions and knot sets (three kinds of D): clamp lemma holds")
    return ok


def part_b(rng):
    ok = True
    for _ in range(2000):
        K = rng.randint(1, 500)
        alpha = rng.uniform(1e-4, 0.5)
        eps = rng.uniform(0.005, 0.5)
        n = math.ceil(math.log(2 * K / alpha) / (2 * eps ** 2))
        if not 2 * K * math.exp(-2 * n * eps ** 2) <= alpha * (1 + 1e-12):
            ok = False
        if n >= 2 and 2 * K * math.exp(-2 * (n - 1) * eps ** 2) <= alpha * (1 - 1e-12):
            ok = False
    print("(b) 2000 random (K, alpha, eps): the stated draw count is the least n with 2K exp(-2 n eps^2) <= alpha")
    return ok


def main():
    rng = random.Random(15)
    ok = part_a(rng)
    ok = part_b(rng) and ok
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    main()
