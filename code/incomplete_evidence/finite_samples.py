"""Finite samples and persistent uncertainty: checks of the finite-sample risk bounds.

Theorem 21 of the paper: Section 26 ("Finite samples and persistent uncertainty").
Exact parts (fractions):
  A. (1 - 1/(2n))^n >= 1/2 for n = 1..400 (and it is increasing in n).
  B. For records with m cells and cell probabilities q_y, the expected squared Hellinger error
     of the empirical law is at most (m-1)/n: by exact multinomial enumeration,
     sum over positive cells of E(qhat_y - q_y)^2 / q_y = (m_+ - 1)/n <= (m-1)/n
     (m = 2, 3, 4; n = 1, 2, 3, 5, 8).
Floating-point parts (tolerances stated in the output):
  C. Two-point lower bound: for random pairs of laws with H^2 <= 1/n (m = 2 and 3, n <= 12),
     the two-point minimax risk max_pi sum_x min(pi P(x), (1-pi) Q(x)) |T - T'| is at least
     ((1 - sqrt(3)/2)/2) |T - T'|.
  D. Upper bound: for random convex polygons K of pairs (theta, T) with binary records
     (m = 2, q = (1-theta, theta)), d(s) on a grid of points of K and its least concave
     majorant, a supporting line A + L s at s0 = 4(m-1)/n, the interval-intersection forecast
     of the proof and its exact binomial risk at grid points of K: the intervals always meet
     and the risk never exceeds d(s0)/2 (+1e-9).

Run from the repository root:  python3 -I -B code/incomplete_evidence/finite_samples.py
"""
import bisect
import itertools
import math
import random
from fractions import Fraction as Fr

random.seed(26)
FAIL = []


def part_a():
    prev = None
    for n in range(1, 401):
        v = (1 - Fr(1, 2 * n)) ** n
        if v < Fr(1, 2):
            FAIL.append(("A", n))
        if prev is not None and v < prev:
            FAIL.append(("A monotone", n))
        prev = v
    print("A: (1-1/(2n))^n >= 1/2 and increasing for n=1..400: checked")


def multinomial_laws(n, m):
    for c in itertools.product(range(n + 1), repeat=m - 1):
        if sum(c) <= n:
            yield c + (n - sum(c),)


def part_b():
    count = 0
    for m in (2, 3, 4):
        for n in (1, 2, 3, 5, 8):
            for _ in range(5):
                w = [random.randint(0, 5) for _ in range(m)]
                if sum(w) == 0:
                    w[0] = 1
                q = [Fr(x, sum(w)) for x in w]
                tot = Fr(0)
                for c in multinomial_laws(n, m):
                    pr = Fr(math.factorial(n))
                    for ci, qi in zip(c, q):
                        pr = pr / math.factorial(ci) * qi ** ci
                    tot += pr * sum((Fr(ci, n) - qi) ** 2 / qi for ci, qi in zip(c, q) if qi > 0)
                mplus = sum(1 for x in q if x > 0)
                if tot != Fr(mplus - 1, n) or tot > Fr(m - 1, n):
                    FAIL.append(("B", m, n, q))
                count += 1
    print("B: sum_y E(qhat_y-q_y)^2/q_y = (m_+ - 1)/n <= (m-1)/n, exact, %d cases" % count)


def h2(p, q):
    return sum((math.sqrt(a) - math.sqrt(b)) ** 2 for a, b in zip(p, q))


def sample_law(n, q):
    out = {}
    m = len(q)
    for c in multinomial_laws(n, m):
        pr = math.factorial(n)
        for ci, qi in zip(c, q):
            pr = pr / math.factorial(ci) * qi ** ci
        out[c] = pr
    return out


def part_c():
    const = (1 - math.sqrt(3) / 2) / 2
    worst_ratio = 10.0
    count = 0
    for m in (2, 3):
        for n in range(1, 13):
            tries = 0
            while tries < 15:
                p = [random.random() + 0.05 for _ in range(m)]
                p = [x / sum(p) for x in p]
                d = [random.gauss(0, 1) for _ in range(m)]
                d = [x - sum(d) / m for x in d]
                # move along d until H^2 = 1/n (bisection), staying in the simplex
                lo, hi = 0.0, 1.0
                while any(pi + hi * di <= 0 for pi, di in zip(p, d)):
                    hi /= 2
                if h2(p, [pi + hi * di for pi, di in zip(p, d)]) < 1 / n:
                    t = hi
                else:
                    for _ in range(60):
                        mid = (lo + hi) / 2
                        if h2(p, [pi + mid * di for pi, di in zip(p, d)]) <= 1 / n:
                            lo = mid
                        else:
                            hi = mid
                    t = lo
                q = [pi + t * di for pi, di in zip(p, d)]
                if h2(p, q) > 1 / n + 1e-12:
                    continue
                P, Q = sample_law(n, p), sample_law(n, q)
                best = 0.0
                for k in range(201):
                    pi = k / 200
                    best = max(best, sum(min(pi * P[c], (1 - pi) * Q[c]) for c in P))
                worst_ratio = min(worst_ratio, best)
                if best < const - 1e-12:
                    FAIL.append(("C", m, n))
                tries += 1
                count += 1
    print("C: two-point minimax / |T-T'| >= %.6f; smallest observed %.6f over %d pairs" % (const, worst_ratio, count))


def polygon():
    pts = [(random.random(), random.random()) for _ in range(random.randint(3, 6))]
    # convex hull (monotone chain)
    pts = sorted(set(pts))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return hull


def slice_range(hull, th):
    """[lo,hi] of T over the polygon at theta = th, or None."""
    vals = []
    k = len(hull)
    for i in range(k):
        (x1, y1), (x2, y2) = hull[i], hull[(i + 1) % k]
        if min(x1, x2) - 1e-15 <= th <= max(x1, x2) + 1e-15:
            if abs(x2 - x1) < 1e-15:
                vals += [y1, y2]
            else:
                vals.append(y1 + (y2 - y1) * (th - x1) / (x2 - x1))
    if not vals:
        return None
    return min(vals), max(vals)


def upper_hull(points):
    """Upper concave hull of points sorted by abscissa (nondecreasing values)."""
    hull = []
    for p in points:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (y2 - y1) * (p[0] - x1) <= (p[1] - y1) * (x2 - x1):
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def hull_line(hull, s0):
    """Supporting line (slope L >= 0, intercept A) of the concave majorant at s0;
    the majorant is constant beyond the last hull point."""
    if s0 >= hull[-1][0]:
        return 0.0, hull[-1][1]
    for (x1, y1), (x2, y2) in zip(hull, hull[1:]):
        if x1 <= s0 <= x2:
            L = (y2 - y1) / (x2 - x1)
            return L, y1 - L * x1
    return 0.0, hull[0][1]


def part_d():
    G = 301
    count = 0
    worst_slack = 1.0
    for trial in range(40):
        hull = polygon()
        xs = [x for x, _ in hull]
        a, b = min(xs), max(xs)
        if b - a < 0.05:
            continue
        grid = [a + (b - a) * i / (G - 1) for i in range(G)]
        rng = [slice_range(hull, t) for t in grid]
        qs = [(1 - t, t) for t in grid]
        pairs = sorted((h2(qs[i], qs[j]), rng[i][1] - rng[j][0]) for i in range(G) for j in range(G))
        hs = [x for x, _ in pairs]
        pm = []
        cur = -1e9
        for _, v in pairs:
            cur = max(cur, v)
            pm.append(cur)

        jumps = []
        for hh, vv in zip(hs, pm):
            if not jumps or vv > jumps[-1][1] + 1e-15:
                jumps.append((hh, vv))
        hull_pts = upper_hull(jumps)
        for n in (1, 2, 4, 8, 16):
            s0 = 4.0 / n
            # least concave majorant of the grid function d (a step function):
            # upper hull of its jump points; the grid set is a subset of K and
            # every grid pair obeys |T-T'| <= dhat(H^2) <= A + L H^2.
            L, A = hull_line(hull_pts, s0)
            ds0 = A + L * s0
            if A < -1e-12 or L < -1e-12:
                FAIL.append(("D A<0 or L<0", trial, n))
            for (hh, vv) in hull_pts:
                if vv > A + L * hh + 1e-12:
                    FAIL.append(("D support", trial, n, hh))
                    break
            # forecast for each empirical law j/n
            fore = []
            for j in range(n + 1):
                qh = (1 - j / n, j / n)
                low = max(rng[i][1] - A / 2 - 2 * L * h2(qs[i], qh) for i in range(G))
                up = min(rng[i][0] + A / 2 + 2 * L * h2(qs[i], qh) for i in range(G))
                if low > up + 1e-9:
                    FAIL.append(("D intervals do not meet", trial, n, j))
                fore.append(low)
            for i in range(0, G, 10):
                th = grid[i]
                probs = [math.comb(n, j) * th ** j * (1 - th) ** (n - j) for j in range(n + 1)]
                for T in rng[i]:
                    risk = sum(pr * abs(f - T) for pr, f in zip(probs, fore))
                    worst_slack = min(worst_slack, ds0 / 2 - risk)
                    if risk > ds0 / 2 + 1e-9:
                        FAIL.append(("D risk", trial, n, th, T, risk, ds0 / 2))
                    count += 1
    print("D: interval-intersection forecast risk <= d(4/n)/2 at %d (polygon, n, point) cases; smallest slack %.3g" % (count, worst_slack))


def main():
    print("Finite samples: the two-sided risk bound")
    part_a()
    part_b()
    part_c()
    part_d()
    print("failures:", FAIL[:5])
    print("RESULT:", "PASS" if not FAIL else "FAIL")


if __name__ == "__main__":
    main()
