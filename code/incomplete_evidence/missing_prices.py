"""When missing prices matter: exact checks.

Section 25 ("When missing prices matter").
Part A: the reciprocal game of the two-firm example ("An exact two-firm calculation":
c_i(x) = x, L = 1, r = 1/8, omega(h) = min(3h/4, 3/16)): greatest fixed points of the width map
with no measured channel, one and both; mean widths 5/8, 65/128, 7/16 and lowest means 3/16,
63/256, 9/32 (the same with true prices, with quantities alone and with compatible noisy
prices). The three subsidy histories of the example "A change in one firm's subsidy"
(p = -1/4, -1/8, 0) have interior actions, so price = marginal cost = action and hidden
prices change nothing.
Part B: an unknown common cost slope s in [1, 2], at 41 rational slopes:
  * the greatest fixed point of u -> min(1, (1/4 + min(3u/4, 3/8))/s) equals
    u(s) = min{5/(8s), 1/(4s-3)};
  * the two economies with opposite one-sided channels and direct shifts +-1/8 have unique
    target equilibria 1/2 +- u(s)/2 (exact solution; contraction factor 3/(4s) < 1);
  * filling: scaling the direct shift by tau in [0, 1] moves the equilibrium continuously and
    monotonically from 1/2 to 1/2 + u(s)/2;
  * u is decreasing in s (the intervals are nested).
Report example: mu = 1; known zero bias gives slope 2 and width 1/5; b_max = 1/2 gives slopes
[1, 2] and width 5/8; (s, b) = (2, 0) and (1, 1/2) give the same two-point law {15/16, 17/16}.
Exact rational arithmetic throughout.

Run from the repository root:  python3 -I -B code/incomplete_evidence/missing_prices.py
"""
from fractions import Fraction as Fr

FAIL = []


def check(cond, label):
    if not cond:
        FAIL.append(label)
    return cond


def omega(h):
    return min(Fr(3, 4) * h, Fr(3, 16))


def psi(h, audited):
    return omega(h) if audited else 2 * omega(h / 2)


def gfp(T, n, iters=4000):
    """Greatest fixed point of a monotone map on [0,1]^n.  The maps here are
    piecewise linear with slope < 1 near the fixed point, so we iterate from one
    and then confirm the exact fixed point by solving the active linear piece."""
    v = [Fr(1)] * n
    for _ in range(iters):
        w = T(v)
        if w == v:
            return v
        v = [Fr(x).limit_denominator(10**12) for x in w]
    return v


def part_a():
    r = Fr(1, 8)
    res = {}
    for name, aud in (("neither", (False, False)), ("one", (True, False)), ("both", (True, True))):
        # row i receives a channel from the other firm; aud[i] says whether row i's channel is measured
        def T(v, aud=aud):
            return [min(Fr(1), 2 * r + psi(v[1], aud[0])), min(Fr(1), 2 * r + psi(v[0], aud[1]))]
        # exact solve: try the candidate pieces
        best = None
        for c0 in ("lin", "cap"):
            for c1 in ("lin", "cap"):
                # u0 = 1/4 + (3/4 u1 or cap0), u1 = 1/4 + (3/4 u0 or cap1)
                cap = [Fr(3, 16) if aud[0] else Fr(3, 8), Fr(3, 16) if aud[1] else Fr(3, 8)]
                if c0 == "cap" and c1 == "cap":
                    u = [Fr(1, 4) + cap[0], Fr(1, 4) + cap[1]]
                elif c0 == "cap":
                    u0 = Fr(1, 4) + cap[0]
                    u = [u0, Fr(1, 4) + Fr(3, 4) * u0]
                elif c1 == "cap":
                    u1 = Fr(1, 4) + cap[1]
                    u = [Fr(1, 4) + Fr(3, 4) * u1, u1]
                else:
                    u0 = (Fr(1, 4) + Fr(3, 16)) / (1 - Fr(9, 16))
                    u = [u0, u0]
                if all(0 <= x <= 1 for x in u) and T(u) == u:
                    if best is None or sum(u) > sum(best):
                        best = u
        # confirm greatest: iteration from one converges to it
        it = gfp(T, 2)
        check(max(abs(a - b) for a, b in zip(it, best)) < Fr(1, 10**9), ("gfp", name))
        res[name] = best
    widths = {k: (v[0] + v[1]) / 2 for k, v in res.items()}
    print("Part A widths (mean target):", {k: str(v) for k, v in widths.items()})
    check(widths == {"neither": Fr(5, 8), "one": Fr(65, 128), "both": Fr(7, 16)}, "widths")
    lows = {k: Fr(1, 2) - w / 2 for k, w in widths.items()}
    check(lows == {"neither": Fr(3, 16), "one": Fr(63, 256), "both": Fr(9, 32)}, "lowest means")
    # the interior subsidy histories of Section 4.1
    for p in (Fr(-1, 4), Fr(-1, 8), Fr(0)):
        x = (Fr(1, 2) + p, Fr(1, 2) + p / 2)
        check(all(0 < xi < 1 for xi in x), ("interior", p))
        # both economies: q = b + F; F21(v)=(v-1/2)/2, F12(v)=alpha*(v-1/2)_+ ; c(x)=x so q=x
        for alpha in (0, 1):
            q1 = Fr(1, 2) + p + alpha * max(Fr(0), x[1] - Fr(1, 2))
            q2 = Fr(1, 2) + (x[0] - Fr(1, 2)) / 2
            check((q1, q2) == x, ("section 3 equilibrium", p, alpha))
    print("Part A: the three subsidy histories are interior and price = action: checked")


def u_formula(s):
    return min(Fr(5) / (8 * s), Fr(1) / (4 * s - 3))


def u_exact(s):
    # fixed points of u = min(1,(1/4+min(3u/4,3/8))/s): candidates on each piece
    cands = []
    u = Fr(1, 4) / (s - Fr(3, 4))          # linear piece, valid if u <= 1/2
    if u <= Fr(1, 2):
        cands.append(min(Fr(1), u))
    u = Fr(5, 8) / s                        # capped piece, valid if u >= 1/2
    if u >= Fr(1, 2):
        cands.append(min(Fr(1), u))
    good = [c for c in cands if min(Fr(1), (Fr(1, 4) + min(Fr(3, 4) * c, Fr(3, 8))) / s) == c]
    return max(good)


def witness_equilibrium(s, tau):
    """Symmetric economy with sigma=+1: F(y)=omega((y-1/2)_+) on both links,
    target direct return s/2 + tau/8 (tau in [0,1]).  Return the unique target
    equilibrium x (both coordinates equal) by solving s a = tau/8 + omega(a)."""
    # piece 1: omega(a)=3a/4  -> a = (tau/8)/(s-3/4), valid if a <= 1/4
    a = (tau / 8) / (s - Fr(3, 4))
    if a > Fr(1, 4):
        a = (tau / 8 + Fr(3, 16)) / s
    x = Fr(1, 2) + a
    # verify the equilibrium equation exactly and contraction
    check(s * (x - Fr(1, 2)) == tau / 8 + omega(x - Fr(1, 2)), ("eq", s, tau))
    check(Fr(3, 4) / s < 1, ("contraction", s))
    return x


def part_b():
    ss = sorted({Fr(1) + Fr(k, 40) for k in range(41)} | {Fr(5, 4), Fr(9, 8), Fr(11, 8)})
    for s in ss:
        ue = u_exact(s)
        check(ue == u_formula(s), ("u(s)", s))
        # the width map of the sharp bound with m = s: greatest fixed point from one
        T = lambda v, s=s: [min(Fr(1), (Fr(1, 4) + min(Fr(3, 4) * v[0], Fr(3, 8))) / s)]
        it = gfp(T, 1)
        check(abs(it[0] - ue) < Fr(1, 10**9), ("iteration", s))
        # attainment and filling
        xs = [witness_equilibrium(s, Fr(k, 20)) for k in range(21)]
        check(xs[-1] == Fr(1, 2) + ue / 2, ("attain", s))
        check(all(a < b for a, b in zip(xs, xs[1:])), ("monotone fill", s))
    us = [u_formula(s) for s in ss]
    check(all(a > b for a, b in zip(us, us[1:])), "u decreasing")
    print("Part B: u(s) checked at", len(ss), "rational slopes in [1,2]")
    # report example
    mu = Fr(1)
    for bmax, expect in ((Fr(0), Fr(1, 5)), (Fr(1, 2), Fr(5, 8))):
        lo = max(Fr(1), 2 * (mu - bmax))
        hi = min(Fr(2), 2 * (mu + bmax))
        w = u_formula(lo)
        print("  mu=1, b_max=%s: slopes [%s,%s], width %s" % (bmax, lo, hi, w))
        check(w == expect, ("report width", bmax))
    law1 = sorted([Fr(2) / 2 + 0 + e for e in (Fr(-1, 16), Fr(1, 16))])
    law2 = sorted([Fr(1) / 2 + Fr(1, 2) + e for e in (Fr(-1, 16), Fr(1, 16))])
    check(law1 == law2 == [Fr(15, 16), Fr(17, 16)], "identical report laws")
    print("  (s,b)=(2,0) and (1,1/2): report support", [str(x) for x in law1])


def main():
    print("When missing prices matter")
    part_a()
    part_b()
    print("failures:", FAIL[:5])
    print("RESULT:", "PASS" if not FAIL else "FAIL")


if __name__ == "__main__":
    main()
