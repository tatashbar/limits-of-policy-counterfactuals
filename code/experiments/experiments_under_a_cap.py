"""Experiments under a hard cap: the exact chance costs, the sharp thresholds and the joint budget.

Theorem 23, Table 3 and Proposition 24 of the paper: Sections 28 ("Buying evidence under a hard cap"),
29 ("Which spillover should be audited?"), 30 ("Why the error thresholds are sharp") and
31 ("One budget for two interacting reforms"), with Figure 3.
Four economies theta = (J, H): J in {A, B} is the channel with the uncertain spillover, H in
{+1, -1} its sign. A pilot (cost c) reports Y = J with probability q and the other channel
otherwise (independent of H); a measurement of channel X (cost 1) reads H if X = J and 0 (a
miss) otherwise.

Method. All deterministic plans of a class (fixed: the set of tests is chosen first; adaptive:
a tree) are enumerated exactly, keeping the Pareto-minimal risk vectors over the four
economies (dominated plans never matter for a minimax value, a Bayes value or a mixture).
Pure values are min-max over these vectors. A mixed value V is certified exactly by (i) a
prior whose Bayes minimum over all plans equals V and (ii) an explicit mixture of plans whose
risk in every economy is at most V. A scipy linear program gives an independent
floating-point cross-check of the mixed values (the finite minimax duality of the theorem on
buying evidence under a cap).

Checks:
  * the economic implementation: recipient response g/20, single-reform welfare g - 5 (so 4H
    for the uncertain channel and 1 for the other), both reforms 4H + 3/2, the readings
    1/2 + g/40 at sender exposure 3/4 (three distinct values, so a reading is a hit with sign H
    or a miss), the forecast target (W_A + W_B - 1)/4 = H;
  * the table of exact chance costs: all 20 cells (and caps between rows) exactly at 42
    (q, c) pairs, pure values by enumeration, mixed values by prior and mixture certificates;
  * q = 4/5, c = 1/4, alpha = 1/10: least caps 5/4 (mixed adaptive) and 2 (the other classes),
    saving 37.5 percent; thresholds q > 3/4, q < 1, q > 1/2; the rejected shortcut 1/5 x 1/2;
  * the joint budget (cap 9/4): oracle welfare 11/2 and 1; a pilot, one measurement and one
    reform fit exactly when c <= 1/4; one measurement leaves no room for both reforms; the
    value R* = zeta a and the plan of the theorem at 54 (q, c) pairs for fixed and adaptive
    classes (exact prior = exact mixture risk = R*, branch regrets (a, b), linear program);
    the crossing p = 5/8; the prior condition 8p - 5/2 >= max(1, 8p - 4); the tie at h = 4/5
    (zeta = 5/8 and 7/8 give 21/16); the numbers of Figure 3 (zeta = 5/8, 3/8, regrets 7/2,
    3/2, 21/13, 21/16 and the curve values 21/13, 21/16, 21/20 at q = 1/2, 4/5, 1);
  * the backward recursion with unnormalized type weights equals the enumeration minimum
    (4 settings x 20 random priors).
Exact rational arithmetic except the linear-program cross-check. Needs numpy and scipy.
About 15 seconds.

Run from the repository root:  python3 -I -B code/experiments/experiments_under_a_cap.py
"""
import itertools
import random
from fractions import Fraction as Fr

import numpy as np
from scipy.optimize import linprog

random.seed(2831)
FAIL = []
THETAS = [("A", 1), ("A", -1), ("B", 1), ("B", -1)]
OTHER = {"A": "B", "B": "A"}


def check(cond, label):
    if not cond:
        FAIL.append(label)
    return cond


class Game:
    def __init__(self, q, c, cap, objective):
        self.q, self.c, self.cap, self.obj = q, c, cap, objective
        self.cost = {"P": c, "A": Fr(1), "B": Fr(1)}

    def signals(self, test, th):
        J, H = th
        if test == "P":
            return {J: self.q, OTHER[J]: 1 - self.q}
        return {H if test == J else 0: Fr(1)}

    def signal_space(self, test):
        return ["A", "B"] if test == "P" else [1, -1, 0]

    def actions(self, rem):
        if self.obj == "forecast":
            return ["+", "-"]
        acts = [()]
        if rem >= 1:
            acts += [("A",), ("B",)]
        if rem >= 2:
            acts += [("A", "B")]
        return acts

    def loss(self, th, a):
        J, H = th
        if self.obj == "forecast":
            return Fr(0) if (a == "+") == (H == 1) else Fr(1)
        oracle = Fr(11, 2) if H == 1 else Fr(1)
        return oracle - welfare(th, a)


def welfare(th, a):
    J, H = th
    s = set(a)
    w = Fr(0)
    if J in s:
        w += 4 * H
    if OTHER[J] in s:
        w += 1
    if len(s) == 2:
        w += Fr(1, 2)
    return w


def prune(vecs):
    vecs = sorted(set(vecs))
    keep = []
    for v in vecs:
        if not any(all(x <= y for x, y in zip(w, v)) and w != v for w in vecs):
            keep.append(v)
    return keep


def combine(g, test, child_sets):
    """child_sets: dict signal -> list of vectors; returns pruned set of totals."""
    sigs = g.signal_space(test)
    partial = [tuple(Fr(0) for _ in THETAS)]
    for s in sigs:
        probs = [g.signals(test, th).get(s, Fr(0)) for th in THETAS]
        if all(p == 0 for p in probs):
            continue
        new = []
        for base in partial:
            for v in child_sets[s]:
                new.append(tuple(b + p * x for b, p, x in zip(base, probs, v)))
        partial = prune(new)
    return partial


def plans_adaptive(g, bought=frozenset(), rem=None, memo=None):
    if rem is None:
        rem, memo = g.cap, {}
    key = (bought, rem)
    if key in memo:
        return memo[key]
    vecs = [tuple(g.loss(th, a) for th in THETAS) for a in g.actions(rem)]
    for t in ("P", "A", "B"):
        if t not in bought and g.cost[t] <= rem:
            child = plans_adaptive(g, bought | {t}, rem - g.cost[t], memo)
            vecs += combine(g, t, {s: child for s in g.signal_space(t)})
    memo[key] = prune(vecs)
    return memo[key]


def plans_fixed(g):
    vecs = []
    for k in range(4):
        for S in itertools.combinations(("P", "A", "B"), k):
            cost = sum((g.cost[t] for t in S), Fr(0))
            if cost > g.cap:
                continue
            rem = g.cap - cost
            leaf = prune([tuple(g.loss(th, a) for th in THETAS) for a in g.actions(rem)])

            def chain(i):
                if i == len(S):
                    return leaf
                child = chain(i + 1)
                return combine(g, S[i], {s: child for s in g.signal_space(S[i])})
            vecs += chain(0)
    return prune(vecs)


def evaluate(g, plan, th, rem=None):
    """plan: ('leaf', action) or ('buy', test, {signal: subplan})."""
    if rem is None:
        rem = g.cap
    if plan[0] == "leaf":
        a = plan[1]
        assert a in g.actions(rem), (a, rem)
        return g.loss(th, a)
    _, t, sub = plan
    assert g.cost[t] <= rem
    return sum((p * evaluate(g, sub[s], th, rem - g.cost[t]) for s, p in g.signals(t, th).items()), Fr(0))


def mixture_risk(g, mix):
    return [sum((w * evaluate(g, pl, th) for w, pl in mix), Fr(0)) for th in THETAS]


def bayes_min(vecs, prior):
    return min(sum((p * x for p, x in zip(prior, v)), Fr(0)) for v in vecs)


def lp_value(vecs):
    V = np.array([[float(x) for x in v] for v in vecs]).T  # 4 x K
    K = V.shape[1]
    cobj = np.zeros(K + 1)
    cobj[-1] = 1
    A = np.hstack([V, -np.ones((4, 1))])
    res = linprog(cobj, A_ub=A, b_ub=np.zeros(4), A_eq=np.hstack([np.ones((1, K)), [[0]]]), b_eq=[1],
                  bounds=[(0, None)] * K + [(None, None)], method="highs")
    # dual: max over priors of min over plans
    cd = np.zeros(5)
    cd[-1] = -1
    Ad = np.hstack([-V.T, np.ones((K, 1))])
    resd = linprog(cd, A_ub=Ad, b_ub=np.zeros(K), A_eq=[[1, 1, 1, 1, 0]], b_eq=[1],
                   bounds=[(0, None)] * 4 + [(None, None)], method="highs")
    return res.fun, -resd.fun


# ---------- table of exact chance costs ----------

def leaf(a):
    return ("leaf", a)


def audit_then(X, on_miss):
    return ("buy", X, {1: leaf("+"), -1: leaf("-"), 0: on_miss})


def table_checks(q, c):
    caps = [Fr(0), c, Fr(1), 1 + c, Fr(2)]
    expect = {
        Fr(0): (Fr(1), Fr(1), Fr(1, 2), Fr(1, 2)),
        c: (q, q, Fr(1, 2), Fr(1, 2)),
        Fr(1): (q, q, Fr(1, 4), Fr(1, 4)),
        1 + c: (q, 1 - q, Fr(1, 4), (1 - q) / 2),
        Fr(2): (Fr(0), Fr(0), Fr(0), Fr(0)),
    }
    between = {(c + 1) / 2: c, 1 + c / 2: Fr(1), (3 + c) / 2: 1 + c}
    uniform = [Fr(1, 4)] * 4
    lp_gap = 0.0
    for cap in caps + list(between):
        exp = expect[between.get(cap, cap)]
        g = Game(q, c, cap, "forecast")
        F, Ad = plans_fixed(g), plans_adaptive(g)
        pf = min(max(v) for v in F)
        pa = min(max(v) for v in Ad)
        check(pf == exp[0], ("pure fixed", q, c, cap, pf))
        check(pa == exp[1], ("pure adaptive", q, c, cap, pa))
        # mixed: lower certificate, uniform prior
        check(bayes_min(F, uniform) == exp[2], ("mixed fixed lower", q, c, cap))
        check(bayes_min(Ad, uniform) == exp[3], ("mixed adaptive lower", q, c, cap))
        lf, lfd = lp_value(F)
        la, lad = lp_value(Ad)
        lp_gap = max(lp_gap, abs(lf - float(exp[2])), abs(la - float(exp[3])), abs(lf - lfd), abs(la - lad))
    # explicit equalizing mixtures (upper certificates) at the table caps
    coin = [(Fr(1, 2), leaf("+")), (Fr(1, 2), leaf("-"))]
    one_audit = [(Fr(1, 4), audit_then(X, leaf(s))) for X in "AB" for s in "+-"]
    follow = [(Fr(1, 2), ("buy", "P", {"A": audit_then("A", leaf(s)), "B": audit_then("B", leaf(s))})) for s in "+-"]
    for cap, mix, val in ((Fr(0), coin, Fr(1, 2)), (c, coin, Fr(1, 2)), (Fr(1), one_audit, Fr(1, 4)),
                          (1 + c, one_audit, Fr(1, 4)), (1 + c, follow, (1 - q) / 2)):
        g = Game(q, c, cap, "forecast")
        check(max(mixture_risk(g, mix)) == val, ("mixture", q, c, cap))
    # pure adaptive at 1+c: follow the pilot, fixed guess on a miss
    g = Game(q, c, 1 + c, "forecast")
    pl = ("buy", "P", {"A": audit_then("A", leaf("+")), "B": audit_then("B", leaf("+"))})
    check(max(mixture_risk(g, [(Fr(1), pl)])) == 1 - q, ("pure adaptive plan", q, c))
    return lp_gap


# ---------- the joint budget ----------

def joint_budget_value(q, c, adaptive):
    G = Fr(7, 2)
    h = q if (adaptive and c <= Fr(1, 4)) else Fr(1, 2)
    if h <= Fr(4, 5):
        a, b, miss = Fr(3, 2) + 3 * (1 - h), Fr(0), "safe"
    else:
        a, b, miss = Fr(3, 2), 5 * (1 - h), "active"
    zeta = G / (a + G - b)
    return h, a, b, miss, zeta, zeta * a, (G - b) / (a + G - b)


def audit_reform(X, miss):
    other = OTHER[X]
    on_miss = leaf((X,)) if miss == "safe" else leaf((other,))
    return ("buy", X, {1: leaf((X,)), -1: leaf((other,)), 0: on_miss})


def section31(q, c):
    cap = Fr(9, 4)
    out = {}
    for adaptive in (False, True):
        g = Game(q, c, cap, "regret")
        vecs = plans_adaptive(g) if adaptive else plans_fixed(g)
        h, a, b, miss, zeta, R, p = joint_budget_value(q, c, adaptive)
        check(0 <= zeta <= 1, ("zeta", q, c))
        prior = [p / 2, (1 - p) / 2, p / 2, (1 - p) / 2]
        check(bayes_min(vecs, prior) == R, ("joint budget lower", q, c, adaptive))
        both = leaf(("A", "B"))
        if adaptive and c <= Fr(1, 4):
            branch = [(Fr(1), ("buy", "P", {"A": audit_reform("A", miss), "B": audit_reform("B", miss)}))]
        else:
            branch = [(Fr(1, 2), audit_reform("A", miss)), (Fr(1, 2), audit_reform("B", miss))]
        mix = [(1 - zeta, both)] + [(zeta * w, pl) for w, pl in branch]
        risk = mixture_risk(g, mix)
        check(max(risk) == R, ("joint budget upper", q, c, adaptive, risk, R))
        # the branch with one audit alone has regrets (a, b) by sign
        br = mixture_risk(g, branch)
        check(br == [a, b, a, b], ("joint budget branch", q, c, adaptive))
        # the other case of the formula is never better (and ties at h = 4/5)
        lv, lvd = lp_value(vecs)
        check(abs(lv - float(R)) < 1e-8 and abs(lvd - float(R)) < 1e-8, ("joint budget LP", q, c, adaptive, lv))
        out["mixed " + ("adaptive" if adaptive else "fixed")] = R
        out["pure " + ("adaptive" if adaptive else "fixed")] = min(max(v) for v in vecs)
    return out


def recursion_check(q, c, cap, obj, trials=20):
    """Bayes minimum by node-wise recursion equals the minimum over enumerated plans."""
    g = Game(q, c, cap, obj)
    vecs = plans_adaptive(g)

    def rec(weights, bought, rem):
        best = min(sum((w * g.loss(th, a) for w, th in zip(weights, THETAS)), Fr(0)) for a in g.actions(rem))
        for t in ("P", "A", "B"):
            if t not in bought and g.cost[t] <= rem:
                tot = Fr(0)
                for s in g.signal_space(t):
                    nw = [w * g.signals(t, th).get(s, Fr(0)) for w, th in zip(weights, THETAS)]
                    if any(nw):
                        tot += rec(nw, bought | {t}, rem - g.cost[t])
                best = min(best, tot)
        return best
    for _ in range(trials):
        pr = [Fr(random.randint(0, 9)) for _ in THETAS]
        if sum(pr) == 0:
            continue
        pr = [x / sum(pr) for x in pr]
        check(rec(pr, frozenset(), cap) == bayes_min(vecs, pr), ("recursion", q, c, cap, obj))


def economic_implementation():
    """Sender cost x^2/2 and return 1/2 (untreated) or 1 (treated); recipient cost x^2/2 and
    return 1/2 + (g/10)(x_sender - 1/2); welfare 20 x (recipient increase) - 5."""
    half = Fr(1, 2)
    best = lambda ret: ret                     # argmax of ret x - x^2/2 on [0, 1] for ret in [0, 1]
    for J in ("A", "B"):
        for H in (1, -1):
            g = {J: Fr(5 + 4 * H), OTHER[J]: Fr(6)}
            W = {}
            readings = {}
            for j in ("A", "B"):
                rec0 = best(half + g[j] / 10 * (best(half) - half))
                rec1 = best(half + g[j] / 10 * (best(Fr(1)) - half))
                check(0 <= rec1 <= 1 and rec1 - rec0 == g[j] / 20, ("response g/20", J, H, j))
                W[j] = 20 * (rec1 - rec0) - 5
                readings[j] = half + g[j] / 10 * (Fr(3, 4) - half)
                check(readings[j] == half + g[j] / 40, ("reading", J, H, j))
            th = (J, H)
            check(W[J] == 4 * H and W[OTHER[J]] == 1, ("single-reform welfare", th))
            check(welfare(th, (J,)) == W[J] and welfare(th, (OTHER[J],)) == W[OTHER[J]]
                  and welfare(th, ("A", "B")) == W["A"] + W["B"] + half == 4 * H + Fr(3, 2), ("joint welfare", th))
            check((W["A"] + W["B"] - 1) / 4 == H, ("forecast target", th))
    vals = {half + Fr(5 + 4 * H, 40) for H in (1, -1)} | {half + Fr(6, 40)}
    check(len(vals) == 3, "readings distinguish hit +, hit -, miss")
    # joint budget (cap 9/4, each reform costs one)
    cap = Fr(9, 4)
    for H in (1, -1):
        th = ("A", H)
        oracle = max(welfare(th, a) for a in [(), ("A",), ("B",), ("A", "B")])
        check(oracle == (Fr(11, 2) if H == 1 else Fr(1)), ("oracle", H))
    for c in [Fr(k, 40) for k in range(1, 40)]:
        check((c + 1 + 1 <= cap) == (c <= Fr(1, 4)), ("pilot, one measurement and one reform", c))
    check(1 + 2 > cap, "one measurement leaves no room for both reforms")
    check(8 * Fr(5, 8) - 4 == 1, "crossing p = 5/8")
    print("Economic implementation: responses g/20, welfare 4H, 1, 4H + 3/2, readings 1/2 + g/40, "
          "target H, oracle 11/2 and 1, budget conditions: checked")


def main():
    print("Experiments under a hard cap")
    economic_implementation()
    qs = [Fr(1, 2), Fr(3, 5), Fr(2, 3), Fr(3, 4), Fr(4, 5), Fr(9, 10), Fr(1)]
    cs = [Fr(1, 10), Fr(1, 5), Fr(1, 4), Fr(3, 10), Fr(1, 2), Fr(9, 10)]
    gap = 0.0
    for q in qs:
        for c in cs:
            gap = max(gap, table_checks(q, c))
    print("Table of chance costs: all 20 cells (+ caps between rows) checked exactly at %d (q,c) pairs; LP cross-check gap %.2e"
          % (len(qs) * len(cs), gap))
    # the worked numbers of the chance-cost section
    q, c = Fr(4, 5), Fr(1, 4)
    alpha = Fr(1, 10)
    costs = {}
    for k, name in enumerate(("pure fixed", "pure adaptive", "mixed fixed", "mixed adaptive")):
        exp_vals = {Fr(0): (1, 1, Fr(1, 2), Fr(1, 2)), c: (q, q, Fr(1, 2), Fr(1, 2)), Fr(1): (q, q, Fr(1, 4), Fr(1, 4)),
                    1 + c: (q, 1 - q, Fr(1, 4), (1 - q) / 2), Fr(2): (0, 0, 0, 0)}
        costs[name] = min(cap for cap, v in exp_vals.items() if v[k] <= alpha)
    print("  q=4/5, c=1/4, alpha=1/10: least caps", {k: str(v) for k, v in costs.items()})
    check(costs == {"pure fixed": 2, "pure adaptive": 2, "mixed fixed": 2, "mixed adaptive": Fr(5, 4)}, "costs")
    check((2 - Fr(5, 4)) / 2 == Fr(3, 8), "saving 37.5%")
    # thresholds
    for qq in [Fr(k, 100) for k in range(50, 101)]:
        check((1 - qq < Fr(1, 4)) == (qq > Fr(3, 4)), "threshold 3/4")
        check(((1 - qq) / 2 < 1 - qq) == (qq < 1), "randomized guess after a miss")
        check(((1 - qq) / 2 < Fr(1, 4)) == (qq > Fr(1, 2)), "mixed adaptation")
    check(Fr(1, 5) * Fr(1, 2) == Fr(1, 10), "rejected shortcut")
    # the joint budget
    vals = None
    for q in qs + [Fr(7, 10), Fr(17, 20)]:
        for c in cs:
            r = section31(q, c)
            if (q, c) == (Fr(4, 5), Fr(1, 4)):
                vals = r
    print("Joint budget at q=4/5, c=1/4:", {k: str(v) for k, v in vals.items()})
    check(vals == {"mixed fixed": Fr(21, 13), "pure fixed": Fr(7, 2), "mixed adaptive": Fr(21, 16), "pure adaptive": Fr(3, 2)},
          "Figure 3 numbers")
    h, a, b, miss, zeta, R, p = joint_budget_value(Fr(4, 5), Fr(1, 4), True)
    check(zeta == Fr(5, 8) and 1 - zeta == Fr(3, 8), "zeta 5/8")
    # tie at h = 4/5: second case gives the same R with zeta 7/8
    G = Fr(7, 2)
    z2 = G / (Fr(3, 2) + G - 1)
    check(z2 * Fr(3, 2) == Fr(21, 16) and z2 == Fr(7, 8), "tie at 4/5")
    # Figure 3 endpoints
    ends = tuple(joint_budget_value(x, Fr(1, 4), True)[5] for x in (Fr(1, 2), Fr(4, 5), Fr(1)))
    print("  Figure 3 curve: R*(1/2) = %s, R*(4/5) = %s, R*(1) = %s" % ends)
    check(ends == (Fr(21, 13), Fr(21, 16), Fr(21, 20)), "Figure 3 curve values")
    check(joint_budget_value(Fr(4, 5), Fr(1, 4), False)[5] == Fr(21, 13), "Figure 3 fixed purchases 21/13")
    # priors in the certificate keep both reforms Bayes optimal without an audit: p >= 7/16
    for q in [Fr(k, 100) for k in range(50, 101)]:
        for adaptive in (True, False):
            p = joint_budget_value(q, Fr(1, 4), adaptive)[6]
            check(8 * p - Fr(5, 2) >= max(Fr(1), 8 * p - 4), ("prior range", q))
    # backward recursion
    for (q, c, cap, obj) in ((Fr(4, 5), Fr(1, 4), Fr(5, 4), "forecast"), (Fr(3, 5), Fr(1, 2), Fr(2), "forecast"),
                             (Fr(4, 5), Fr(1, 4), Fr(9, 4), "regret"), (Fr(2, 3), Fr(3, 10), Fr(9, 4), "regret")):
        recursion_check(q, c, cap, obj)
    print("Backward recursion = enumeration minimum: checked on 4 settings x 20 priors")
    print("failures:", FAIL[:5])
    print("RESULT:", "PASS" if not FAIL else "FAIL")


if __name__ == "__main__":
    main()
