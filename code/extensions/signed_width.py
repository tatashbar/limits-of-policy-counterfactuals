"""Section 12 (signed interactions): Proposition 12 and formula (14) of Proposition 13.

Model: q_i = b_i(p) + (G x)_i with a known real matrix G (zero diagonal),
marginal cost c_i continuous, c_i(0) = 0, secant slopes in [m_i, M_i],
|b_i(p) - b_i(p')| <= L_i delta(p, p'), free selection of a pure Nash
equilibrium. Target at distance r > 0 from a finite history set H.

Proposition 12: the worst width
    sup over datasets on H of  max { w'(x - y) : x, y target actions of
    two models compatible with the dataset }
equals the optimum of the finite disjunctive linear system "two copies of
the cost and equilibrium constraints at one common free historical row
(z, q) and two target rows, signed price equation, |b^t - b^h| <= L r".
We solve that system EXACTLY with z3 (linear real arithmetic with
disjunctions, optimisation over all branches at once).

Formula (14): K = diag(m) - G a P-matrix, H_S = inverse of K_SS,
if 2 r max_{S, i in S} sum_{j in S} |(H_S)_ij| L_j <= 1 then
    Delta* = 2 r max_S || diag(L_S) H_S' w_S ||_1 .

Checks:
 (a) on random instances that satisfy the hypotheses of (14), the exact
     optimum of the Proposition 12 system equals (14);
 (b) on random instances where only the P-matrix hypothesis holds
     (r large), the optimum never exceeds (14) (the upper-bound half of
     the proof of (14) needs no size condition);
 (c) the explicit two-economy construction of the text (quadratic costs,
     active set S anchored at 1/2, others forced to zero, distance ramp)
     gives two equilibria with a common history whose difference is (14).
Exact rational arithmetic throughout.
"""
import itertools
import random
from fractions import Fraction as Fr

import z3


def det(A):
    n = len(A)
    A = [row[:] for row in A]
    d = Fr(1)
    for c in range(n):
        p = None
        for r_ in range(c, n):
            if A[r_][c] != 0:
                p = r_
                break
        if p is None:
            return Fr(0)
        if p != c:
            A[c], A[p] = A[p], A[c]
            d = -d
        d *= A[c][c]
        for r_ in range(c + 1, n):
            f = A[r_][c] / A[c][c]
            for k in range(c, n):
                A[r_][k] -= f * A[c][k]
    return d


def inv(A):
    n = len(A)
    M = [A[i][:] + [Fr(int(i == j)) for j in range(n)] for i in range(n)]
    for c in range(n):
        p = next(r_ for r_ in range(c, n) if M[r_][c] != 0)
        M[c], M[p] = M[p], M[c]
        pv = M[c][c]
        M[c] = [v / pv for v in M[c]]
        for r_ in range(n):
            if r_ != c and M[r_][c] != 0:
                f = M[r_][c]
                M[r_] = [a - f * b for a, b in zip(M[r_], M[c])]
    return [row[n:] for row in M]


def subsets(n):
    for k in range(1, n + 1):
        for S in itertools.combinations(range(n), k):
            yield list(S)


def is_P(K):
    n = len(K)
    return all(det([[K[i][j] for j in S] for i in S]) > 0 for S in subsets(n))


def formula14(m, G, L, r, w):
    n = len(m)
    K = [[(m[i] if i == j else Fr(0)) - G[i][j] for j in range(n)] for i in range(n)]
    best, bestS, size = Fr(0), [], Fr(0)
    for S in subsets(n):
        HS = inv([[K[i][j] for j in S] for i in S])
        for a in range(len(S)):
            size = max(size, 2 * r * sum(abs(HS[a][b]) * L[S[b]] for b in range(len(S))))
        val = sum(L[S[b]] * abs(sum(HS[a][b] * w[S[a]] for a in range(len(S))))
                  for b in range(len(S)))
        val = 2 * r * val
        if val > best:
            best, bestS = val, S
    return best, bestS, size


def to_fr(v):
    if z3.is_rational_value(v):
        return Fr(v.numerator_as_long(), v.denominator_as_long())
    if z3.is_int_value(v):
        return Fr(v.as_long())
    raise ValueError(str(v))


def prop7_optimum(m, M, G, L, r, w):
    n = len(m)
    R = lambda q: z3.RealVal(str(q))
    opt = z3.Optimize()
    z = [z3.Real(f"z{i}") for i in range(n)]
    qh = [z3.Real(f"qh{i}") for i in range(n)]
    xs = []
    for c in range(2):
        x = [z3.Real(f"x{c}_{i}") for i in range(n)]
        bt = [z3.Real(f"bt{c}_{i}") for i in range(n)]
        dh = [z3.Real(f"dh{c}_{i}") for i in range(n)]
        dt = [z3.Real(f"dt{c}_{i}") for i in range(n)]
        for i in range(n):
            bh_i = qh[i] - sum(R(G[i][j]) * z[j] for j in range(n))
            qt_i = bt[i] + sum(R(G[i][j]) * x[j] for j in range(n))
            opt.add(bt[i] - bh_i <= R(L[i] * r), bh_i - bt[i] <= R(L[i] * r))
            # cost secants between ordered knots (0,0), (z,dh), (x,dt)
            opt.add(R(m[i]) * z[i] <= dh[i], dh[i] <= R(M[i]) * z[i])
            opt.add(R(m[i]) * x[i] <= dt[i], dt[i] <= R(M[i]) * x[i])
            opt.add(z3.Implies(z[i] <= x[i], z3.And(R(m[i]) * (x[i] - z[i]) <= dt[i] - dh[i],
                                                     dt[i] - dh[i] <= R(M[i]) * (x[i] - z[i]))))
            opt.add(z3.Implies(x[i] <= z[i], z3.And(R(m[i]) * (z[i] - x[i]) <= dh[i] - dt[i],
                                                     dh[i] - dt[i] <= R(M[i]) * (z[i] - x[i]))))
            for (a, q, d) in ((z[i], qh[i], dh[i]), (x[i], qt_i, dt[i])):
                opt.add(z3.Or(z3.And(a == 0, q <= d),
                              z3.And(a >= 0, a <= 1, q == d),
                              z3.And(a == 1, q >= d)))
        xs.append(x)
    obj = sum(R(w[i]) * (xs[0][i] - xs[1][i]) for i in range(n))
    h = opt.maximize(obj)
    assert opt.check() == z3.sat
    val = opt.model().eval(obj, model_completion=True)
    return to_fr(z3.simplify(val))


def construction(m, G, L, r, w, S):
    """Text's attaining pair; returns w'(x - y) after checking equilibria."""
    n = len(m)
    K = [[(m[i] if i == j else Fr(0)) - G[i][j] for j in range(n)] for i in range(n)]
    HS = inv([[K[i][j] for j in S] for i in S])
    g = [sum(HS[a][b] * w[S[a]] for a in range(len(S))) for b in range(len(S))]
    e = [L[S[b]] * r * (1 if g[b] >= 0 else -1) for b in range(len(S))]
    z = [Fr(1, 2) if i in S else Fr(0) for i in range(n)]
    C = sum(abs(G[i][j]) for i in range(n) for j in range(n)) + 1
    bh = []
    for i in range(n):
        if i in S:
            bh.append(m[i] * z[i] - sum(G[i][j] * z[j] for j in range(n)))
        else:
            bh.append(-C)
    outs = []
    for sg in (1, -1):
        bt = bh[:]
        for b, i in enumerate(S):
            bt[i] = bh[i] + sg * e[b]
        xS = [Fr(1, 2) + sg * sum(HS[a][b] * e[b] for b in range(len(S))) for a in range(len(S))]
        x = [Fr(0)] * n
        for a, i in enumerate(S):
            x[i] = xS[a]
        # equilibrium check with c_i(x) = m_i x
        for i in range(n):
            q = bt[i] + sum(G[i][j] * x[j] for j in range(n))
            assert 0 <= x[i] <= 1
            if x[i] == 0:
                assert q <= 0
            else:
                assert q == m[i] * x[i]
            assert abs(bt[i] - bh[i]) <= L[i] * r
        # history equilibrium
        for i in range(n):
            q = bh[i] + sum(G[i][j] * z[j] for j in range(n))
            if z[i] == 0:
                assert q <= 0
            else:
                assert q == m[i] * z[i]
        outs.append(x)
    return sum(w[i] * (outs[0][i] - outs[1][i]) for i in range(n))


def rand_fr(rng, lo, hi, den=8):
    return Fr(rng.randint(int(lo * den), int(hi * den)), den)


def main():
    rng = random.Random(20261218)
    ok = True
    na = nb = 0
    tries = 0
    sizes = {}
    negs = [0]
    while (na < 40 or nb < 25) and tries < 5000:
        tries += 1
        n = rng.choice([1, 2, 2, 3])
        m = [Fr(rng.randint(2, 8), 4) for _ in range(n)]
        M = [mi * Fr(rng.randint(4, 12), 4) for mi in m]
        G = [[Fr(0) if i == j else rand_fr(rng, -1, 1) for j in range(n)] for i in range(n)]
        K = [[(m[i] if i == j else Fr(0)) - G[i][j] for j in range(n)] for i in range(n)]
        if not is_P(K):
            continue
        L = [Fr(rng.randint(1, 8), 4) for _ in range(n)]
        w = [rand_fr(rng, -1, 1) for _ in range(n)]
        r = Fr(rng.randint(1, 40), 40)
        f14, S, size = formula14(m, G, L, r, w)
        if size <= 1 and na < 40:
            lp = prop7_optimum(m, M, G, L, r, w)
            cons = construction(m, G, L, r, w, S) if S else Fr(0)
            good = (lp == f14) and (cons == f14)
            na += 1
            sizes[len(S)] = sizes.get(len(S), 0) + 1
            if any(G[i][j] < 0 for i in range(n) for j in range(n)):
                negs[0] += 1
            if not good:
                ok = False
                print("MISMATCH (a)", n, m, G, L, r, w, lp, f14, cons)
        elif size > 1 and nb < 25:
            lp = prop7_optimum(m, M, G, L, r, w)
            nb += 1
            if lp > f14:
                ok = False
                print("UPPER BOUND VIOLATED (b)", n, m, G, L, r, w, lp, f14)
            elif lp < f14:
                print(f"  (b) size condition fails: LP optimum {lp} < formula {f14} (n={n})")
    print(f"(a) {na} instances with P-matrix and size condition: Prop 7 optimum = (14) = construction")
    print(f"    maximizing |S| counts {dict(sorted(sizes.items()))}; instances with a negative entry of G: {negs[0]}")
    print(f"(b) {nb} instances with P-matrix, size condition violated: Prop 7 optimum <= (14)")
    print("RESULT: PASS" if ok and na >= 40 and nb >= 25 else "RESULT: FAIL")


if __name__ == "__main__":
    main()
