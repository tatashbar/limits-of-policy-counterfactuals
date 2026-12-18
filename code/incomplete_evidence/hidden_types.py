"""Hidden types and imperfect records: the sharp population set and the identification criterion.

Theorem 19 and Proposition 20 of the paper: Section 24 ("Hidden types and imperfect records"). Model: finitely many types j, unknown shares p in
a polytope P (the simplex, possibly with upper caps p_j <= u_j), known observation matrix K
(columns are record laws), observed population law q = K p0. The fiber is {p in P : K p = q}.

Checked on random rational instances (300 drawn; 287 completed, the others are skipped when no
feasible point is drawn), in exact arithmetic (fractions, sympy):
  1. The sharp set of a scalar target tau'p is [min, max] over the fiber; the extremes are
     attained at fiber vertices (vertex enumeration), random convex combinations of vertices
     stay in the fiber and in the interval, and convex combinations of the two extreme
     vertices hit the values between.
  2. Identification (min = max) holds exactly when ker K intersected with V is contained in
     ker tau', with V the direction space of the minimal face of P containing the fiber.
  3. Uniform identification over all feasible q holds exactly when the same holds with V
     replaced by the direction space of P (tested at a relative-interior q).
  4. For a target law map G (columns = laws on the points 0, 1, 2 of the line), the
     Wasserstein-1 distance between images of fiber points is largest at a pair of fiber
     vertices (joint convexity).
Needs sympy. About 1.5 minutes.

Run from the repository root:  python3 -I -B code/incomplete_evidence/hidden_types.py
"""
import itertools
import random
from fractions import Fraction as Fr

import sympy as sp

random.seed(20261218)
FAIL = []
COUNT = {'identified': 0, 'not identified': 0, 'uniform': 0}


def rand_law(m, den=6):
    w = [random.randint(0, den) for _ in range(m)]
    if sum(w) == 0:
        w[random.randrange(m)] = 1
    s = sum(w)
    return [Fr(x, s) for x in w]


def vertices(K, q, caps):
    """All vertices of {p >= 0, p <= caps, sum p = 1, K p = q} (exact)."""
    J = len(caps)
    verts = set()
    for pattern in itertools.product((0, 1, 2), repeat=J):  # 0 free, 1 at 0, 2 at cap
        if any(pt == 2 and caps[j] is None for j, pt in enumerate(pattern)):
            continue
        free = [j for j in range(J) if pattern[j] == 0]
        fixed = {j: (Fr(0) if pattern[j] == 1 else caps[j]) for j in range(J) if pattern[j] != 0}
        rows = [[Fr(1)] * J] + [list(r) for r in K]
        rhs = [Fr(1)] + list(q)
        A = sp.Matrix([[sp.Rational(r[j].numerator, r[j].denominator) for j in free] for r in rows]) if free else None
        b = sp.Matrix([sp.Rational((rhs[i] - sum(rows[i][j] * fixed[j] for j in fixed)).numerator,
                                   (rhs[i] - sum(rows[i][j] * fixed[j] for j in fixed)).denominator)
                       for i in range(len(rows))])
        if not free:
            if all(v == 0 for v in b):
                p = tuple(fixed[j] for j in range(J))
                verts.add(p)
            continue
        if A.rank() < len(free):
            continue
        aug = A.row_join(b)
        if aug.rank() != A.rank():
            continue
        sol = A.solve_least_squares(b) if A.rows > A.cols else A.solve(b)
        if A * sol != b:
            continue
        p = [None] * J
        for k, j in enumerate(free):
            p[j] = Fr(int(sp.fraction(sol[k])[0]), int(sp.fraction(sol[k])[1]))
        for j in fixed:
            p[j] = fixed[j]
        ok = all(x >= 0 for x in p) and all(caps[j] is None or p[j] <= caps[j] for j in range(J))
        if ok:
            verts.add(tuple(p))
    return sorted(verts)


def nullspace(rows, J):
    M = sp.Matrix([[sp.Rational(x.numerator, x.denominator) for x in r] for r in rows]) if rows else sp.zeros(0, J)
    if M.rows == 0:
        return [sp.eye(J)[:, j] for j in range(J)]
    return M.nullspace()


def criterion(K, tau, tight_rows, J):
    rows = [list(r) for r in K] + [[Fr(1)] * J] + tight_rows
    tauv = sp.Matrix([[sp.Rational(t.numerator, t.denominator) for t in tau]])
    return all((tauv * d)[0] == 0 for d in nullspace(rows, J))


def w1_line(a, b):
    """Wasserstein-1 on points 0,1,2,... with unit gaps: sum of |CDF differences|."""
    s, ca, cb = Fr(0), Fr(0), Fr(0)
    for x, y in zip(a[:-1], b[:-1]):
        ca += x
        cb += y
        s += abs(ca - cb)
    return s


def one_instance(trial):
    J = random.randint(3, 5)
    m = random.randint(2, 3)
    cols = [rand_law(m) for _ in range(J)]
    if random.random() < 0.5:  # force a duplicated or mixed column -> nontrivial kernel
        i, k = random.sample(range(J), 2)
        cols[k] = list(cols[i])
    K = [[cols[j][y] for j in range(J)] for y in range(m)]
    caps = [None] * J
    if random.random() < 0.5:
        for j in random.sample(range(J), random.randint(1, J - 1)):
            caps[j] = Fr(random.randint(2, 6), 7)
    # a feasible p0
    for _ in range(100):
        p0 = rand_law(J, 5)
        if all(caps[j] is None or p0[j] <= caps[j] for j in range(J)):
            break
    else:
        return 0
    if random.random() < 0.3:  # put p0 on a face: zero out a coordinate
        j0 = random.randrange(J)
        if p0[j0] > 0 and p0[j0] < 1:
            rest = 1 - p0[j0]
            p0 = [Fr(0) if j == j0 else p0[j] / rest for j in range(J)]
            if not all(caps[j] is None or p0[j] <= caps[j] for j in range(J)):
                return 0
    q = [sum(K[y][j] * p0[j] for j in range(J)) for y in range(m)]
    V = vertices(K, q, caps)
    if not V:
        FAIL.append(("no vertex though p0 feasible", trial))
        return 0
    # target: random, or a combination of rows of K (identified by construction)
    if random.random() < 0.4:
        coef = [Fr(random.randint(-3, 3)) for _ in range(m)]
        tau = [sum(coef[y] * K[y][j] for y in range(m)) + Fr(random.randint(-2, 2)) for j in range(J)]
    else:
        tau = [Fr(random.randint(-4, 4), random.randint(1, 3)) for _ in range(J)]
    vals = [sum(t * x for t, x in zip(tau, v)) for v in V]
    lo, hi = min(vals), max(vals)
    # 1. every fiber point (random convex combos of vertices) lies in [lo,hi]; values between are hit
    for _ in range(20):
        w = rand_law(len(V), 9)
        p = [sum(w[k] * V[k][j] for k in range(len(V))) for j in range(J)]
        if [sum(K[y][j] * p[j] for j in range(J)) for y in range(m)] != q:
            FAIL.append(("combo not in fiber", trial))
        val = sum(t * x for t, x in zip(tau, p))
        if not lo <= val <= hi:
            FAIL.append(("value outside", trial))
    vlo, vhi = V[vals.index(lo)], V[vals.index(hi)]
    for lam in (Fr(1, 3), Fr(1, 2), Fr(5, 7)):
        p = [lam * a + (1 - lam) * b for a, b in zip(vlo, vhi)]
        if sum(t * x for t, x in zip(tau, p)) != lam * lo + (1 - lam) * hi:
            FAIL.append(("fill", trial))
    # 2. local criterion with the minimal face of P containing the fiber
    tight = []
    for j in range(J):
        if all(v[j] == 0 for v in V):
            tight.append([Fr(1) if k == j else Fr(0) for k in range(J)])
        elif caps[j] is not None and all(v[j] == caps[j] for v in V):
            tight.append([Fr(1) if k == j else Fr(0) for k in range(J)])
    ident = (lo == hi)
    COUNT['identified' if ident else 'not identified'] += 1
    if criterion(K, tau, tight, J) != ident:
        FAIL.append(("criterion mismatch", trial, K, q, tau, V))
    # 3. uniform criterion with dir(P) = {sum d = 0} (P is full-dimensional in the simplex here)
    uni = criterion(K, tau, [], J)
    COUNT['uniform'] += uni
    # identification at a relative-interior q of P
    for _ in range(100):
        pr = [Fr(random.randint(1, 9)) for _ in range(J)]
        s = sum(pr)
        pr = [x / s for x in pr]
        if all(caps[j] is None or pr[j] < caps[j] for j in range(J)):
            break
    else:
        return 1
    qr = [sum(K[y][j] * pr[j] for j in range(J)) for y in range(m)]
    Vr = vertices(K, qr, caps)
    valsr = [sum(t * x for t, x in zip(tau, v)) for v in Vr]
    if uni != (min(valsr) == max(valsr)):
        FAIL.append(("uniform criterion mismatch", trial))
    if uni and not ident:
        FAIL.append(("uniform but not identified at a face q", trial))
    # 4. transport diameter at vertex pairs
    G = [rand_law(3) for _ in range(J)]  # column j: law of the target path under type j

    def image(p):
        return [sum(p[j] * G[j][z] for j in range(J)) for z in range(3)]
    dv = max(w1_line(image(a), image(b)) for a in V for b in V)
    for _ in range(20):
        w1 = rand_law(len(V), 9)
        w2 = rand_law(len(V), 9)
        pa = [sum(w1[k] * V[k][j] for k in range(len(V))) for j in range(J)]
        pb = [sum(w2[k] * V[k][j] for k in range(len(V))) for j in range(J)]
        if w1_line(image(pa), image(pb)) > dv:
            FAIL.append(("transport diameter exceeded off vertices", trial))
    return 1


def main():
    done = 0
    trials = 300
    ident_count = 0
    for t in range(trials):
        done += one_instance(t)
    print("Hidden types: sharp population set and identification criterion")
    print("random rational instances completed:", done, "of", trials)
    print("cases:", COUNT)
    print("failures:", len(FAIL))
    for f in FAIL[:5]:
        print("  ", f[:2])
    print("RESULT:", "PASS" if not FAIL and done > 200 else "FAIL")


if __name__ == "__main__":
    main()
