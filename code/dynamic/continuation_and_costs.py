"""Continuation values, the purchase comparison, the stock value recursion and the cost range.

Sections 17 ("Continuation values and optimal choices"), 18 ("Constructing and excluding whole paths")
and 21 ("How persistence changes the result"). Exact rational arithmetic (fractions, sympy
rationals) on random instances with fixed seeds; part D compares an exact solution with a
long truncated series in floating point (tolerance 1e-12).
A. The continuation-adjusted return: the derivative of a firm's full discounted payoff in its
   own date-d investment equals beta^d (D_i + spillover - c_i(x)), with
   D_i = b_i(s_d) + sum_k beta^k E[r_i(s_{d+k})]' R^{k-1} B_i, for random R, B, returns and a
   finite career (symbolic in all actions; 6 instances, all dates).
B. The purchase comparison: for random two-firm instances with a binary shock resolved before
   date 1, a perfect public signal bought at date 0 and a nonzero initial stock, the buyer's
   full expected payoff difference (buy minus skip, before the fee) equals
   E[G_i | buy] - G_i(skip) with G_i = Q_i x_i - C_i(x_i) + sum_{j != i} H_ij (x_j - 1/2)
   (40 instances); without the rival term H_ij the equality fails (counted).
C. The faster subclass: the value of binary news is p(1-p)(Q1-Q0)^2/(2m) for a buyer with no
   incoming links and zero H_ij (200 cases).
D. The stock value recursion P = r + beta R' K P reproduces the series in D_i (5 random chains).
E. The cost range: for knots (u, c_u), (v, c_v), h = v - u, D = M - m, a = c_v - c_u - m h with
   0 <= a <= D h, every marginal cost with secant slopes in [m, M] through the knots has
       C(v) - C(u) in  c_u h + m h^2/2 + [a^2/(2D), a h - a^2/(2D)]   (zero bracket if D = 0);
   the two ends are attained by admissible marginal costs, 3000 random admissible marginal
   costs fall inside, and mixtures of the two ends fill the bracket.

Run from the repository root:  python3 -I -B code/dynamic/continuation_and_costs.py
"""
from fractions import Fraction as F
import random

import sympy as sp

random.seed(20261218)
ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


def rnd(lo, hi, den=12):
    return F(random.randint(int(lo * den), int(hi * den)), den)


def matmul(A, B):
    return [[sum(A[i][t] * B[t][j] for t in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]


def matvec(A, v):
    return [sum(A[i][t] * v[t] for t in range(len(v))) for i in range(len(A))]


def matpow_vec(R, k, v):
    for _ in range(k):
        v = matvec(R, v)
    return v


def col(B, i):
    return [B[r][i] for r in range(len(B))]


def rand_R(k):
    while True:
        R = [[rnd(0, F(1, 2)) for _ in range(k)] for _ in range(k)]
        # row sums < 1 gives rho(R) < 1 for a nonnegative matrix
        if all(sum(row) < 1 for row in R):
            return R


# ---------------- A. the continuation-adjusted return ----------------
passA = True
for trial in range(6):
    n, k, N = 2, 2, 5
    beta = rnd(F(1, 4), F(5, 6))
    R = rand_R(k)
    B = [[rnd(0, 1) for _ in range(n)] for _ in range(k)]
    b = [[rnd(-1, 1) for _ in range(N)] for _ in range(n)]
    r = [[[rnd(-1, 1) for _ in range(k)] for _ in range(N)] for _ in range(n)]
    gsp = [rnd(0, F(1, 2)) for _ in range(n)]
    m = [rnd(1, 2) for _ in range(n)]
    z0 = [rnd(-1, 1) for _ in range(k)]
    x = [[sp.Symbol(f"x{i}_{d}") for d in range(N)] for i in range(n)]
    S = lambda q: sp.Rational(q.numerator, q.denominator)
    for i in range(n):
        j = 1 - i
        z = [S(v) for v in z0]
        pay = 0
        for d in range(N):
            q = S(b[i][d]) + S(gsp[i]) * (x[j][d] - sp.Rational(1, 2))
            pay += S(beta) ** d * (sum(S(r[i][d][c]) * z[c] for c in range(k)) + x[i][d] * q - S(m[i]) * x[i][d] ** 2 / 2)
            z = [sum(S(R[c][t]) * z[t] for t in range(k)) + sum(S(B[c][l]) * (x[l][d] - sp.Rational(1, 2)) for l in range(n))
                 for c in range(k)]
        for d in range(N):
            cont = F(0)
            for kk in range(1, N - d):
                w = matpow_vec(R, kk - 1, col(B, i))
                cont += beta ** kk * sum(r[i][d + kk][c] * w[c] for c in range(k))
            Dfor = S(b[i][d]) + S(cont)
            expected = S(beta) ** d * (Dfor + S(gsp[i]) * (x[j][d] - sp.Rational(1, 2)) - S(m[i]) * x[i][d])
            if sp.simplify(sp.diff(pay, x[i][d]) - expected) != 0:
                passA = False
check("A. continuation-adjusted return D_i: own-action derivative of the full payoff (6 random instances, all dates)", passA)

# ---------------- B. purchase comparison ----------------
passB = True
countB = 0
norival_differs = 0
while countB < 40:
    n, k, N = 2, 2, 4
    beta = rnd(F(1, 4), F(5, 6))
    R = rand_R(k)
    B = [[rnd(0, F(1, 2)) for _ in range(n)] for _ in range(k)]
    gsp = [rnd(0, F(1, 3)) for _ in range(n)]        # firm i's price rises by g_i (x_j - 1/2)
    m = [rnd(F(3, 2), 3) for _ in range(n)]
    p = rnd(F(1, 6), F(5, 6))
    z0 = [rnd(-1, 1) for _ in range(k)]
    # instrument-dependent returns per date and shock state w in {0,1}; date 0 common
    bvals = {(d, w): [rnd(F(1, 3), F(2, 3) * 2) for _ in range(n)] for d in range(N) for w in (0, 1)}
    rvals = {(d, w): [[rnd(F(-1, 2), F(1, 2)) for _ in range(k)] for _ in range(n)] for d in range(N) for w in (0, 1)}
    for w in (1,):
        bvals[(0, w)] = bvals[(0, 0)]
        rvals[(0, w)] = rvals[(0, 0)]
    probs = {0: 1 - p, 1: p}

    def Er(i, d, info):
        if info is None:
            return [sum(probs[w] * rvals[(d, w)][i][c] for w in (0, 1)) for c in range(k)]
        return rvals[(d, info)][i]

    def Hmat(i, j, d, info):
        tot = F(0)
        for kk in range(1, N - d):
            wv = matpow_vec(R, kk - 1, col(B, j))
            e = Er(i, d + kk, info)
            tot += beta ** kk * sum(e[c] * wv[c] for c in range(k))
        return tot

    def nash(D):
        # x_i = (D_i + g_i (x_j - 1/2)) / m_i, interior
        a11, a12, a21, a22 = m[0], -gsp[0], -gsp[1], m[1]
        r1, r2 = D[0] - gsp[0] / 2, D[1] - gsp[1] / 2
        det = a11 * a22 - a12 * a21
        return [(r1 * a22 - a12 * r2) / det, (a11 * r2 - a21 * r1) / det]

    def profile(d, info, bstate):
        D = [bvals[(d, bstate)][i] + Hmat(i, i, d, info) for i in range(n)]
        return nash(D)

    # future dates d >= 1 depend only on the resolved state w (shock known)
    future = {w: [profile(d, w, w) for d in range(1, N)] for w in (0, 1)}
    x0 = {'skip': profile(0, None, 0), 0: profile(0, 0, 0), 1: profile(0, 1, 0)}
    allx = [x0[a] for a in x0] + [v for w in (0, 1) for v in future[w]]
    if not all(0 < v < 1 for xx in allx for v in xx):
        continue
    countB += 1

    def full_payoff(i, xdate0, w):
        j = 1 - i
        z = list(z0)
        tot = F(0)
        path = [xdate0] + future[w]
        for d in range(N):
            xx = path[d]
            st = 0 if d == 0 else w
            q = bvals[(d, st)][i] + gsp[i] * (xx[j] - F(1, 2))
            tot += beta ** d * (sum(rvals[(d, st)][i][c] * z[c] for c in range(k)) + xx[i] * q - m[i] * xx[i] ** 2 / 2)
            z = [sum(R[c][t] * z[t] for t in range(k)) + sum(B[c][l] * (xx[l] - F(1, 2)) for l in range(n)) for c in range(k)]
        return tot

    i = 0
    buy_full = sum(probs[w] * full_payoff(i, x0[w], w) for w in (0, 1))
    skip_full = sum(probs[w] * full_payoff(i, x0['skip'], w) for w in (0, 1))

    def G(info, xx):
        D = bvals[(0, 0)][i] + Hmat(i, i, 0, info)
        Q = D + gsp[i] * (xx[1] - F(1, 2))
        return Q * xx[i] - m[i] * xx[i] ** 2 / 2 + Hmat(i, 1, 0, info) * (xx[1] - F(1, 2))

    EG = sum(probs[w] * G(w, x0[w]) for w in (0, 1))
    if buy_full - skip_full != EG - G(None, x0['skip']):
        passB = False

    def G_norival(info, xx):
        D = bvals[(0, 0)][i] + Hmat(i, i, 0, info)
        Q = D + gsp[i] * (xx[1] - F(1, 2))
        return Q * xx[i] - m[i] * xx[i] ** 2 / 2

    EGn = sum(probs[w] * G_norival(w, x0[w]) for w in (0, 1))
    if buy_full - skip_full != EGn - G_norival(None, x0['skip']):
        norival_differs += 1
check("B. purchase comparison E[G|buy]-G(skip) equals the full payoff difference (40 random instances, z_0 != 0)", passB)
check(f"B. without the rival term H_ij the comparison differs from the full payoff difference ({norival_differs} of 40 instances)",
      norival_differs > 0)

# ---------------- C. binary news value for a buyer without incoming links ----------------
passC = True
for _ in range(200):
    p = rnd(F(1, 12), F(11, 12))
    mm = rnd(F(1, 2), 3)
    Q1, Q0 = rnd(0, mm), rnd(0, mm)       # interior choices Q/m in [0,1]
    val = p * Q1 ** 2 / (2 * mm) + (1 - p) * Q0 ** 2 / (2 * mm) - (p * Q1 + (1 - p) * Q0) ** 2 / (2 * mm)
    passC &= (val == p * (1 - p) * (Q1 - Q0) ** 2 / (2 * mm))
check("C. value of binary news p(1-p)(Q1-Q0)^2/(2m) (200 random cases)", passC)

# ---------------- D. stock value recursion ----------------
passD = True
for _ in range(5):
    k, nh = 2, 3
    beta = rnd(F(1, 4), F(5, 6))
    R = rand_R(k)
    Bi = [rnd(0, 1) for _ in range(k)]
    Kc = []
    for h in range(nh):
        w = [F(random.randint(1, 5)) for _ in range(nh)]
        Kc.append([v / sum(w) for v in w])
    rh = [[rnd(-1, 1) for _ in range(k)] for _ in range(nh)]
    # unknowns P[h][c]; P(h) = r(h) + beta R^T sum_h' K(h'|h) P(h')
    dim = nh * k
    M = sp.zeros(dim, dim)
    rhs = sp.zeros(dim, 1)
    for h in range(nh):
        for c in range(k):
            row = h * k + c
            M[row, row] += 1
            rhs[row] = sp.Rational(rh[h][c].numerator, rh[h][c].denominator)
            for h2 in range(nh):
                for t in range(k):
                    coef = beta * R[t][c] * Kc[h][h2]
                    M[row, h2 * k + t] -= sp.Rational(coef.numerator, coef.denominator)
    sol = M.LUsolve(rhs)
    P = [[F(int(sp.fraction(sol[h * k + c])[0]), int(sp.fraction(sol[h * k + c])[1])) for c in range(k)] for h in range(nh)]
    for h in range(nh):
        exact = beta * sum(Bi[c] * sum(Kc[h][h2] * P[h2][c] for h2 in range(nh)) for c in range(k))
        # series sum_{k>=1} beta^k E[r(h_{d+k})]^T R^{k-1} B_i, truncated at 200 terms (floats)
        dist = [float(v) for v in Kc[h]]
        Kf = [[float(v) for v in row] for row in Kc]
        Rf = [[float(v) for v in row] for row in R]
        wv = [float(v) for v in Bi]
        series = 0.0
        for kk in range(1, 200):
            Ervec = [sum(dist[h2] * float(rh[h2][c]) for h2 in range(nh)) for c in range(k)]
            series += float(beta) ** kk * sum(Ervec[c] * wv[c] for c in range(k))
            dist = [sum(dist[a] * Kf[a][b2] for a in range(nh)) for b2 in range(nh)]
            wv = [sum(Rf[c][t] * wv[t] for t in range(k)) for c in range(k)]
        passD &= abs(series - float(exact)) < 1e-12
check("D. P-recursion equals the continuation series in D_i (5 random chains, all nodes)", passD)

# ---------------- E. the cost range ----------------
random.seed(18)


def rnd24(lo, hi, den=24):
    return F(random.randint(int(lo * den), int(hi * den)), den)


def area_pl(knots):
    """Integral of a piecewise linear function given by knots [(t, value)]."""
    return sum((t2 - t1) * (f1 + f2) / 2 for (t1, f1), (t2, f2) in zip(knots, knots[1:]))


def slopes_ok(knots, lo, hi):
    return all(lo <= (f2 - f1) / (t2 - t1) <= hi for (t1, f1), (t2, f2) in zip(knots, knots[1:]) if t2 > t1)


inside, ends, admissible = True, True, True
for trial in range(3000):
    m = rnd24(F(1, 4), 2)
    M = m + (rnd24(0, 2) if trial % 7 else F(0))
    D = M - m
    u = rnd24(0, F(1, 2))
    h = rnd24(F(1, 24), F(1, 2))
    cu = rnd24(0, 2)
    a = rnd24(0, 1) * D * h
    lo = cu * h + m * h * h / 2 + (a * a / (2 * D) if D else 0)
    hi = cu * h + m * h * h / 2 + (a * h - a * a / (2 * D) if D else 0)
    # extremal marginal costs: g_low(t) = max(0, a - D(h-t)), g_high(t) = min(a, D t)
    if D:
        kl = [(F(0), F(0)), (h - a / D, F(0)), (h, a)]
        kh = [(F(0), F(0)), (a / D, a), (h, a)]
    else:
        kl = kh = [(F(0), F(0)), (h, F(0))]
    to_c = lambda kn: [(t, cu + m * t + g) for t, g in kn]
    admissible &= slopes_ok(to_c(kl), m, M) and slopes_ok(to_c(kh), m, M)
    ends &= area_pl(to_c(kl)) == lo and area_pl(to_c(kh)) == hi
    # random admissible marginal cost with slopes in [m, M] through the two knots
    pieces = random.randint(1, 6)
    cuts = sorted(rnd24(0, 1) * h for _ in range(pieces - 1))
    ts = [F(0)] + cuts + [h]
    ls = [t2 - t1 for t1, t2 in zip(ts, ts[1:])]
    s = [rnd24(0, 1) * D for _ in ls]
    tot = sum(si * li for si, li in zip(s, ls))
    if tot >= a:
        s = [si * (a / tot) if tot else si for si in s]
    else:
        t = (a - tot) / (D * h - tot)
        s = [si + (D - si) * t for si in s]
    kn = [(F(0), F(0))]
    for li, si, t2 in zip(ls, s, ts[1:]):
        kn.append((t2, kn[-1][1] + si * li))
    if kn[-1][1] != a:
        inside = False
        continue
    c = to_c(kn)
    inside &= slopes_ok(c, m, M) and lo <= area_pl(c) <= hi
check("E. extremal marginal costs are admissible (slopes in [m, M])", admissible)
check("E. they attain the two ends of the cost range exactly", ends)
check("E. random admissible marginal costs give areas inside the bracket (3000 cases)", inside)

# intermediate values: the mixture (1-th) g_low + th g_high is admissible with area (1-th) lo + th hi
mix_ok = True
for _ in range(500):
    m = rnd24(F(1, 4), 2)
    D = rnd24(F(1, 24), 2)
    h = rnd24(F(1, 24), F(1, 2))
    a = rnd24(0, 1) * D * h
    th = rnd24(0, 1)
    glow = lambda t: max(F(0), a - D * (h - t))
    ghigh = lambda t: min(a, D * t)
    pts = sorted({F(0), h, h - a / D, a / D})
    kn = [(t, (1 - th) * glow(t) + th * ghigh(t)) for t in pts]
    lo_g = a * a / (2 * D)
    hi_g = a * h - a * a / (2 * D)
    mix_ok &= slopes_ok(kn, 0, D) and area_pl(kn) == (1 - th) * lo_g + th * hi_g
check("E. mixtures of the two extremes are admissible and fill the bracket", mix_ok)

print("RESULT: PASS" if ok else "RESULT: FAIL")
