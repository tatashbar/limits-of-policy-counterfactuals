"""The announcement example of Section 23 ("A subsidy announcement") and the related numbers of Section 33.

Two identical firms, c_i(x) = x, reciprocal spillover F(v) = (v - 1/2)/4, beta = 2/3,
R = diag(1/2, 3/4), each column of B equal to (1/2, 1/4), historical subsidies constant
at -1 and 0, b_i = 1/2, stock returns r^sigma(s) = sigma (1,1) dist(s, {-1, 0}); the
announced rule pays 1/4 at date one and nothing otherwise.

Checks, in exact rational arithmetic (fractions; sympy for one symbolic derivative):
  1. the change sigma/8 of the continuation incentive at date zero, the date-zero
     investments 1/3 and 2/3, centred investment from date one on, the stock gap (1/3, 1/6)
     at date one and its decay at the rates 1/2 and 3/4;
  2. optimality of 1/3 and 2/3 against the full discounted payoff (derivative in the own
     date-zero action, rival fixed, strict concavity);
  3. the quantities of the trajectory bound for this instance (L_i = 0, ell_i = (1, 1)):
     e_0 = 1/8, u_0 = 1/3, the stock bounds V_d equal to the stock gaps of the two
     economies, and the three numbers of Figure 2 (lambda = 1/2, all four weights 1/4):
     1/12 at date zero, 11/96 through date one, 23/180 over the infinite path (closed form,
     and prefix sum plus exact geometric tail); the tail bound of Section 21
     dominates the omitted cost; the gaps plotted in Figure 2;
  4. varying histories: with b_i(s) = 1/2 + min(0, s + 1/4)/6 the -1 history has
     x = q_spot = 1/3, the zero history stays at 1/2, and the target predictions are unchanged;
  5. separate mechanisms: initial gap 1/4 without the strategic channel, 2/9 without the
     institutional loading, date-zero investment 7/12 with B halved against 2/3;
  6. the off-target return measurement at s = 1/8 reads +1/8 and -1/8;
  7. active learning: the third economy fits the history and is 1-Lipschitz; the value of
     perfect news is 5/144 = 1/72 + 1/48 (computed from the full payoff of the buyer), so the
     buyer buys at the fee 1/100; at the fee 1/48 the value 5/144 buys while 1/72 alone would
     reject; the two distance economies give news the value zero;
  8. a further check of the example (not printed in the paper): the date-zero investment 7/10 is excluded by the dual combination with
     multipliers (16/15, 4/15), which proves x_1 <= 2/3 (and the corner x_1 = 1 is impossible);
  9. Section 33, "Separate maxima can conflict": the sum of the separate widths is 7/16,
     the largest weighted path distance (weights 1, 1/2, 1/4) is 3/8, found over the vertex
     pairs of the two simplices.

Run from the repository root:  python3 -I -B code/dynamic/announcement_example.py
"""
from fractions import Fraction as F

import sympy as sp

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


half = F(1, 2)
beta = F(2, 3)
g = F(1, 4)                      # F(v) = (v - 1/2)/4, reciprocal
Rdiag = [F(1, 2), F(3, 4)]       # R = diag(1/2, 3/4)
Bcol = [F(1, 2), F(1, 4)]        # each column of B
S = [F(-1), F(0)]                # historical subsidies


def dist(s):
    return min(abs(s - h) for h in S)


def matvec_R_power(k, v):
    return [Rdiag[j] ** k * v[j] for j in range(2)]


def continuation(instr, rfun, d, bscale=F(1), Bc=None):
    """sum_{k>=1} beta^k r(s_{d+k})' R^{k-1} B_i for a finite path (zero after)."""
    Bc = Bc or Bcol
    tot = F(0)
    for t in range(d + 1, len(instr)):
        k = t - d
        rv = rfun(instr[t])
        w = matvec_R_power(k - 1, [bscale * Bc[j] for j in range(2)])
        tot += beta ** k * sum(rv[j] * w[j] for j in range(2))
    return tot


def solve_path(instr, rfun, bfun, gg=g, bscale=F(1), Bc=None):
    """Two identical firms, c(x) = x. Returns the investment path (common value) and the stocks."""
    Bc = Bc or Bcol
    xs, zs = [], []
    z = [F(0), F(0)]
    for d, s in enumerate(instr):
        D = bfun(s) + continuation(instr, rfun, d, bscale, Bc)
        # symmetric interior solution of x - 1/2 = (D - 1/2) + gg (x - 1/2)
        x = half + (D - half) / (1 - gg)
        assert 0 < x < 1
        xs.append(x)
        zs.append(z)
        z = [Rdiag[j] * z[j] + bscale * Bc[j] * 2 * (x - half) for j in range(2)]
    return xs, zs


H = 30                                   # horizon long enough: all flows vanish after date 1
target = [F(0), F(1, 4)] + [F(0)] * (H - 2)
b_const = lambda s: half
r_sig = lambda sig: (lambda s: [sig * dist(s), sig * dist(s)])

paths = {sig: solve_path(target, r_sig(sig), b_const) for sig in (-1, 1)}
check("incentive change sigma/8 at date 0",
      all(continuation(target, r_sig(sig), 0) == F(sig, 8) for sig in (-1, 1)))
check("date-0 investments 1/3 and 2/3", paths[-1][0][0] == F(1, 3) and paths[1][0][0] == F(2, 3))
check("investment centred from date 1 on", all(paths[s][0][d] == half for s in (-1, 1) for d in range(1, H)))
gap_z1 = [paths[1][1][1][j] - paths[-1][1][1][j] for j in range(2)]
check("stock gap at date 1 is (1/3,1/6)", gap_z1 == [F(1, 3), F(1, 6)])
gap_ok = all([paths[1][1][d][j] - paths[-1][1][d][j] for j in range(2)]
             == [F(1, 3) * F(1, 2) ** (d - 1), F(1, 6) * F(3, 4) ** (d - 1)] for d in range(1, H))
check("stock gaps decay at rates 1/2 and 3/4", gap_ok)

# Optimality of the date-0 action against the full payoff (rival fixed; own later actions do
# not depend on stocks because the flow is linear in the stock).
X = sp.Symbol('X')
for sig in (-1, 1):
    xs, _ = paths[sig]
    rival = [sp.Rational(v.numerator, v.denominator) for v in xs]
    own = [X] + rival[1:]
    z = [sp.Integer(0), sp.Integer(0)]
    pay = 0
    for d in range(H):
        s = target[d]
        rv = [sp.Rational(sig) * sp.Rational(dist(s).numerator, dist(s).denominator)] * 2
        q = sp.Rational(1, 2) + sp.Rational(1, 4) * (rival[d] - sp.Rational(1, 2))
        pay += sp.Rational(2, 3) ** d * (rv[0] * z[0] + rv[1] * z[1] + own[d] * q - own[d] ** 2 / 2)
        z = [sp.Rational(Rdiag[j].numerator, Rdiag[j].denominator) * z[j]
             + sp.Rational(Bcol[j].numerator, Bcol[j].denominator) * ((own[d] - sp.Rational(1, 2)) + (rival[d] - sp.Rational(1, 2)))
             for j in range(2)]
    dp = sp.diff(pay, X)
    sol = sp.solve(sp.Eq(dp, 0), X)
    check(f"full-payoff best reply of firm 1 equals {xs[0]} (sigma={sig})",
          len(sol) == 1 and sol[0] == sp.Rational(xs[0].numerator, xs[0].denominator)
          and sp.diff(pay, X, 2) < 0)

# Trajectory-bound quantities for this instance (L_i = 0, ell_i = (1,1), linear modulus h/4).
delta = [dist(s) for s in target]
e = []
for d in range(H):
    tot = F(0)
    for k in range(1, H - d):
        w = matvec_R_power(k - 1, Bcol)
        tot += beta ** k * delta[d + k] * (w[0] + w[1])
    e.append(tot)
check("e_0 = 1/8 and e_d = 0 for d >= 1", e[0] == F(1, 8) and all(v == 0 for v in e[1:]))
# T_d(a)_i = min(1, 2 e_d + a_j/4); greatest fixed point for symmetric a: a = 2e/(1-1/4) if < 1
u = [min(F(1), 2 * ed / (1 - g)) for ed in e]
check("u_0 = 1/3 and u_d = 0 afterwards", u[0] == F(1, 3) and all(v == 0 for v in u[1:]))
check("u_d equals the investment gap of the two economies",
      all(paths[1][0][d] - paths[-1][0][d] == u[d] for d in range(H)))
V = [[F(0), F(0)]]
for d in range(H - 1):
    V.append([Rdiag[j] * V[-1][j] + Bcol[j] * 2 * u[d] for j in range(2)])
check("V_d equals the stock gap of the two economies",
      all([paths[1][1][d][j] - paths[-1][1][d][j] for j in range(2)] == V[d] for d in range(H)))
lam = F(1, 2)
wts = F(1, 4)
Bterm = [(1 - lam) * lam ** d * wts * (2 * u[d] + V[d][0] + V[d][1]) for d in range(H)]
check("bound at date zero = 1/12", Bterm[0] == F(1, 12))
check("bound through date one = 11/96", Bterm[0] + Bterm[1] == F(11, 96))
# infinite horizon in closed form: V_d = (1/3 (1/2)^{d-1}, 1/6 (3/4)^{d-1}), d >= 1
inf_tail = (1 - lam) * wts * (F(1, 3) * lam / (1 - lam * F(1, 2)) + F(1, 6) * lam / (1 - lam * F(3, 4)))
Binf = F(1, 12) + inf_tail
check("bound over the infinite path = 23/180 (closed form)", Binf == F(23, 180))
exact_tail = (1 - lam) * wts * (F(1, 3) * lam ** H * F(1, 2) ** (H - 1) / (1 - lam * F(1, 2))
                                + F(1, 6) * lam ** H * F(3, 4) ** (H - 1) / (1 - lam * F(3, 4)))
check("prefix sum through date H-1 plus exact geometric tail = 23/180",
      sum(Bterm) + exact_tail == F(23, 180))
omitted_bound = lam ** H * (2 * wts + wts * sum((1 / (1 - Rdiag[j])) * Bcol[j] * 2 for j in range(2)))
check("tail bound lambda^{T+1}(w'1 + v'V_max) dominates the omitted cost", exact_tail <= omitted_bound)
print("Figure 2 gaps by date (investment, capital, institutional capacity):")
for d in range(9):
    print("   ", d, u[d], V[d][0], V[d][1])
check("Figure 2: capital 1/6 and institutional capacity 1/8 at date 2", V[2] == [F(1, 6), F(1, 8)])

# Varying histories.
b_vary = lambda s: half + min(F(0), s + F(1, 4)) / 6
for sig in (-1, 1):
    xm1, _ = solve_path([F(-1)] * H, r_sig(sig), b_vary)
    x0, _ = solve_path([F(0)] * H, r_sig(sig), b_vary)
    qspot = b_vary(F(-1)) + g * (xm1[0] - half)
    check(f"varying b: -1 history x = q_spot = 1/3, zero history 1/2 (sigma={sig})",
          all(v == F(1, 3) for v in xm1) and qspot == F(1, 3) and all(v == half for v in x0))
    check(f"varying b: target predictions unchanged (sigma={sig})",
          solve_path(target, r_sig(sig), b_vary) == paths[sig])

# Separate mechanisms.
xs_ng, _ = solve_path(target, r_sig(1), b_const, gg=F(0))
xs_ng2, _ = solve_path(target, r_sig(-1), b_const, gg=F(0))
check("no strategic channel: initial gap 1/4", xs_ng[0] - xs_ng2[0] == F(1, 4))
Bc_noinst = [F(1, 2), F(0)]
a1, _ = solve_path(target, r_sig(1), b_const, Bc=Bc_noinst)
a2, _ = solve_path(target, r_sig(-1), b_const, Bc=Bc_noinst)
check("no institutional loading: initial gap 2/9", a1[0] - a2[0] == F(2, 9))
xh, _ = solve_path(target, r_sig(1), b_const, bscale=half)
check("B halved: x_0 = 7/12; full: 2/3", xh[0] == F(7, 12) and paths[1][0][0] == F(2, 3))
check("best responses contract (slope 1/4 < 1): unique equilibrium", g < 1)

# Off-target measurement.
check("return on a unit of stock at s = 1/8 reads +1/8 and -1/8",
      r_sig(1)(F(1, 8))[0] == F(1, 8) and r_sig(-1)(F(1, 8))[0] == F(-1, 8))


# Active learning. s_1 = +-1/4 equiprobable; firm 1 may buy perfect news at date 0.
def gfun(s):
    pts = [(F(-1), F(0)), (F(-1, 4), F(-1, 4)), (F(0), F(0)), (F(1, 4), F(1, 4))]
    if s <= pts[0][0]:
        return pts[0][1]
    if s >= pts[-1][0]:
        return pts[-1][1]
    for (a, fa), (b, fb) in zip(pts, pts[1:]):
        if a <= s <= b:
            return fa + (fb - fa) * (s - a) / (b - a)


third = lambda s: [gfun(s), gfun(s)]
check("third economy matches history: r(-1) = r(0) = 0", third(F(-1)) == [0, 0] and third(F(0)) == [0, 0])
slopes = [abs((F(fb) - F(fa)) / (b - a)) for (a, fa), (b, fb) in
          zip([(F(-1), 0), (F(-1, 4), F(-1, 4)), (F(0), 0)], [(F(-1, 4), F(-1, 4)), (F(0), 0), (F(1, 4), F(1, 4))])]
check("third economy is 1-Lipschitz in each coordinate", max(slopes) <= 1)


def date0_profile(Dvals):
    """Nash at date 0 for two firms, c = x, spillover slope g: x_i - 1/2 = (D_i - 1/2) + g (x_j - 1/2)."""
    d1, d2 = Dvals[0] - half, Dvals[1] - half
    y1 = (d1 + g * d2) / (1 - g * g)
    y2 = (d2 + g * d1) / (1 - g * g)
    return [half + y1, half + y2]


def buyer_total(Er1, x):
    """Firm 1's payoff from date 0 on, up to constants common to all branches.
    Er1 = expected r(s_1) given the information at date 0 (vector).
    Date 0: x q - x^2/2; date 1: beta * r(s_1)' z_1 (z_0 = 0); later flows are
    identical across branches (investment 1/2, r = 0)."""
    q = half + g * (x[1] - half)
    z1 = [Bcol[j] * ((x[0] - half) + (x[1] - half)) for j in range(2)]
    return x[0] * q - x[0] ** 2 / 2 + beta * (Er1[0] * z1[0] + Er1[1] * z1[1])


def news_value(rfun):
    vals = []
    for s1 in (F(1, 4), F(-1, 4)):
        rv = rfun(s1)
        D = [half + beta * (rv[0] * Bcol[0] + rv[1] * Bcol[1])] * 2
        x = date0_profile(D)
        vals.append(buyer_total(rv, x))
    buy = sum(vals) / 2
    Er = [(rfun(F(1, 4))[j] + rfun(F(-1, 4))[j]) / 2 for j in range(2)]
    D = [half + beta * (Er[0] * Bcol[0] + Er[1] * Bcol[1])] * 2
    skip = buyer_total(Er, date0_profile(D))
    return buy - skip


val = news_value(third)
check("value of perfect news in the third economy = 5/144", val == F(5, 144))
own = F(1, 4) * (F(1, 3)) ** 2 / 2     # p(1-p)(Q1-Q0)^2/(2m) with Q1-Q0 = 1/3
check("own part (1/6)^2/2 = 1/72 = p(1-p)(Q1-Q0)^2/(2m)", own == F(1, 72) == F(1, 6) ** 2 / 2)
check("rival's stock contribution (1/8)(1/6) = 1/48", val - own == F(1, 48))
check("buy at fee 1/100", val > F(1, 100))
check("fee 1/48: 5/144 buys, 1/72 alone would reject", val > F(1, 48) > own)
check("distance economies: news worthless, skip at any positive fee",
      all(news_value(r_sig(sig)) == 0 for sig in (-1, 1)))

# 7/10 at date 0: |Delta D_i| <= e = 1/8 and x_i - 1/2 <= e + g (x_j - 1/2) (interior).
eD = beta * F(1, 4) * (Bcol[0] + Bcol[1])
y = [1 / (1 - g * g), g / (1 - g * g)]
comb_coeff = [y[0] * 1 + y[1] * (-g), y[0] * (-g) + y[1] * 1]
bound = (y[0] + y[1]) * eD
check("dual multipliers (16/15, 4/15) give x_1 - 1/2 <= 1/6, i.e. x_1 <= 2/3",
      eD == F(1, 8) and comb_coeff == [1, 0] and y == [F(16, 15), F(4, 15)] and half + bound == F(2, 3))
check("corner x_1 = 1 impossible: max price 1/2 + 1/8 + 1/8 < 1 = c(1)", half + eD + g * half < 1)
check("7/10 excluded", F(7, 10) > F(2, 3))

# Section 33: cross-date restriction, weights 1, 1/2, 1/4, theta in (1/4) x simplex.
verts = [[F(1, 4) if i == j else F(0) for j in range(3)] for i in range(3)]
wv = [F(1), F(1, 2), F(1, 4)]
joint = max(sum(wv[k] * abs(a[k] - b[k]) for k in range(3)) for a in verts for b in verts)
check("separate maxima: sum of widths 7/16, largest weighted path distance 3/8",
      sum(w * F(1, 4) for w in wv) == F(7, 16) and joint == F(3, 8))

print("RESULT: PASS" if ok else "RESULT: FAIL")
