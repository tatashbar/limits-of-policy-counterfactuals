"""The 13-date linear program with 420 variables (floating point).

The announcement example (Section 23, "A subsidy announcement") as a linear program over a whole
path, as described in its paragraph "Thirteen dates". Subclass: two firms, known costs c(x) = x, known
spillover slope 1/4, known R = diag(1/2, 3/4), columns of B equal to (1/2, 1/4), beta = 2/3,
a career of 13 dates (0..12). Unknown direct returns b_i and stock returns r_i at the three
instruments {-1, 0, 1/4}, |values| <= 2, Lipschitz constants L = 0 (b) and ell = (1, 1) (r).
Interior actions in [0.001, 0.999]; no news. Histories: constant 0 and constant -1, with
x = q_spot = 1/2 and zero stocks. Target: 0 at date 0, 1/4 at date 1, 0 afterwards.
Variables: 3 sites x 2 firms x 3 return values = 18; per rule x (13 x 2), z (13 x 2),
q (13 x 2), P (14 x 2 x 2) = 134; in all 18 + 3 x 134 = 420.
Checks (floating point, scipy HiGHS): the maximum minus the minimum of target welfare (weights
(1 - lambda) lambda^d / 4 on all four coordinates, lambda = 1/2) equals the exact bound
B_12 = 35123252225/274877906944 of the trajectory bound to 1e-9; the two optimal date-0
investments are 1/3 and 2/3; a date-0 investment of 7/10 is infeasible and 2/3 is feasible.
Needs numpy and scipy.

Run from the repository root:  python3 -I -B code/dynamic/path_program.py
"""
from fractions import Fraction as Fr
import numpy as np
from scipy.optimize import linprog

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


T, n, k = 13, 2, 2
beta, g, lam = 2 / 3, 1 / 4, 1 / 2
R = np.diag([1 / 2, 3 / 4])
B = np.array([[1 / 2, 1 / 2], [1 / 4, 1 / 4]])
sites = [-1.0, 0.0, 0.25]
rules = {"old0": [0.0] * T, "old1": [-1.0] * T, "target": [0.0, 0.25] + [0.0] * (T - 2)}
lips = [0.0, 1.0, 1.0]            # b, r_1, r_2

nv = 0
bounds = []


def alloc(shape, bd):
    global nv
    size = int(np.prod(shape))
    idx = np.arange(nv, nv + size).reshape(shape)
    nv += size
    bounds.extend([bd] * size)
    return idx


fvar = alloc((len(sites), n, 1 + k), (-2, 2))
var = {}
for name in rules:
    var[name] = dict(x=alloc((T, n), (0.001, 0.999)), z=alloc((T, k), (None, None)),
                     q=alloc((T, n), (None, None)), P=alloc((T + 1, n, k), (None, None)))
check("number of variables is 420", nv == 420)

Aeq, beq, Aub, bub = [], [], [], []


def row(terms):
    r = np.zeros(nv)
    for j, w in terms:
        r[j] += w
    return r


for a in range(len(sites)):
    for b2 in range(len(sites)):
        if a < b2:
            for i in range(n):
                for c in range(1 + k):
                    dd = lips[c] * abs(sites[a] - sites[b2])
                    Aub.append(row([(fvar[a, i, c], 1), (fvar[b2, i, c], -1)])); bub.append(dd)
                    Aub.append(row([(fvar[a, i, c], -1), (fvar[b2, i, c], 1)])); bub.append(dd)
for name, seq in rules.items():
    V = var[name]
    for i in range(n):
        for c in range(k):
            Aeq.append(row([(V["P"][T, i, c], 1)])); beq.append(0.0)
    for c in range(k):
        Aeq.append(row([(V["z"][0, c], 1)])); beq.append(0.0)
    for t, s in enumerate(seq):
        si = sites.index(s)
        for i in range(n):
            j = 1 - i
            for c in range(k):
                # P_t = r(s_t) + beta R^T P_{t+1}
                Aeq.append(row([(V["P"][t, i, c], 1), (fvar[si, i, 1 + c], -1)] +
                               [(V["P"][t + 1, i, l], -beta * R[l, c]) for l in range(k)])); beq.append(0.0)
            # spot price q = b + g (x_j - 1/2)
            Aeq.append(row([(V["q"][t, i], 1), (fvar[si, i, 0], -1), (V["x"][t, j], -g)])); beq.append(-g / 2)
            # interior first-order condition: c(x) = x = q + beta B_i^T P_{t+1}
            Aeq.append(row([(V["x"][t, i], 1), (V["q"][t, i], -1)] +
                           [(V["P"][t + 1, i, c], -beta * B[c, i]) for c in range(k)])); beq.append(0.0)
        if t + 1 < T:
            for c in range(k):
                Aeq.append(row([(V["z"][t + 1, c], 1)] + [(V["z"][t, l], -R[c, l]) for l in range(k)] +
                               [(V["x"][t, i], -B[c, i]) for i in range(n)])); beq.append(-0.5 * B[c].sum())
    if name != "target":
        for t in range(T):
            for i in range(n):
                Aeq.append(row([(V["x"][t, i], 1)])); beq.append(0.5)
                Aeq.append(row([(V["q"][t, i], 1)])); beq.append(0.5)
            for c in range(k):
                Aeq.append(row([(V["z"][t, c], 1)])); beq.append(0.0)

obj = np.zeros(nv)
for t in range(T):
    for j in list(var["target"]["x"][t]) + list(var["target"]["z"][t]):
        obj[j] += (1 - lam) * lam ** t / 4


def solve(c, extra_eq=None):
    A, b_ = list(Aeq), list(beq)
    if extra_eq:
        A.append(extra_eq[0]); b_.append(extra_eq[1])
    res = linprog(c, A_ub=np.array(Aub), b_ub=np.array(bub), A_eq=np.array(A), b_eq=np.array(b_),
                  bounds=bounds, method="highs")
    return res


hi = solve(-obj)
lo = solve(obj)
check("both programs solved", hi.status == 0 and lo.status == 0)
width = -hi.fun - lo.fun
# exact B_12 of the trajectory bound for this instance
Bexact = Fr(1, 12) + sum(Fr(1, 2) * Fr(1, 2) ** d * Fr(1, 4) * (Fr(1, 3) * Fr(1, 2) ** (d - 1) + Fr(1, 6) * Fr(3, 4) ** (d - 1))
                         for d in range(1, T))
print("   LP width", repr(width), " exact B_12", Bexact, float(Bexact))
check("LP width equals the exact B_12 to 1e-9", abs(width - float(Bexact)) < 1e-9)
xs = sorted([hi.x[var["target"]["x"][0, 0]], lo.x[var["target"]["x"][0, 0]]])
check("optimal date-0 investments 1/3 and 2/3", abs(xs[0] - 1 / 3) < 1e-9 and abs(xs[1] - 2 / 3) < 1e-9)
inf = solve(np.zeros(nv), (row([(var["target"]["x"][0, 0], 1)]), 0.7))
check("x_1(0) = 7/10 is infeasible", inf.status == 2)
ok_feas = solve(np.zeros(nv), (row([(var["target"]["x"][0, 0], 1)]), 2 / 3)).status == 0
check("x_1(0) = 2/3 is feasible", ok_feas)
print("RESULT: PASS" if ok else "RESULT: FAIL")
