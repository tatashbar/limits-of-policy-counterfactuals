""""The Limits of Policy Counterfactuals", Theorem 3, upper bound: a test that does not
use the finite program of Theorem 1.

Random pairs of whole economies are generated that share one historical rule h (distance r
from the target t): the same historical actions z and prices Q, the same audited schedules,
but their own costs, unaudited schedules and direct returns (b_i(t) within L_i r of b_i(h)).
All functions are piecewise linear with rational knots and are checked to lie in the class.
For each economy z3 computes exactly the least and greatest equilibria at t (coordinatewise
minimum and maximum over all equilibria), and the program checks
      max over equilibrium pairs |x_i - x'_i| <= u_i(r, A)   for every i.
It also reports the largest ratio to u_i that was reached (the bound is attained by the
construction of Theorem 3, which is checked in another program).
"""
from fractions import Fraction as Fr
import random, itertools
import z3

random.seed(31)
ok = True
def check(name, cond):
    global ok
    if not cond:
        print("FAIL " + name)
    ok = ok and bool(cond)

def q2f(v):
    return Fr(v.as_fraction())

def rand_modulus():
    k = random.choice([1, 2, 2, 3])
    slopes = sorted((Fr(random.randint(1, 12), 8) for _ in range(k)), reverse=True)
    bps = sorted(set(Fr(random.randint(1, 15), 16) for _ in range(k - 1)))
    slopes = slopes[:len(bps) + 1]
    pieces, h0, w0 = [], Fr(0), Fr(0)
    for j, s in enumerate(slopes):
        pieces.append((w0 - s * h0, s))
        if j < len(bps):
            w0 = w0 + s * (bps[j] - h0); h0 = bps[j]
    return pieces

def om(pc, h):
    return min(a + b * h for a, b in pc)

def psi(ch, h):
    return om(ch["pc"], h) if ch["aud"] else 2 * om(ch["pc"], h / 2)

def pl_eval(kn, y):
    if y <= kn[0][0]:
        return kn[0][1]
    for (x1, y1), (x2, y2) in zip(kn, kn[1:]):
        if x1 <= y <= x2:
            return y1 + (y2 - y1) * (y - x1) / (x2 - x1)
    return kn[-1][1]

def z3_pl(kn, y):
    expr = z3.RealVal(kn[-1][1])
    for (x1, y1), (x2, y2) in reversed(list(zip(kn, kn[1:]))):
        lin = z3.RealVal(y1) + z3.RealVal((y2 - y1) / (x2 - x1)) * (y - z3.RealVal(x1))
        expr = z3.If(y <= z3.RealVal(x2), lin, expr)
    return z3.If(y <= z3.RealVal(kn[0][0]), z3.RealVal(kn[0][1]), expr)

def sched_ok(kn, pc):
    bp = sorted(set([Fr(0), Fr(1), Fr(1, 2)] + [x for x, _ in kn]))
    if pl_eval(kn, Fr(1, 2)) != 0:
        return False
    for y1, y2 in itertools.combinations(bp, 2):
        inc = pl_eval(kn, y2) - pl_eval(kn, y1)
        if inc < 0 or inc > om(pc, y2 - y1):
            return False
    return True

def rand_schedule(pc):
    kind = random.random()
    if kind < 0.25:      # one-sided extremal, possibly scaled
        sg = random.choice([1, -1]); lam = random.choice([Fr(1), Fr(1), Fr(random.randint(1, 8), 8)])
        hs = sorted(set([Fr(0), Fr(1, 2)] + [Fr(random.randint(1, 31), 64) for _ in range(6)]))
        kn = [(Fr(1, 2) + sg * h, sg * lam * om(pc, h)) for h in hs]
        kn += [(Fr(1, 2) - sg * h, Fr(0)) for h in hs]
        kn = sorted(set(kn))
        if sched_ok(kn, pc):
            return kn
    if kind < 0.45:      # centred extremal
        lam = random.choice([Fr(1), Fr(random.randint(1, 8), 8)])
        hs = sorted(set([Fr(0), Fr(1)] + [Fr(random.randint(1, 31), 32) for _ in range(6)]))
        kn = sorted(set([(Fr(1, 2) + h / 2, lam * om(pc, h) / 2) for h in hs] + [(Fr(1, 2) - h / 2, -lam * om(pc, h) / 2) for h in hs]))
        if sched_ok(kn, pc):
            return kn
    for _ in range(50):
        ys = sorted(set([Fr(1, 2)] + [Fr(random.randint(0, 32), 32) for _ in range(random.randint(1, 5))]))
        i0 = ys.index(Fr(1, 2))
        f = {Fr(1, 2): Fr(0)}
        for a, b in zip(ys[i0:], ys[i0 + 1:]):
            f[b] = f[a] + Fr(random.randint(0, 4), 4) * om(pc, b - a)
        for a, b in zip(reversed(ys[:i0 + 1]), reversed(ys[:i0])):
            f[b] = f[a] - Fr(random.randint(0, 4), 4) * om(pc, a - b)
        kn = sorted(f.items())
        if sched_ok(kn, pc):
            return kn
    return [(Fr(1, 2), Fr(0))]

def rand_cost(m, M, z=None, cz=None):
    """piecewise linear marginal cost on [0,1], c(0)=0, slopes in [m,M]; optionally through (z, cz)."""
    if z is not None and 0 < z < 1:
        s0 = cz / z
        kn = [(Fr(0), Fr(0)), (z, cz)]
        x = z
        while x < 1:
            nx = min(Fr(1), x + Fr(random.randint(1, 4), 8))
            kn.append((nx, kn[-1][1] + (m + (M - m) * Fr(random.randint(0, 4), 4)) * (nx - x)))
            x = nx
        assert m <= s0 <= M
        return kn
    kn = [(Fr(0), Fr(0))]
    x = Fr(0)
    while x < 1:
        nx = min(Fr(1), x + Fr(random.randint(1, 4), 8))
        kn.append((nx, kn[-1][1] + (m + (M - m) * Fr(random.randint(0, 4), 4)) * (nx - x)))
        x = nx
    return kn

def u_of(inst, r):
    n = inst["n"]
    opt = z3.Optimize()
    v = [z3.Real(f"v{i}") for i in range(n)]
    zs = []
    for i in range(n):
        opt.add(v[i] >= 0, v[i] <= 1)
    for k, ch in enumerate(inst["chans"]):
        ze = z3.Real(f"ze{k}"); zs.append((ch["own"], ze))
        ex = z3.Sum([z3.RealVal(ch["a"][j]) * v[j] for j in range(n)])
        opt.add(ze >= 0)
        for al, be in ch["pc"]:
            opt.add(ze <= z3.RealVal(al if ch["aud"] else 2 * al) + z3.RealVal(be) * ex)
    for i in range(n):
        opt.add(z3.RealVal(inst["m"][i]) * v[i] <= z3.RealVal(2 * inst["L"][i] * r) + z3.Sum([z for o, z in zs if o == i] + [z3.RealVal(0)]))
    opt.maximize(z3.Sum(v))
    assert opt.check() == z3.sat
    return [q2f(opt.model().eval(v[i], model_completion=True)) for i in range(n)]

def expo(ch, x):
    return sum(ch["a"][j] * x[j] for j in range(len(x)))

def eq_extremes(inst, econ, b):
    n = inst["n"]
    res = []
    for i in range(n):
        vals = []
        for sense in ("max", "min"):
            opt = z3.Optimize()
            x = [z3.Real(f"x{j}") for j in range(n)]
            for j in range(n):
                q = z3.RealVal(b[j]) + z3.Sum([z3_pl(econ["F"][k], z3.Sum([z3.RealVal(ch["a"][l]) * x[l] for l in range(n)]))
                                               for k, ch in enumerate(inst["chans"]) if ch["own"] == j] + [z3.RealVal(0)])
                d = z3_pl(econ["c"][j], x[j])
                opt.add(x[j] >= 0, x[j] <= 1, z3.Or(z3.And(x[j] == 0, q <= d), q == d, z3.And(x[j] == 1, q >= d)))
            (opt.maximize if sense == "max" else opt.minimize)(x[i])
            assert opt.check() == z3.sat
            vals.append(q2f(opt.model().eval(x[i], model_completion=True)))
        res.append(tuple(vals))
    return res

best_ratio = Fr(0)
count = 0
for it in range(120):
    n = random.choice([2, 2, 3])
    chans = []
    for i in range(n):
        for _ in range(random.choice([0, 1, 1, 2])):
            others = [j for j in range(n) if j != i]
            wts = [random.randint(0, 3) for _ in others]
            if sum(wts) == 0:
                wts[random.randrange(len(wts))] = 1
            a = [Fr(0)] * n
            for j, wj in zip(others, wts):
                a[j] = Fr(wj, sum(wts))
            chans.append(dict(own=i, a=a, pc=rand_modulus(), aud=random.random() < 0.4))
    if not chans:
        continue
    m = [random.choice([Fr(1), Fr(2)]) for _ in range(n)]
    M = [mi + random.choice([Fr(0), Fr(1), Fr(3)]) for mi in m]
    L = [Fr(random.randint(0, 4), 4) for _ in range(n)]
    r = random.choice([Fr(1, 16), Fr(1, 8), Fr(1, 4)])
    inst = dict(n=n, chans=chans, m=m, L=L)
    u = u_of(inst, r)
    # common history
    z = [random.choice([Fr(0), Fr(1), Fr(1, 2), Fr(random.randint(1, 15), 16)]) for _ in range(n)]
    e1 = dict(F=[rand_schedule(ch["pc"]) for ch in chans], c=[rand_cost(m[i], M[i]) for i in range(n)])
    Q = []
    for i in range(n):
        cz = pl_eval(e1["c"][i], z[i])
        if z[i] == 0:
            Q.append(-Fr(random.randint(0, 2), 8))
        elif z[i] == 1:
            Q.append(cz + Fr(random.randint(0, 2), 8))
        else:
            Q.append(cz)
    e2F = [e1["F"][k] if ch["aud"] else rand_schedule(ch["pc"]) for k, ch in enumerate(chans)]
    e2c = []
    for i in range(n):
        if 0 < z[i] < 1:
            e2c.append(rand_cost(m[i], M[i], z[i], Q[i]))
        else:
            c2 = rand_cost(m[i], M[i])
            if z[i] == 1 and pl_eval(c2, Fr(1)) > Q[i]:
                c2 = e1["c"][i]
            e2c.append(c2)
    e2 = dict(F=e2F, c=e2c)
    for e in (e1, e2):
        for k, ch in enumerate(chans):
            check("schedule in class", sched_ok(e["F"][k], ch["pc"]))
        for i in range(n):
            for (x1, d1), (x2, d2) in zip(e["c"][i], e["c"][i][1:]):
                check("cost secant", m[i] <= (d2 - d1) / (x2 - x1) <= M[i])
    # direct returns at h and t
    bh, bt = [], []
    for e in (e1, e2):
        b_h = [Q[i] - sum(pl_eval(e["F"][k], expo(ch, z)) for k, ch in enumerate(chans) if ch["own"] == i) for i in range(n)]
        b_t = [b_h[i] + random.choice([Fr(-1), Fr(1), Fr(random.randint(-4, 4), 4)]) * L[i] * r for i in range(n)]
        bh.append(b_h); bt.append(b_t)
        # history z must be an equilibrium with prices Q
        for i in range(n):
            cz = pl_eval(e["c"][i], z[i])
            check("history equilibrium", (z[i] == 0 and Q[i] <= cz) or (0 < z[i] < 1 and Q[i] == cz) or (z[i] == 1 and Q[i] >= cz))
    ex1 = eq_extremes(inst, e1, bt[0])
    ex2 = eq_extremes(inst, e2, bt[1])
    for i in range(n):
        spread = max(ex1[i][0] - ex2[i][1], ex2[i][0] - ex1[i][1])
        check(f"it {it}: spread {spread} <= u_{i} = {u[i]}", spread <= u[i])
        if u[i] > 0:
            best_ratio = max(best_ratio, spread / u[i])
    count += 1

print(f"{count} random pairs of economies checked; largest spread/u ratio reached: {best_ratio} = {float(best_ratio):.4f}")
print("RESULT: PASS" if ok else "RESULT: FAIL")
