""""The Limits of Policy Counterfactuals", Theorems 1 and 3: exact test of the
sharp disagreement bound on random small games.

For each random instance (n = 2 or 3 players, polygonal concave moduli, random exposure
vectors, random audit set A, random m_i <= M_i, L_i, distance r) we:

  1. compute u = u(r, A), the greatest fixed point of T_{r,A} of equation (6), exactly,
     with the single linear program of Section 5 (z3 Optimize over the rationals), and check
     T(u) = u exactly in rational arithmetic;
  2. encode two economies that share one or two historical rows (actions and prices free,
     i.e. the outer supremum over datasets D(H,A)) with the finite program of Theorem 1
     (cost knots with secant bounds, channel knots with the modulus on all pairs, pooled knots
     for audited channels, the three equilibrium branches (4)), and maximise
     x_i(t) - x'_i(t) for each i and w'(x(t) - x'(t)) for a random weight w, exactly;
  3. check that each maximum equals u_i, resp. w'u (Theorem 3: upper bound and attainment);
  4. rebuild from the optimal solution the two whole economies as in the sufficiency proof of
     Theorem 1 (linear cost interpolation with slope m_i beyond the last knot, linear schedule
     interpolation with constant tails, McShane extension (5) of b), check exactly that they
     belong to the class (secant bounds, monotone schedules obeying the modulus on all pairs
     of breakpoints, Lipschitz b, F_e(1/2) = 0), that the audited schedules coincide, and that
     the rows are equilibria (Theorem 1, sufficiency).

With two historical rows the expected maximum is u at the nearest distance.
Instances with r = 0 keep the target as a separate row at distance 0 from the history; they
stand for an unobserved target that is a limit point of an infinite history (b_i is then the
same at the target, but the selection may differ).
"""
from fractions import Fraction as Fr
import random, itertools
import z3

random.seed(20261218)
ok = True
def check(name, cond):
    global ok
    if not cond:
        print("FAIL " + name)
    ok = ok and bool(cond)

def q2f(v):
    v = v.as_fraction() if hasattr(v, "as_fraction") else v
    return Fr(v)

# ---------- moduli ----------
def rand_modulus():
    k = random.choice([1, 1, 2, 3])
    slopes = sorted((Fr(random.randint(0, 12), 8) for _ in range(k)), reverse=True)
    if slopes[0] == 0:
        slopes[0] = Fr(1, 2)
    bps = sorted(set(Fr(random.randint(1, 15), 16) for _ in range(k - 1)))
    slopes = slopes[:len(bps) + 1]
    # pieces: affine functions alpha + beta h, omega = min of pieces (concave, omega(0)=0)
    pieces, h0, w0 = [], Fr(0), Fr(0)
    for j, s in enumerate(slopes):
        pieces.append((w0 - s * h0, s))
        if j < len(bps):
            w0 = w0 + s * (bps[j] - h0); h0 = bps[j]
    return pieces

def om_eval(pieces, h):
    return min(a + b * h for a, b in pieces)

def psi_pieces(pieces, audited):
    if audited:
        return pieces
    return [(2 * a, b) for a, b in pieces]        # 2*omega(h/2) = min 2a + b h

# ---------- instance ----------
def rand_instance():
    n = random.choice([2, 2, 3])
    chans = []    # (owner, exposure vector, pieces, audited)
    for i in range(n):
        for _ in range(random.choice([0, 1, 1, 2])):
            others = [j for j in range(n) if j != i]
            wts = [random.randint(0, 3) for _ in others]
            if sum(wts) == 0:
                wts[random.randrange(len(wts))] = 1
            a = [Fr(0)] * n
            for j, wj in zip(others, wts):
                a[j] = Fr(wj, sum(wts))
            chans.append((i, a, rand_modulus(), random.random() < 0.4))
    if not chans:
        return rand_instance()
    m = [random.choice([Fr(1), Fr(2), Fr(2), Fr(4)]) for _ in range(n)]
    M = [mi + random.choice([Fr(0), Fr(1, 2), Fr(2)]) for mi in m]
    L = [random.choice([Fr(0), Fr(1, 4), Fr(1, 2), Fr(1), Fr(2)]) for _ in range(n)]
    r = random.choice([Fr(0), Fr(1, 16), Fr(1, 8), Fr(1, 4)])
    return dict(n=n, chans=chans, m=m, M=M, L=L, r=r)

def T_exact(inst, r, v):
    n = inst["n"]
    out = []
    for i in range(n):
        s = 2 * inst["L"][i] * r
        for (o, a, pc, aud) in inst["chans"]:
            if o == i:
                s += om_eval(psi_pieces(pc, aud), sum(a[j] * v[j] for j in range(n)))
        out.append(min(Fr(1), s / inst["m"][i]))
    return out

def u_lp(inst, r):
    n = inst["n"]
    opt = z3.Optimize()
    v = [z3.Real(f"v{i}") for i in range(n)]
    zs = []
    for i in range(n):
        opt.add(v[i] >= 0, v[i] <= 1)
    for k, (o, a, pc, aud) in enumerate(inst["chans"]):
        ze = z3.Real(f"ze{k}"); zs.append((o, ze))
        ex = z3.Sum([z3.RealVal(a[j]) * v[j] for j in range(n)])
        opt.add(ze >= 0)
        for (al, be) in psi_pieces(pc, aud):
            opt.add(ze <= z3.RealVal(al) + z3.RealVal(be) * ex)
    for i in range(n):
        rhs = z3.RealVal(2 * inst["L"][i] * r) + z3.Sum([ze for (o, ze) in zs if o == i] + [z3.RealVal(0)])
        opt.add(z3.RealVal(inst["m"][i]) * v[i] <= rhs)
    opt.maximize(z3.Sum(v))
    assert opt.check() == z3.sat
    mdl = opt.model()
    return [q2f(mdl.eval(v[i], model_completion=True)) for i in range(n)]

# ---------- two-economy program of Theorem 1 ----------
def pair_program(inst, hist):
    """hist: list of (position of historical rule on the real line); target at 0."""
    n, chans = inst["n"], inst["chans"]
    m, M, L = inst["m"], inst["M"], inst["L"]
    S = z3.Solver()
    rows = ["t"] + [f"h{k}" for k in range(len(hist))]
    pos = {"t": Fr(0)}
    for k, hp in enumerate(hist):
        pos[f"h{k}"] = hp
    V = {}
    # common historical actions and prices
    for k in range(len(hist)):
        for i in range(n):
            V["z", k, i] = z3.Real(f"z_{k}_{i}")
            V["Q", k, i] = z3.Real(f"Q_{k}_{i}")
    def act(E, row, i):
        return V["z", int(row[1:]), i] if row != "t" else V["x", E, i]
    def price(E, row, i):
        return V["Q", int(row[1:]), i] if row != "t" else V["qt", E, i]
    for E in (0, 1):
        for i in range(n):
            V["x", E, i] = z3.Real(f"x_{E}_{i}")
            V["qt", E, i] = z3.Real(f"qt_{E}_{i}")
            for row in rows:
                V["b", E, row, i] = z3.Real(f"b_{E}_{row}_{i}")
                V["d", E, row, i] = z3.Real(f"d_{E}_{row}_{i}")
        for k in range(len(chans)):
            for row in rows:
                V["f", E, row, k] = z3.Real(f"f_{E}_{row}_{k}")
    def expo(E, row, k):
        a = chans[k][1]
        return z3.Sum([z3.RealVal(a[j]) * act(E, row, j) for j in range(n)])
    for E in (0, 1):
        for i in range(n):
            for row in rows:
                x, q, d = act(E, row, i), price(E, row, i), V["d", E, row, i]
                S.add(x >= 0, x <= 1)
                S.add(q == V["b", E, row, i] + z3.Sum([V["f", E, row, k] for k in range(len(chans)) if chans[k][0] == i] + [z3.RealVal(0)]))
                S.add(z3.Or(z3.And(x == 0, q <= d), z3.And(q == d), z3.And(x == 1, q >= d)))
            for r1, r2 in itertools.combinations(rows, 2):
                S.add(z3.Abs(V["b", E, r1, i] - V["b", E, r2, i]) <= z3.RealVal(L[i] * abs(pos[r1] - pos[r2])))
            # cost knots incl (0,0)
            knots = [(z3.RealVal(0), z3.RealVal(0))] + [(act(E, row, i), V["d", E, row, i]) for row in rows]
            for (u1, d1), (u2, d2) in itertools.combinations(knots, 2):
                for (ua, da), (ub, db) in (((u1, d1), (u2, d2)), ((u2, d2), (u1, d1))):
                    S.add(z3.Implies(ua <= ub, z3.And(z3.RealVal(m[i]) * (ub - ua) <= db - da, db - da <= z3.RealVal(M[i]) * (ub - ua))))
    # channel knots; audited channels pool both economies
    for k, (o, a, pc, aud) in enumerate(chans):
        groups = [[0, 1]] if aud else [[0], [1]]
        for g in groups:
            knots = [(z3.RealVal(Fr(1, 2)), z3.RealVal(0))]
            for E in g:
                knots += [(expo(E, row, k), V["f", E, row, k]) for row in rows]
            for (y1, f1), (y2, f2) in itertools.combinations(knots, 2):
                for (ya, fa), (yb, fb) in (((y1, f1), (y2, f2)), ((y2, f2), (y1, f1))):
                    cons = [fb - fa >= 0] + [fb - fa <= z3.RealVal(al) + z3.RealVal(be) * (yb - ya) for al, be in pc]
                    S.add(z3.Implies(ya <= yb, z3.And(cons)))
    return S, V, rows, pos

def maximise(S, obj):
    opt = z3.Optimize()
    opt.add(S.assertions())
    h = opt.maximize(obj)
    assert opt.check() == z3.sat
    return q2f(opt.model().eval(obj, model_completion=True)), opt.model()

# ---------- rebuild whole economies (Theorem 1 sufficiency) and check them ----------
def interp(knots, x, tail_slope=None):
    """knots sorted by x, distinct x. tail_slope None -> constant tails."""
    if x <= knots[0][0]:
        return knots[0][1] if tail_slope is None else knots[0][1] - tail_slope * (knots[0][0] - x)
    for (x1, y1), (x2, y2) in zip(knots, knots[1:]):
        if x1 <= x <= x2:
            return y1 + (y2 - y1) * (x - x1) / (x2 - x1)
    return knots[-1][1] if tail_slope is None else knots[-1][1] + tail_slope * (x - knots[-1][0])

def dedup(kn):
    out = {}
    for x, y in kn:
        if x in out and out[x] != y:
            return None
        out[x] = y
    return sorted(out.items())

def verify_witness(inst, V, mdl, rows, pos):
    n, chans, m, M, L = inst["n"], inst["chans"], inst["m"], inst["M"], inst["L"]
    ev = lambda e: q2f(mdl.eval(e, model_completion=True))
    good = True
    acts = {}
    for E in (0, 1):
        for row in rows:
            acts[E, row] = [ev(V["z", int(row[1:]), i]) if row != "t" else ev(V["x", E, i]) for i in range(n)]
    prices = {}
    for E in (0, 1):
        for row in rows:
            prices[E, row] = [ev(V["Q", int(row[1:]), i]) if row != "t" else ev(V["qt", E, i]) for i in range(n)]
    sched = {}
    for k, (o, a, pc, aud) in enumerate(chans):
        for E in (0, 1):
            src = (0, 1) if aud else (E,)
            kn = [(Fr(1, 2), Fr(0))]
            for E2 in src:
                for row in rows:
                    kn.append((sum(a[j] * acts[E2, row][j] for j in range(n)), ev(V["f", E2, row, k])))
            kn = dedup(kn)
            if kn is None:
                return False
            sched[E, k] = kn
            # class check: monotone and modulus on all pairs of breakpoints (incl. ends 0 and 1)
            bp = sorted(set([Fr(0), Fr(1)] + [x for x, _ in kn]))
            F = lambda y, kn=kn: interp(kn, y)
            for y1, y2 in itertools.combinations(bp, 2):
                inc = F(y2) - F(y1)
                if inc < 0 or inc > om_eval(pc, y2 - y1):
                    good = False
            if F(Fr(1, 2)) != 0:
                good = False
        if aud and sched[0, k] != sched[1, k]:
            good = False
    for E in (0, 1):
        # costs
        cost = []
        for i in range(n):
            kn = dedup([(Fr(0), Fr(0))] + [(acts[E, row][i], ev(V["d", E, row, i])) for row in rows])
            if kn is None:
                return False
            for (x1, d1), (x2, d2) in zip(kn, kn[1:]):
                s = (d2 - d1) / (x2 - x1)
                if not (m[i] <= s <= M[i]):
                    good = False
            cost.append(kn)
        # b by McShane extension (5); check it interpolates
        bs = {row: [ev(V["b", E, row, i]) for i in range(n)] for row in rows}
        def bext(p, i):
            return min(bs[row][i] + L[i] * abs(p - pos[row]) for row in rows)
        for row in rows:
            for i in range(n):
                if bext(pos[row], i) != bs[row][i]:
                    good = False
        # equilibrium at each row: x_i = clipped inverse of c_i at the price
        for row in rows:
            x = acts[E, row]
            for i in range(n):
                q = bext(pos[row], i) + sum(interp(sched[E, k], sum(chans[k][1][j] * x[j] for j in range(n)))
                                            for k in range(len(chans)) if chans[k][0] == i)
                if q != prices[E, row][i]:
                    good = False
                c = lambda xx, kn=cost[i], mi=m[i]: interp(kn, xx, tail_slope=mi)
                cx = c(x[i])
                br_ok = (x[i] == 0 and q <= cx) or (0 < x[i] < 1 and q == cx) or (x[i] == 1 and q >= cx)
                if not br_ok:
                    good = False
    return good

# ---------- main loop ----------
N_INST = 80
n_checked = 0
n_interior = 0
for it in range(N_INST):
    inst = rand_instance()
    r = inst["r"]
    u = u_lp(inst, r)
    check(f"instance {it}: u is a fixed point of T", T_exact(inst, r, u) == u)
    # one history at distance r, or two histories at r and a larger distance
    if it % 3 == 2:
        hist = [r, random.choice([-1, 1]) * (r + Fr(random.randint(1, 4), 8))]
    else:
        hist = [r]
    S, V, rows, pos = pair_program(inst, hist)
    n = inst["n"]
    for i in range(n):
        val, mdl = maximise(S, V["x", 0, i] - V["x", 1, i])
        check(f"instance {it}: max x_{i}-x'_{i} = {val} equals u_{i} = {u[i]}", val == u[i])
        check(f"instance {it}: rebuilt economies valid (coordinate {i})", verify_witness(inst, V, mdl, rows, pos))
    w = [Fr(random.randint(1, 4)) for _ in range(n)]
    w = [wi / sum(w) for wi in w]
    obj = z3.Sum([z3.RealVal(w[i]) * (V["x", 0, i] - V["x", 1, i]) for i in range(n)])
    val, mdl = maximise(S, obj)
    wu = sum(wi * ui for wi, ui in zip(w, u))
    check(f"instance {it}: max w'(x-x') = {val} equals w'u = {wu}", val == wu)
    check(f"instance {it}: rebuilt economies valid (weighted)", verify_witness(inst, V, mdl, rows, pos))
    n_checked += 1
    n_interior += all(0 < x < 1 for x in u)
    print(f"instance {it}: n={n}, channels={len(inst['chans'])}, audited={sum(c[3] for c in inst['chans'])}, "
          f"histories={len(hist)}, r={r}, u={[str(x) for x in u]}, w'u={wu}: "
          f"{'ok' if ok else 'FAIL so far'}")

print(f"{n_checked} instances checked, {n_interior} with every u_i strictly between 0 and 1")
print("RESULT: PASS" if ok else "RESULT: FAIL")
