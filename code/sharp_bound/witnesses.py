""""The Limits of Policy Counterfactuals", Sections 5 and 6: exact check of the two
constructions that attain the bound.

For random small games (polygonal concave moduli, random exposures, random audit set A):

  (a) Theorem 3, equations (8)-(9): for sigma = +1 and -1 build c_i = m_i x,
      b_i = m_i/2 + sigma L_i dist(p,H) and the schedules (8); check exactly that every
      schedule is in the class (nondecreasing, F(1/2) = 0, increments below the modulus on all
      pairs of breakpoints, which suffices for piecewise linear F and concave omega), that the
      audited schedules coincide, that 1/2 is an equilibrium at the historical rule with prices
      m_i/2, and that (1 + sigma v)/2 with v = u(dist(p,H),A) is an equilibrium at several
      unobserved rules p.
  (b) Theorem 4: for r > 0 and all L_i > 0 build the chord schedules with lambda_i, k_i and
      b_i = m_i/2 + tau k_i dist(p,H)/(2r); for tau in {-1,-1/2,0,1/3,1} check class membership,
      Lipschitz constant of b at most L_i, 0 <= lambda_i <= 1, lambda_i S_i + k_i = m_i u_i,
      equilibrium 1/2 at the history and (1 + tau u)/2 at the target, the contraction constant
      max_i lambda_i S_i/(m_i u_i) < 1, and (independently, with z3) that the equilibrium is
      unique at the target, at the historical rule and at a farther rule.
  (c) With r = 0 (target a limit point of the history) the line (1 + tau u)/2 is still an
      equilibrium for every tau (selection only).
"""
from fractions import Fraction as Fr
import random, itertools
import z3

random.seed(7)
ok = True
fails = 0
def check(name, cond):
    global ok, fails
    if not cond:
        fails += 1
        if fails < 30:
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
    return pieces, bps

def om(pc, h):
    return min(a + b * h for a, b in pc)

def psi(ch, h):
    pc = ch["pc"]
    return om(pc, h) if ch["aud"] else 2 * om(pc, h / 2)

def rand_instance(force_pos):
    n = random.choice([2, 2, 3, 3, 4])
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
            pc, bps = rand_modulus()
            chans.append(dict(own=i, a=a, pc=pc, bps=bps, aud=random.random() < 0.4))
    if not chans:
        return rand_instance(force_pos)
    m = [random.choice([Fr(1), Fr(2), Fr(3)]) for _ in range(n)]
    lo = 1 if force_pos else 0
    L = [Fr(random.randint(lo, 4), 4) for _ in range(n)]
    return dict(n=n, chans=chans, m=m, L=L)

def expo(ch, x):
    return sum(ch["a"][j] * x[j] for j in range(len(x)))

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
            if ch["aud"]:
                opt.add(ze <= z3.RealVal(al) + z3.RealVal(be) * ex)
            else:
                opt.add(ze <= z3.RealVal(2 * al) + z3.RealVal(be) * ex)
    for i in range(n):
        opt.add(z3.RealVal(inst["m"][i]) * v[i] <= z3.RealVal(2 * inst["L"][i] * r) + z3.Sum([z for o, z in zs if o == i] + [z3.RealVal(0)]))
    opt.maximize(z3.Sum(v))
    assert opt.check() == z3.sat
    u = [q2f(opt.model().eval(v[i], model_completion=True)) for i in range(n)]
    # exact fixed point check
    Tu = []
    for i in range(n):
        s = 2 * inst["L"][i] * r + sum(psi(ch, expo(ch, u)) for ch in inst["chans"] if ch["own"] == i)
        Tu.append(min(Fr(1), s / inst["m"][i]))
    check("u is a fixed point", Tu == u)
    return u

# piecewise linear schedule as sorted knot list with constant tails
def pl(kn):
    kn = sorted(set(kn))
    def F(y):
        if y <= kn[0][0]:
            return kn[0][1]
        for (x1, y1), (x2, y2) in zip(kn, kn[1:]):
            if x1 <= y <= x2:
                return y1 + (y2 - y1) * (y - x1) / (x2 - x1)
        return kn[-1][1]
    return F, kn

def in_class(F, kn, pc):
    bp = sorted(set([Fr(0), Fr(1), Fr(1, 2)] + [x for x, _ in kn if 0 <= x <= 1]))
    if F(Fr(1, 2)) != 0:
        return False
    for y1, y2 in itertools.combinations(bp, 2):
        inc = F(y2) - F(y1)
        if inc < 0 or inc > om(pc, y2 - y1):
            return False
    return True

def z3_pl(kn, y):
    # z3 expression of a piecewise linear function with constant tails
    expr = z3.RealVal(kn[-1][1])
    for (x1, y1), (x2, y2) in reversed(list(zip(kn, kn[1:]))):
        lin = z3.RealVal(y1) + z3.RealVal((y2 - y1) / (x2 - x1)) * (y - z3.RealVal(x1))
        expr = z3.If(y <= z3.RealVal(x2), lin, expr)
    return z3.If(y <= z3.RealVal(kn[0][0]), z3.RealVal(kn[0][1]), expr)

def equilibrium_unique(inst, scheds, b, xstar):
    n = inst["n"]
    S = z3.Solver()
    x = [z3.Real(f"x{i}") for i in range(n)]
    for i in range(n):
        q = z3.RealVal(b[i]) + z3.Sum([z3_pl(scheds[k][1], z3.Sum([z3.RealVal(ch["a"][j]) * x[j] for j in range(n)]))
                                       for k, ch in enumerate(inst["chans"]) if ch["own"] == i] + [z3.RealVal(0)])
        d = z3.RealVal(inst["m"][i]) * x[i]
        S.add(x[i] >= 0, x[i] <= 1, z3.Or(z3.And(x[i] == 0, q <= d), q == d, z3.And(x[i] == 1, q >= d)))
    S.add(z3.Or([x[i] != z3.RealVal(xstar[i]) for i in range(n)]))
    return S.check() == z3.unsat

def is_equilibrium(inst, scheds, b, x):
    n = inst["n"]
    for i in range(n):
        q = b[i] + sum(scheds[k][0](expo(ch, x)) for k, ch in enumerate(inst["chans"]) if ch["own"] == i)
        br = min(Fr(1), max(Fr(0), q / inst["m"][i]))
        if br != x[i]:
            return False
    return True

def omega_knots(ch):
    return [Fr(0)] + ch["bps"] + [Fr(1)]

# ------------- (a) Theorem 3 construction -------------
def thm2_schedules(inst, sigma):
    sc = []
    for ch in inst["chans"]:
        pc = ch["pc"]
        hs = omega_knots(ch)
        if ch["aud"]:
            # F(y) = 1/2 sgn(s) om(2|s|), s = y - 1/2; breakpoints at 1/2 +- h/2
            kn = [(Fr(1, 2) + hh / 2, om(pc, hh) / 2) for hh in hs] + [(Fr(1, 2) - hh / 2, -om(pc, hh) / 2) for hh in hs]
        else:
            if sigma == 1:
                kn = [(Fr(1, 2) + hh / 2, om(pc, hh / 2)) for hh in hs] + [(Fr(0), Fr(0))]
                kn += [(Fr(1, 2) + hh, om(pc, hh)) for hh in hs if hh <= Fr(1, 2)]
            else:
                kn = [(Fr(1, 2) - hh / 2, -om(pc, hh / 2)) for hh in hs] + [(Fr(1), Fr(0))]
                kn += [(Fr(1, 2) - hh, -om(pc, hh)) for hh in hs if hh <= Fr(1, 2)]
        kn = [(y, f) for y, f in kn if 0 <= y <= 1]
        sc.append(pl(kn))
    return sc

n_a = n_b = n_c = 0
for it in range(60):
    inst = random_inst = rand_instance(force_pos=False)
    n = inst["n"]
    # policy space: real line, H = {0}
    scs = {s: thm2_schedules(inst, s) for s in (1, -1)}
    for s in (1, -1):
        for k, ch in enumerate(inst["chans"]):
            check(f"(a) it {it}: schedule in class", in_class(*scs[s][k], ch["pc"]))
    for k, ch in enumerate(inst["chans"]):
        if ch["aud"]:
            check(f"(a) it {it}: audited schedules agree", scs[1][k][1] == scs[-1][k][1])
    for s in (1, -1):
        b0 = [mi / 2 for mi in inst["m"]]
        check(f"(a) it {it}: centred history is an equilibrium", is_equilibrium(inst, scs[s], b0, [Fr(1, 2)] * n))
        for p in (Fr(0), Fr(1, 16), Fr(1, 8), Fr(3, 8), Fr(1)):
            v = u_of(inst, p) if s == 1 else u_of(inst, p)
            b = [inst["m"][i] / 2 + s * inst["L"][i] * p for i in range(n)]
            x = [Fr(1, 2) + s * vi / 2 for vi in v]
            check(f"(a) it {it}: (1+sigma v)/2 equilibrium at p={p}", is_equilibrium(inst, scs[s], b, x))
    n_a += 1

# ------------- (b) Theorem 4 construction -------------
def thm3(inst, r, tau, u):
    n = inst["n"]
    lam, k, S = [], [], []
    for i in range(n):
        Si = sum(psi(ch, expo(ch, u)) for ch in inst["chans"] if ch["own"] == i)
        ki = min(2 * inst["L"][i] * r, inst["m"][i] * u[i])
        li = (inst["m"][i] * u[i] - ki) / Si if Si > 0 else Fr(0)
        lam.append(li); k.append(ki); S.append(Si)
    sc = []
    for ch in inst["chans"]:
        i = ch["own"]; d = expo(ch, u)
        if d == 0:
            sc.append(pl([(Fr(1, 2), Fr(0))])); continue
        slope = lam[i] * psi(ch, d) / d
        if ch["aud"]:
            kn = [(Fr(1, 2) - d / 2, -slope * d / 2), (Fr(1, 2), Fr(0)), (Fr(1, 2) + d / 2, slope * d / 2)]
        elif tau >= 0:
            kn = [(Fr(1, 2), Fr(0)), (Fr(1, 2) + d / 2, slope * d / 2)]
        else:
            kn = [(Fr(1, 2) - d / 2, -slope * d / 2), (Fr(1, 2), Fr(0))]
        sc.append(pl(kn))
    return lam, k, S, sc

for it in range(60):
    inst = rand_instance(force_pos=True)
    n = inst["n"]
    r = random.choice([Fr(1, 16), Fr(1, 8), Fr(1, 4)])
    u = u_of(inst, r)
    aud_ref = None
    for tau in (Fr(-1), Fr(-1, 2), Fr(0), Fr(1, 3), Fr(1)):
        lam, k, S, sc = thm3(inst, r, tau, u)
        for i in range(n):
            check(f"(b) it {it}: 0<=lambda<=1", 0 <= lam[i] <= 1)
            check(f"(b) it {it}: lambda S + k = m u", lam[i] * S[i] + k[i] == inst["m"][i] * u[i])
            check(f"(b) it {it}: b Lipschitz <= L", abs(tau) * k[i] / (2 * r) <= inst["L"][i])
            check(f"(b) it {it}: u_i > 0", u[i] > 0)
        for kk, ch in enumerate(inst["chans"]):
            check(f"(b) it {it}: chord schedule in class", in_class(*sc[kk], ch["pc"]))
        aud = [sc[kk][1] for kk, ch in enumerate(inst["chans"]) if ch["aud"]]
        if aud_ref is None:
            aud_ref = aud
        check(f"(b) it {it}: audited schedules equal across tau", aud == aud_ref)
        b = lambda p: [inst["m"][i] / 2 + tau * k[i] * abs(p) / (2 * r) for i in range(n)]
        x_t = [(1 + tau * ui) / 2 for ui in u]
        check(f"(b) it {it}: history equilibrium 1/2", is_equilibrium(inst, sc, b(Fr(0)), [Fr(1, 2)] * n))
        check(f"(b) it {it}: target equilibrium (1+tau u)/2", is_equilibrium(inst, sc, b(r), x_t))
        cst = max(lam[i] * S[i] / (inst["m"][i] * u[i]) for i in range(n))
        check(f"(b) it {it}: contraction constant {cst} < 1", cst < 1)
        if tau in (Fr(-1), Fr(1)):
            check(f"(b) it {it}: unique equilibrium at target", equilibrium_unique(inst, sc, b(r), x_t))
            check(f"(b) it {it}: unique equilibrium at history", equilibrium_unique(inst, sc, b(Fr(0)), [Fr(1, 2)] * n))
            # a farther rule: find its equilibrium by iteration of the contraction is not exact;
            # instead check uniqueness by z3 with an equilibrium found by z3 itself
            p = 3 * r
            Sv = z3.Solver(); xv = [z3.Real(f"y{i}") for i in range(n)]
            bb = b(p)
            for i in range(n):
                q = z3.RealVal(bb[i]) + z3.Sum([z3_pl(sc[kk][1], z3.Sum([z3.RealVal(ch["a"][j]) * xv[j] for j in range(n)]))
                                                for kk, ch in enumerate(inst["chans"]) if ch["own"] == i] + [z3.RealVal(0)])
                d = z3.RealVal(inst["m"][i]) * xv[i]
                Sv.add(xv[i] >= 0, xv[i] <= 1, z3.Or(z3.And(xv[i] == 0, q <= d), q == d, z3.And(xv[i] == 1, q >= d)))
            check(f"(b) it {it}: some equilibrium at a farther rule", Sv.check() == z3.sat)
            xs = [q2f(Sv.model().eval(xv[i], model_completion=True)) for i in range(n)]
            check(f"(b) it {it}: unique equilibrium at a farther rule", equilibrium_unique(inst, sc, bb, xs))
    # full bound attained: tau = +1 and -1 differ by exactly u
    n_b += 1

# ------------- (c) r = 0, line by selection -------------
for it in range(30):
    inst = rand_instance(force_pos=False)
    n = inst["n"]
    u = u_of(inst, Fr(0))
    for tau in (Fr(-1), Fr(-1, 3), Fr(0), Fr(1, 2), Fr(1)):
        lam, k, S, sc = thm3(inst, Fr(1), tau, u)    # r only enters k = min(2 L r, m u); recompute with r=0:
        lam, k = [], []
        for i in range(n):
            Si = sum(psi(ch, expo(ch, u)) for ch in inst["chans"] if ch["own"] == i)
            lam.append(inst["m"][i] * u[i] / Si if Si > 0 else Fr(0)); k.append(Fr(0))
            check(f"(c) it {it}: lambda <= 1 at r=0", lam[-1] <= 1)
        sc = []
        for ch in inst["chans"]:
            i = ch["own"]; d = expo(ch, u)
            if d == 0:
                sc.append(pl([(Fr(1, 2), Fr(0))])); continue
            slope = lam[i] * psi(ch, d) / d
            if ch["aud"]:
                kn = [(Fr(1, 2) - d / 2, -slope * d / 2), (Fr(1, 2), Fr(0)), (Fr(1, 2) + d / 2, slope * d / 2)]
            elif tau >= 0:
                kn = [(Fr(1, 2), Fr(0)), (Fr(1, 2) + d / 2, slope * d / 2)]
            else:
                kn = [(Fr(1, 2) - d / 2, -slope * d / 2), (Fr(1, 2), Fr(0))]
            sc.append(pl(kn))
        for kk, ch in enumerate(inst["chans"]):
            check(f"(c) it {it}: schedule in class", in_class(*sc[kk], ch["pc"]))
        b = [mi / 2 for mi in inst["m"]]
        check(f"(c) it {it}: history 1/2 equilibrium", is_equilibrium(inst, sc, b, [Fr(1, 2)] * n))
        check(f"(c) it {it}: (1+tau u)/2 equilibrium", is_equilibrium(inst, sc, b, [(1 + tau * ui) / 2 for ui in u]))
    n_c += 1

print(f"(a) Theorem 3 construction: {n_a} instances; (b) Theorem 4: {n_b} instances x 5 values of tau; (c) r=0 line: {n_c} instances")
print(f"failures: {fails}")
print("RESULT: PASS" if ok else "RESULT: FAIL")
