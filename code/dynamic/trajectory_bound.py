"""The sharp bound for an entire trajectory: exact random tests.

Theorem 17 of the paper: Sections 19 ("A sharp bound for an entire trajectory") and 20 ("Proof of the trajectory bound").
Deterministic policy paths, two firms with reciprocal channels, two stocks, a finite career of
N = 5 dates. The historical instruments S = {p_0, ..., p_{N-1}} form the projection rule; the
target instruments are s_d = p_d +- delta_d (so the nearest point of S is p_d).
For each random class (m, M, L, ell, moduli min(kappa h, cap), measured or unmeasured channels,
Rbar, Bbar, beta), in exact rational arithmetic:
 1. e_id, the greatest fixed point u_d of T_d (exact, by composition of piecewise-linear maps;
    also checked against floating-point iteration from one), the stock bounds V_d and the
    bound B_T.
 2. Attainment (30 classes): the two economies of the proof (centred history) are verified
    exactly: the spillover schedules obey the modulus, the history is an equilibrium with
    x = 1/2 and zero stocks, the target profiles (1 + sigma u_d)/2 are equilibria, the stock
    gap is V_d and the welfare gap is B_T.
 3. Upper bound (200 random pairs): pairs of economies of the class that share the historical
    actions and stocks (random piecewise-linear costs and spillovers, random returns within
    the Lipschitz bounds, random transitions below the bounds, extreme choices favoured), with
    exact target equilibria (least or greatest at random):
    |x^A_d - x^B_d| <= u_d, |z^A_d - z^B_d| <= V_d, welfare gap <= B_T.
 4. Radius: the midrange forecast is within B_T/2 of both economies of each pair.
 5. Two hypotheses the proof uses, each shown to matter by an exact example: the historical
    stocks must be recorded (otherwise historical stocks differ by 1/16 and target stocks by 13/200,
    against V_2 = 1/200), and one
    historical rule must project the whole target path ("separate nearest dates are
    insufficient": with recorded spot prices, transition laws R = 0 and R = 1/2 and the
    historical constant instruments 0 and 1, every target instrument of the path
    (0, 1, 0, 0, ...) lies in S, yet date-zero investment is 1 in one economy and 7/8 in
    the other).

Run from the repository root:  python3 -I -B code/dynamic/trajectory_bound.py
"""
from fractions import Fraction as F
import random

random.seed(10)
ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


def rnd(lo, hi, den=12):
    return F(random.randint(int(F(lo) * den), int(F(hi) * den)), den)


# ---------- exact piecewise-linear functions on an interval ----------
class PL:
    def __init__(self, knots):
        ks = sorted(set(knots))
        self.k = ks           # list of (t, value), t increasing

    def __call__(self, t):
        k = self.k
        if t <= k[0][0]:
            return k[0][1]
        if t >= k[-1][0]:
            return k[-1][1]
        for (a, fa), (b, fb) in zip(k, k[1:]):
            if a <= t <= b:
                return fa + (fb - fa) * (t - a) / (b - a)

    def preimages(self, level):
        out = []
        for (a, fa), (b, fb) in zip(self.k, self.k[1:]):
            if fa == fb:
                if fa == level:
                    out += [a, b]
            elif min(fa, fb) <= level <= max(fa, fb):
                out.append(a + (level - fa) * (b - a) / (fb - fa))
        return out


def compose(g_knots_t, f, lo=F(0), hi=F(1)):
    """PL representation of g(f(t)) on [lo, hi]; g given by knot abscissae and as a callable."""
    g, gk = g_knots_t
    pts = {lo, hi} | {t for t, _ in f.k if lo <= t <= hi}
    for tau in gk:
        pts |= {t for t in f.preimages(tau) if lo <= t <= hi}
    pts = sorted(pts)
    return PL([(t, g(f(t))) for t in pts])


def fixed_points(phi):
    fps = set()
    for (a, fa), (b, fb) in zip(phi.k, phi.k[1:]):
        if fa == a:
            fps.add(a)
        if fb == b:
            fps.add(b)
        sl = (fb - fa) / (b - a)
        if sl != 1:
            t = (fa - sl * a) / (1 - sl)
            if a <= t <= b and phi(t) == t:
                fps.add(t)
    return sorted(fps)


def clipfun(lo, hi):
    return (lambda v: min(hi, max(lo, v)), [lo, hi])


# ---------- the class and the bound ----------
def matvec(A, v):
    return [sum(A[i][t] * v[t] for t in range(len(v))) for i in range(len(A))]


def matpow_vec(R, k, v):
    for _ in range(k):
        v = matvec(R, v)
    return v


def col(B, i):
    return [B[r][i] for r in range(len(B))]


def random_class():
    N, n, k = 5, 2, 2
    C = dict(N=N, n=n, k=k)
    C['beta'] = rnd(F(1, 3), F(5, 6))
    C['m'] = [rnd(F(1, 2), 2) for _ in range(n)]
    C['M'] = [mi + rnd(0, 1) for mi in C['m']]
    C['L'] = [rnd(F(1, 2), 2) for _ in range(n)]
    C['ell'] = [[rnd(F(1, 4), 1) for _ in range(k)] for _ in range(n)]
    C['kappa'] = [rnd(0, F(3, 2)) for _ in range(n)]          # channel into firm i
    C['cap'] = [rnd(F(1, 24), F(1, 2)) for _ in range(n)]
    C['aud'] = [random.random() < .5 for _ in range(n)]
    while True:
        Rb = [[rnd(0, F(1, 2)) for _ in range(k)] for _ in range(k)]
        if all(sum(r) < 1 for r in Rb):
            break
    C['Rb'] = Rb
    C['Bb'] = [[rnd(0, 1) for _ in range(n)] for _ in range(k)]
    C['p'] = [F(10 * d) for d in range(N)]
    C['delta'] = [random.choice([F(0), F(1, 8), F(1, 4), F(1, 2), F(1), rnd(0, 2)]) for _ in range(N)]
    C['sgn'] = [random.choice([-1, 1]) for _ in range(N)]
    C['s'] = [C['p'][d] + C['sgn'][d] * C['delta'][d] for d in range(N)]
    C['w'] = [rnd(F(1, 12), 1) for _ in range(n)]
    C['v'] = [rnd(F(1, 12), 1) for _ in range(k)]
    C['lam'] = rnd(F(1, 12), F(11, 12))
    return C


def omega(C, i, h):
    return min(C['kappa'][i] * h, C['cap'][i])


def psi(C, i, h):
    return omega(C, i, h) if C['aud'][i] else 2 * omega(C, i, h / 2)


def bound(C):
    N, n, k = C['N'], C['n'], C['k']
    beta, Rb, Bb, delta = C['beta'], C['Rb'], C['Bb'], C['delta']
    e = []
    for d in range(N):
        row = []
        for i in range(n):
            tot = C['L'][i] * delta[d]
            for kk in range(1, N - d):
                wv = matpow_vec(Rb, kk - 1, col(Bb, i))
                tot += beta ** kk * delta[d + kk] * sum(C['ell'][i][c] * wv[c] for c in range(k))
            row.append(tot)
        e.append(row)
    u = []
    for d in range(N):
        # T_1 depends on a_2 (exposure of firm 1 is firm 2), T_2 on a_1
        def Tfun(i, d=d):
            g = lambda h: min(F(1), (2 * e[d][i] + psi(C, i, h)) / C['m'][i])
            kinks = [F(0), F(1)]
            ki = C['kappa'][i]
            cap_eff = C['cap'][i] if C['aud'][i] else 2 * C['cap'][i]
            if ki > 0 and cap_eff / ki < 1:
                kinks.append(cap_eff / ki)
            # also where the clip at one starts
            if ki > 0:
                lvl = (C['m'][i] - 2 * e[d][i]) / ki
                if 0 < lvl < 1:
                    kinks.append(lvl)
            return PL([(t, g(t)) for t in sorted(set(kinks))])
        f1, f2 = Tfun(0), Tfun(1)
        phi = compose((f1, [t for t, _ in f1.k]), f2)
        a1 = max(fixed_points(phi))
        a2 = f2(a1)
        ud = [a1, a2]
        assert f1(a2) == a1
        # independent float check: iteration of T_d from one converges to ud
        def Tf(i, h, d=d):
            om = min(float(C['kappa'][i]) * (h if C['aud'][i] else h / 2), float(C['cap'][i]))
            ps = om if C['aud'][i] else 2 * om
            return min(1.0, (2 * float(e[d][i]) + ps) / float(C['m'][i]))
        a = [1.0, 1.0]
        for _ in range(20000):
            a_next = [Tf(0, a[1]), Tf(1, a[0])]
            if a_next == a:
                break
            a = a_next
        assert abs(a[0] - float(a1)) < 1e-7 and abs(a[1] - float(a2)) < 1e-7, (a, a1, a2)
        u.append(ud)
    V = [[F(0)] * k]
    for d in range(N - 1):
        V.append([sum(Rb[c][t] * V[-1][t] for t in range(k)) + sum(Bb[c][i] * u[d][i] for i in range(n)) for c in range(k)])
    lam = C['lam']
    BT = sum((1 - lam) * lam ** d * (sum(C['w'][i] * u[d][i] for i in range(n)) + sum(C['v'][c] * V[d][c] for c in range(k)))
             for d in range(N))
    return e, u, V, BT


# ---------- economies ----------
def cost_world(C, i, extreme=False):
    m, M = C['m'][i], C['M'][i]
    if extreme:
        return PL([(F(0), F(0)), (F(1), m)])
    kink = rnd(F(1, 12), F(11, 12))
    s1, s2 = rnd(0, 1) * (M - m) + m, rnd(0, 1) * (M - m) + m
    return PL([(F(0), F(0)), (kink, s1 * kink), (F(1), s1 * kink + s2 * (1 - kink))])


def spill_world(C, i, extreme=False):
    """Nondecreasing PL on y in [-1/2, 1/2], F(0) = 0, F(v)-F(u) <= min(kappa (v-u), cap)."""
    ka, cap = C['kappa'][i], C['cap'][i]
    if extreme:
        # one-sided maximal profile (the unaudited witness with a random side)
        sd = random.choice([-1, 1])
        h = lambda y: sd * min(ka * max(F(0), sd * y), cap)
        pts = sorted({F(-1, 2), F(0), F(1, 2)} | ({sd * cap / ka} if ka > 0 and cap / ka < F(1, 2) else set()))
        return PL([(y, h(y)) for y in pts])
    ys = sorted({F(-1, 2), F(1, 2), F(0), rnd(F(-1, 2), 0, 24), rnd(0, F(1, 2), 24)})
    sl = [rnd(0, 1) * ka for _ in ys[1:]]
    rng = sum(s * (b - a) for s, a, b in zip(sl, ys, ys[1:]))
    if rng > cap:
        sl = [s * cap / rng for s in sl]
    vals = [F(0)]
    for s, a, b in zip(sl, ys, ys[1:]):
        vals.append(vals[-1] + s * (b - a))
    zero = vals[ys.index(F(0))]
    return PL([(y, v - zero) for y, v in zip(ys, vals)])


def cont(C, R, B, rvals, i, d, instr_index):
    tot = F(0)
    for kk in range(1, C['N'] - d):
        wv = matpow_vec(R, kk - 1, col(B, i))
        rv = rvals[instr_index(d + kk)][i]
        tot += C['beta'] ** kk * sum(rv[c] * wv[c] for c in range(C['k']))
    return tot


def best_response(cost, Fsp, D):
    """PL map y -> optimal x for return D + Fsp(y - 1/2), cost c (PL marginal cost)."""
    Q = PL([(t, D + Fsp(t - F(1, 2))) for t in sorted({F(0), F(1)} | {y + F(1, 2) for y, _ in Fsp.k})])
    cmax = cost(F(1))
    inv_knots = [(F(0), F(0))] + [(v, t) for t, v in cost.k[1:]]
    cinv = PL(inv_knots)
    h = lambda q: F(0) if q <= 0 else (F(1) if q >= cmax else cinv(q))
    return compose((h, [v for v, _ in inv_knots]), Q)


def equilibria(C, costs, spills, D):
    br1 = best_response(costs[0], spills[0], D[0])     # x_1 as function of x_2
    br2 = best_response(costs[1], spills[1], D[1])     # x_2 as function of x_1
    phi = compose((br1, [t for t, _ in br1.k]), br2)
    out = []
    for a1 in fixed_points(phi):
        a2 = br2(a1)
        if br1(a2) == a1:
            out.append([a1, a2])
    return out


def is_equilibrium(cost_slopes, spills, D, x):
    for i in range(2):
        j = 1 - i
        Q = D[i] + spills[i](x[j] - F(1, 2))
        c = cost_slopes[i] * x[i]
        if 0 < x[i] < 1 and Q != c:
            return False
        if x[i] == 1 and Q < cost_slopes[i]:
            return False
        if x[i] == 0 and Q > 0:
            return False
    return True


def stocks(C, R, B, xs):
    z = [F(0)] * C['k']
    out = []
    for x in xs:
        out.append(z)
        z = [sum(R[c][t] * z[t] for t in range(C['k'])) + sum(B[c][i] * (x[i] - F(1, 2)) for i in range(C['n']))
             for c in range(C['k'])]
    return out


def welfare(C, xs, zs):
    lam = C['lam']
    return sum((1 - lam) * lam ** d * (sum(C['w'][i] * xs[d][i] for i in range(C['n'])) +
                                        sum(C['v'][c] * zs[d][c] for c in range(C['k']))) for d in range(C['N']))


# ---------- 2. attainment ----------
att_ok, mod_ok = True, True
classes = 0
for trial in range(30):
    C = random_class()
    e, u, V, BT = bound(C)
    N, n, k = C['N'], C['n'], C['k']
    worlds = {}
    for sig in (-1, 1):
        spills = []
        for i in range(n):
            ka, cap = C['kappa'][i], C['cap'][i]
            if C['aud'][i]:
                f = lambda y, ka=ka, cap=cap: (1 if y > 0 else -1 if y < 0 else 0) * min(2 * ka * abs(y), cap) / 2
            else:
                f = lambda y, ka=ka, cap=cap, sig=sig: sig * min(ka * max(F(0), sig * y), cap)
            spills.append(f)
        # modulus check on a grid
        grid = sorted({F(j, 48) - F(1, 2) for j in range(49)} |
                      {sg * C['cap'][i] / (c * C['kappa'][i]) for i in range(n) if C['kappa'][i] > 0
                       for c in (1, 2) for sg in (-1, 1) if C['cap'][i] / (c * C['kappa'][i]) <= F(1, 2)})
        for i in range(n):
            for a in grid:
                for b in grid:
                    if a < b:
                        dfv = spills[i](b) - spills[i](a)
                        if not (0 <= dfv <= omega(C, i, b - a)):
                            mod_ok = False
        dist = lambda s: min(abs(s - p) for p in C['p'])
        bfun = lambda i, s, sig=sig: C['m'][i] / 2 + sig * C['L'][i] * dist(s)
        rfun = lambda i, s, sig=sig: [sig * C['ell'][i][c] * dist(s) for c in range(k)]
        # history: projection rule, x = 1/2, all prices m/2
        hist_ok = True
        for d in range(N):
            for i in range(n):
                D = bfun(i, C['p'][d]) + sum(C['beta'] ** kk * sum(rfun(i, C['p'][d + kk])[c] *
                                                                   matpow_vec(C['Rb'], kk - 1, col(C['Bb'], i))[c] for c in range(k))
                                             for kk in range(1, N - d))
                hist_ok &= (D + spills[i](F(0)) == C['m'][i] / 2)
        xs = []
        for d in range(N):
            D = [bfun(i, C['s'][d]) + sum(C['beta'] ** kk * sum(rfun(i, C['s'][d + kk])[c] *
                                                                matpow_vec(C['Rb'], kk - 1, col(C['Bb'], i))[c] for c in range(k))
                                          for kk in range(1, N - d)) for i in range(n)]
            x = [(1 + sig * u[d][i]) / 2 for i in range(n)]
            att_ok &= is_equilibrium(C['m'], spills, D, x)
            xs.append(x)
        att_ok &= hist_ok
        worlds[sig] = (xs, stocks(C, C['Rb'], C['Bb'], xs))
    for d in range(N):
        att_ok &= [worlds[1][0][d][i] - worlds[-1][0][d][i] for i in range(n)] == u[d]
        att_ok &= [worlds[1][1][d][c] - worlds[-1][1][d][c] for c in range(k)] == V[d]
    att_ok &= welfare(C, *worlds[1]) - welfare(C, *worlds[-1]) == BT
    classes += 1
check(f"witness spillover schedules obey the modulus (Jensen/subadditivity) on grids ({classes} classes)", mod_ok)
check(f"witness worlds: centred history, target equilibria (1+-u_d)/2, stock gap V_d, welfare gap B_T ({classes} classes)", att_ok)

# ---------- 3. upper bound on random pairs ----------
ub_ok, rad_ok = True, True
pairs, tight = 0, 0
for trial in range(200):
    C = random_class()
    e, u, V, BT = bound(C)
    N, n, k = C['N'], C['n'], C['k']
    centred = random.random() < .5
    xh = [[F(1, 2)] * n for _ in range(N)] if centred else [[rnd(F(1, 12), F(11, 12)) for _ in range(n)] for _ in range(N)]
    shared_RB = None
    if not centred:
        shared_RB = ([[rnd(0, 1) * C['Rb'][a][b] for b in range(k)] for a in range(k)],
                     [[rnd(0, 1) * C['Bb'][a][b] for b in range(n)] for a in range(k)])
    sampled = []
    failed = False
    shared_spill = [None] * n
    for wname in ('A', 'B'):
        extreme = random.random() < .4
        costs = [cost_world(C, i, extreme) for i in range(n)]
        spills = []
        for i in range(n):
            if C['aud'][i] and shared_spill[i] is not None:
                spills.append(shared_spill[i])
            else:
                f = spill_world(C, i, extreme)
                spills.append(f)
                if C['aud'][i]:
                    shared_spill[i] = f
        if centred:
            if extreme:
                R, B = C['Rb'], C['Bb']
            else:
                R = [[rnd(0, 1) * C['Rb'][a][b] for b in range(k)] for a in range(k)]
                B = [[rnd(0, 1) * C['Bb'][a][b] for b in range(n)] for a in range(k)]
        else:
            R, B = shared_RB
        sg = random.choice([-1, 1])
        # returns: index 0..N-1 historical points p_d, N..2N-1 target points s_d
        rvals = {}
        for d in range(N):
            rvals[d] = [[rnd(-1, 1) for _ in range(k)] for _ in range(n)]
        for d in range(N):
            if extreme:
                rvals[N + d] = [[rvals[d][i][c] + sg * C['ell'][i][c] * C['delta'][d] for c in range(k)] for i in range(n)]
            else:
                rvals[N + d] = [[rvals[d][i][c] + rnd(-1, 1) * C['ell'][i][c] * C['delta'][d] for c in range(k)] for i in range(n)]
        bvals = {}
        for d in range(N):
            bvals[d] = []
            for i in range(n):
                j = 1 - i
                cval = costs[i](xh[d][i])
                bvals[d].append(cval - spills[i](xh[d][j] - F(1, 2)) - cont(C, R, B, rvals, i, d, lambda t: t))
        for d in range(N):
            bvals[N + d] = [bvals[d][i] + (sg if extreme else rnd(-1, 1)) * C['L'][i] * C['delta'][d] for i in range(n)]
        pts = {d: C['p'][d] for d in range(N)}
        pts.update({N + d: C['s'][d] for d in range(N)})
        # Lipschitz on every sampled pair (if s_d = p_d the values must coincide)
        for a in pts:
            for b in pts:
                dd = abs(pts[a] - pts[b])
                for i in range(n):
                    if abs(bvals[a][i] - bvals[b][i]) > C['L'][i] * dd:
                        failed = True
                    for c in range(k):
                        if abs(rvals[a][i][c] - rvals[b][i][c]) > C['ell'][i][c] * dd:
                            failed = True
        if failed:
            break
        # check history is an equilibrium (interior, by construction)
        xs = []
        for d in range(N):
            D = [bvals[N + d][i] + cont(C, R, B, rvals, i, d, lambda t: N + t) for i in range(n)]
            eqs = equilibria(C, costs, spills, D)
            if not eqs:
                failed = True
                break
            xs.append(random.choice([eqs[0], eqs[-1]]))
        if failed:
            break
        zs = stocks(C, R, B, xs)
        zh = stocks(C, R, B, xh)
        sampled.append((xs, zs, zh))
    if failed or len(sampled) < 2:
        continue
    (xa, za, zha), (xb, zb, zhb) = sampled
    assert zha == zhb
    pairs += 1
    for d in range(N):
        for i in range(n):
            gap = abs(xa[d][i] - xb[d][i])
            ub_ok &= gap <= u[d][i]
            if u[d][i] > 0 and gap == u[d][i]:
                tight += 1
        for c in range(k):
            ub_ok &= abs(za[d][c] - zb[d][c]) <= V[d][c]
    ub_ok &= abs(welfare(C, xa, za) - welfare(C, xb, zb)) <= BT
    # midrange forecast (for two worlds) is within BT/2 of each
    mid_x = [[(xa[d][i] + xb[d][i]) / 2 for i in range(n)] for d in range(N)]
    mid_z = [[(za[d][c] + zb[d][c]) / 2 for c in range(k)] for d in range(N)]
    lam = C['lam']
    for xs_, zs_ in ((xa, za), (xb, zb)):
        cost_ = sum((1 - lam) * lam ** d * (sum(C['w'][i] * abs(xs_[d][i] - mid_x[d][i]) for i in range(n)) +
                                            sum(C['v'][c] * abs(zs_[d][c] - mid_z[d][c]) for c in range(k))) for d in range(N))
        rad_ok &= cost_ <= BT / 2
check(f"upper bound: |x^A-x^B| <= u_d, |z^A-z^B| <= V_d, welfare gap <= B_T ({pairs} random pairs; {tight} tight coordinates)", ub_ok and pairs >= 50)
check("midrange forecast within B_T/2 of both worlds", rad_ok)

# ---------- 5. two hypotheses that the proof uses ----------
# (a) Historical stocks must be part of the evidence. One firm, no channels, c(x)=x,
#     one stock, r = 0, B = 1/2, Rbar = 1/2; world A has R = 1/2, world B has R = 0.
#     History: constant instrument 0 with b = 3/4, so x = 3/4 at every date in both worlds.
#     Target: instrument 1/100 at date 0, then 0 (L = 1, so u_0 = 2/100, V_1 = 1/100, V_2 = 1/200).
#     If only investment were recorded, both worlds fit; their target stock gap at date 2 is 1/16.
xA = [F(3, 4)] * 3
zA, zB = [F(0)], [F(0)]
for d in range(2):
    zA.append(F(1, 2) * zA[-1] + F(1, 2) * (xA[d] - F(1, 2)))
    zB.append(F(0) * zB[-1] + F(1, 2) * (xA[d] - F(1, 2)))
u0 = 2 * 1 * F(1, 100)
V2 = F(1, 2) * (F(1, 2) * u0)
check("without recorded historical stocks the stock bound fails (gap 1/16 > V_2 = 1/200); "
      "with recorded stocks the two histories differ (so the hypothesis matters)",
      zA[2] - zB[2] == F(1, 16) and V2 == F(1, 200) and zA[1:] != zB[1:] and zA[2] != zB[2])
# (a') The same two worlds at the target of Section 19.1: instrument at distance 1/100 at date 0 with the same
#      return b = 3/4 + 1/100 in both worlds, then back at the historical instrument (b = 3/4).
xt = [F(3, 4) + F(1, 100), F(3, 4)]
tA, tB = [F(0)], [F(0)]
for d in range(2):
    tA.append(F(1, 2) * tA[-1] + F(1, 2) * (xt[d] - F(1, 2)))
    tB.append(F(0) * tB[-1] + F(1, 2) * (xt[d] - F(1, 2)))
check("same example at the target: the target stocks at date 2 differ by 13/200 > V_2 = 1/200",
      tA[2] - tB[2] == F(13, 200) and F(13, 200) > V2)
# (b) One historical rule must project the whole target path ("separate nearest dates are insufficient").
#     One firm, no channels, c(x) = x, one stock, B = 1, beta = 1/2, L = ell = 1, infinite career.
#     Transition laws R = 0 and R = 1/2 (the list contains the entrywise maximum (1/2, 1)).
#     Histories: constant instrument 0 and constant instrument 1, investment 1/2, stocks zero,
#     recorded spot prices b(0) = 1/2 and b(1) = 0 (no channels, so the spot price is b).
#     Interior investment 1/2 means Q(s) = b(s) + r(s) beta B / (1 - beta R) = 1/2, which pins
#     r(0) = 0 and r(1) = 1 (R = 0) or 3/4 (R = 1/2).
#     Target path (0, 1, 0, 0, ...): Q_0 = b(0) + beta r(1) B + sum_{k>=2} beta^k r(0) R^(k-1) B.
beta_b, B_b = F(1, 2), F(1)
spot = {0: F(1, 2), 1: F(0)}
x0_b, fit_b = [], True
for R_b in (F(0), F(1, 2)):
    r_b = {s: (F(1, 2) - spot[s]) * (1 - beta_b * R_b) / (beta_b * B_b) for s in (0, 1)}
    fit_b &= all(spot[s] + r_b[s] * beta_b * B_b / (1 - beta_b * R_b) == F(1, 2) for s in (0, 1))
    fit_b &= abs(spot[1] - spot[0]) <= 1 and abs(r_b[1] - r_b[0]) <= 1      # L = ell = 1, delta(0, 1) = 1
    fit_b &= r_b[0] == 0 and r_b[1] == (F(1) if R_b == 0 else F(3, 4))
    # the tail terms k >= 2 use r(0) = 0, so they vanish exactly
    q0 = spot[0] + beta_b * r_b[1] * B_b + sum(beta_b ** k * r_b[0] * R_b ** (k - 1) * B_b for k in range(2, 60))
    x0_b.append(min(F(1), max(F(0), q0)))
check("separate nearest dates: with recorded spot prices the records fix r(1) = 1 (R = 0) or 3/4 (R = 1/2); "
      "every target instrument lies in S, yet the date-0 investments are 1 and 7/8",
      fit_b and x0_b == [F(1), F(7, 8)])
print("RESULT: PASS" if ok else "RESULT: FAIL")
