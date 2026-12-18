"""Checks of Sections 7, 8, 9 and 10 of the text on policy
counterfactuals in games with strategic complements.

Model (Section 2): player i chooses x_i in [0, 1]; price q_i = b_i(p) +
sum_{e in E_i} F_e(a_e' x); marginal cost c_i with secant slopes in
[m_i, M_i], c_i(0) = 0; F_e(1/2) = 0 and 0 <= F_e(v) - F_e(u) <= omega_e(v - u)
for v >= u; omega_e concave, nondecreasing, zero at zero (here: polygonal,
omega(h) = min_k (s_k h + c_k)).  u(r, A) is the greatest fixed point of
T_{r,A}(v)_i = min(1, (2 L_i r + sum_e psi_e(a_e' v)) / m_i), with
psi_e = omega_e for measured (audited) channels, 2 omega_e(./2) otherwise.

Exact rational arithmetic is used wherever the claim is finite (u by the
linear program of Section 5 with a fixed-point certificate; equilibria of
constructed economies; the nonattainment example; the knapsack gadget;
binary regret formulas).  Randomized tests of inequalities over random
economies use floating point and are marked as such.

Parts:
 A. Proposition 5: selection-only width.  Random games: greatest minus least
    equilibrium <= u(0, E) coordinatewise; the economy (8) with all channels
    shared and b_i = m_i/2 has the two equilibria (1 +- u(0, E))/2.
 B. Vanishing distance: u(0, A) != 0 iff rho(J) >= 1; the small-distance
    formula u = 2r (I - J)^{-1}(L_i/m_i); u(r) decreases to u(0) as r -> 0;
    the example omega(h) = min(2h, 1/4): widths 1/4 and 1/2; the smooth
    example omega(h) = h - h^2/2.
 C. Section 8: the extremal completions are admissible, interpolate the
    knots and bound every admissible completion; the least equilibrium of a
    true economy stays least in the completed game (randomized).
 D. Section 8: the nonattainment example.
 E. Section 8.1 (Proposition 7): several targets with unique equilibria (exact construction,
    random instances).
 F. Section 9 (Proposition 9): the knapsack gadget (widths 1 and 3/4).
 G. Section 10 (Proposition 11): binary regret formulas; the lottery linear program of
    Theorem 10 against a grid search.
"""
import random
from fractions import Fraction as Fr
from itertools import product

random.seed(20261218)

# ------------------------------------------------------------ exact simplex

def lp_max(nv, cons, obj, lb):
    """Maximize obj.x subject to cons and x >= lb (exact).

    cons: list of (dict var->coef, sense, rhs), sense in '<=', '>=', '=='.
    Returns ('opt', value, x) or ('infeasible', None, None) or
    ('unbounded', None, None).
    """
    rows = []
    for coef, sense, rhs in cons:
        a = [Fr(0)] * nv
        for k, v in coef.items():
            a[k] += Fr(v)
        rhs = Fr(rhs) - sum(a[k] * lb[k] for k in range(nv))
        if rhs < 0:
            a = [-v for v in a]
            rhs = -rhs
            sense = {'<=': '>=', '>=': '<=', '==': '=='}[sense]
        rows.append((a, sense, rhs))
    m = len(rows)
    nslack = sum(1 for _, s, _ in rows if s != '==')
    nart = sum(1 for _, s, _ in rows if s != '<=')
    ncol = nv + nslack + nart
    T = []
    basis = []
    si = nv
    ai = nv + nslack
    art_cols = set()
    for a, s, rhs in rows:
        row = a + [Fr(0)] * (nslack + nart) + [rhs]
        if s == '<=':
            row[si] = Fr(1)
            basis.append(si)
            si += 1
        elif s == '>=':
            row[si] = Fr(-1)
            si += 1
            row[ai] = Fr(1)
            basis.append(ai)
            art_cols.add(ai)
            ai += 1
        else:
            row[ai] = Fr(1)
            basis.append(ai)
            art_cols.add(ai)
            ai += 1
        T.append(row)

    def run(cost, allowed):
        z = [Fr(0)] * (ncol + 1)
        for j in range(ncol):
            z[j] = cost[j]
        for i, bcol in enumerate(basis):
            cb = cost[bcol]
            if cb != 0:
                for j in range(ncol + 1):
                    z[j] -= cb * T[i][j]
        while True:
            enter = None
            for j in range(ncol):
                if j in allowed and z[j] > 0:
                    enter = j
                    break
            if enter is None:
                return 'opt'
            best = None
            leave = None
            for i in range(len(T)):
                if T[i][enter] > 0:
                    ratio = T[i][-1] / T[i][enter]
                    if best is None or ratio < best or (ratio == best and basis[i] < basis[leave]):
                        best = ratio
                        leave = i
            if leave is None:
                return 'unbounded'
            piv = T[leave][enter]
            T[leave] = [v / piv for v in T[leave]]
            for i in range(len(T)):
                if i != leave and T[i][enter] != 0:
                    f = T[i][enter]
                    Ti = T[i]
                    Tl = T[leave]
                    T[i] = [Ti[j] - f * Tl[j] for j in range(ncol + 1)]
            if z[enter] != 0:
                f = z[enter]
                Tl = T[leave]
                z = [z[j] - f * Tl[j] for j in range(ncol + 1)]
            basis[leave] = enter

    if art_cols:
        cost1 = [Fr(0)] * ncol
        for j in art_cols:
            cost1[j] = Fr(-1)
        run(cost1, set(range(ncol)))
        infeas = sum(T[i][-1] for i, bc in enumerate(basis) if bc in art_cols)
        if infeas > 0:
            return ('infeasible', None, None)
        # drive artificials out of the basis
        i = 0
        while i < len(T):
            if basis[i] in art_cols:
                piv_col = None
                for j in range(nv + nslack):
                    if T[i][j] != 0:
                        piv_col = j
                        break
                if piv_col is None:
                    del T[i]
                    del basis[i]
                    continue
                piv = T[i][piv_col]
                T[i] = [v / piv for v in T[i]]
                for k in range(len(T)):
                    if k != i and T[k][piv_col] != 0:
                        f = T[k][piv_col]
                        T[k] = [T[k][j] - f * T[i][j] for j in range(ncol + 1)]
                basis[i] = piv_col
            i += 1
    cost2 = [Fr(0)] * ncol
    for k, v in obj.items():
        cost2[k] += Fr(v)
    status = run(cost2, set(range(nv + nslack)))
    if status == 'unbounded':
        return ('unbounded', None, None)
    x = [Fr(0)] * ncol
    for i, bc in enumerate(basis):
        x[bc] = T[i][-1]
    xs = [x[k] + lb[k] for k in range(nv)]
    val = sum(Fr(obj.get(k, 0)) * xs[k] for k in range(nv))
    return ('opt', val, xs)



# ------------------------------------------------------------ instances

def omega_eval(pieces, h):
    return min(s * h + c for s, c in pieces)


def psi_eval(pieces, h, audited):
    return omega_eval(pieces, h) if audited else 2 * omega_eval(pieces, h / 2)


def psi_pieces(pieces, audited):
    return list(pieces) if audited else [(s, 2 * c) for s, c in pieces]


def kinks(pieces):
    ks = set()
    for a in range(len(pieces)):
        for b in range(a + 1, len(pieces)):
            (s1, c1), (s2, c2) = pieces[a], pieces[b]
            if s1 != s2:
                h = (c2 - c1) / (s1 - s2)
                if 0 < h < 1 and omega_eval(pieces, h) == s1 * h + c1:
                    ks.add(h)
    return sorted(ks)


def random_omega():
    k = random.choice([1, 2, 3])
    slopes = sorted([Fr(random.randint(1, 16), 8) for _ in range(k)], reverse=True)
    pieces = [(slopes[0], Fr(0))]
    h = Fr(0)
    for s in slopes[1:]:
        h = h + Fr(random.randint(1, 4), 10)
        prev = omega_eval(pieces, h)
        pieces.append((s, prev - s * h))
    if random.random() < 0.4:
        cap = omega_eval(pieces, Fr(random.randint(2, 9), 10))
        pieces.append((Fr(0), cap))
    return pieces


def random_exposure(n, i):
    others = [j for j in range(n) if j != i]
    w = [Fr(random.randint(0, 3)) for _ in others]
    if sum(w) == 0:
        w[random.randrange(len(w))] = Fr(1)
    tot = sum(w)
    a = [Fr(0)] * n
    for j, wj in zip(others, w):
        a[j] = wj / tot
    return a


def random_instance(n):
    chans = []   # (receiver i, exposure a, omega pieces)
    for i in range(n):
        for _ in range(random.choice([1, 1, 2])):
            chans.append((i, random_exposure(n, i), random_omega()))
    m = [Fr(random.randint(2, 8), 4) for _ in range(n)]
    L = [Fr(random.randint(1, 8), 4) for _ in range(n)]
    return {'n': n, 'chans': chans, 'm': m, 'L': L}


def dot(a, v):
    return sum(x * y for x, y in zip(a, v))


def T_map(inst, r, A, v):
    n = inst['n']
    tot = [2 * inst['L'][i] * r for i in range(n)]
    for e, (i, a, pc) in enumerate(inst['chans']):
        tot[i] += psi_eval(pc, dot(a, v), e in A)
    return [min(Fr(1), tot[i] / inst['m'][i]) for i in range(n)]


def u_lp(inst, r, A):
    """u(r, A) by the single LP of Section 5, certified as a fixed point of (6)."""
    n = inst['n']
    ne = len(inst['chans'])
    cons = []
    for i in range(n):
        cons.append(({i: 1}, '<=', 1))
        row = {i: inst['m'][i]}
        for e, (ii, a, pc) in enumerate(inst['chans']):
            if ii == i:
                row[n + e] = -1
        cons.append((row, '<=', 2 * inst['L'][i] * r))
    for e, (i, a, pc) in enumerate(inst['chans']):
        for s, c in psi_pieces(pc, e in A):
            row = {n + e: 1}
            for j in range(n):
                if a[j] != 0:
                    row[j] = row.get(j, 0) - s * a[j]
            cons.append((row, '<=', c))
    st, val, x = lp_max(n + ne, cons, {i: 1 for i in range(n)}, [Fr(0)] * (n + ne))
    assert st == 'opt'
    v = x[:n]
    assert T_map(inst, r, A, v) == v
    return v


def J_matrix(inst):
    n = inst['n']
    J = [[Fr(0)] * n for _ in range(n)]
    for i, a, pc in inst['chans']:
        # omega'(0+) is the smallest slope among the pieces through the origin
        s0 = min(s for s, c in pc if c == 0)
        for j in range(n):
            J[i][j] += s0 * a[j] / inst['m'][i]
    return J


def spectral_radius(J):
    import numpy as np
    return max(abs(np.linalg.eigvals(np.array([[float(x) for x in row] for row in J]))))


def solve_linear(Mx, rhs):
    n = len(rhs)
    M = [list(Mx[i]) + [rhs[i]] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        pv = M[c][c]
        M[c] = [x / pv for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [M[r][k] - f * M[c][k] for k in range(n + 1)]
    return [M[i][n] for i in range(n)]


# ------------------------------------------------------------ schedules

def random_knots(pieces, npts):
    """Random knots (y, f) through (1/2, 0) satisfying the pairwise
    constraints (3); returned sorted by y."""
    ys = sorted(set([Fr(random.randint(0, 40), 40) for _ in range(npts)]) - {Fr(1, 2)})
    kn = {Fr(1, 2): Fr(0)}
    random.shuffle(ys)
    for y in ys:
        lo = max([f for yy, f in kn.items() if yy <= y] +
                 [f - omega_eval(pieces, yy - y) for yy, f in kn.items() if yy > y])
        hi = min([f for yy, f in kn.items() if yy >= y] +
                 [f + omega_eval(pieces, y - yy) for yy, f in kn.items() if yy < y])
        assert lo <= hi
        t = Fr(random.randint(0, 8), 8)
        kn[y] = lo + t * (hi - lo)
    return sorted(kn.items())


def F_upper(knots, pieces):
    return lambda y: min(f + omega_eval(pieces, max(Fr(0), y - yk)) for yk, f in knots)


def F_lower(knots, pieces):
    return lambda y: max(f - omega_eval(pieces, max(Fr(0), yk - y)) for yk, f in knots)


def admissible_on_grid(F, pieces, grid):
    vals = [F(y) for y in grid]
    for a in range(len(grid)):
        for b in range(a + 1, len(grid)):
            d = vals[b] - vals[a]
            if d < 0 or d > omega_eval(pieces, grid[b] - grid[a]):
                return False
    return True


# ------------------------------------------------------------ equilibria (float)

def make_float_game(inst, Fs, b, cinv):
    n = inst['n']
    chans = inst['chans']

    def BR(x):
        q = list(b)
        for e, (i, a, pc) in enumerate(chans):
            q[i] += Fs[e](sum(float(a[j]) * x[j] for j in range(n)))
        return [min(1.0, max(0.0, cinv[i](q[i]))) for i in range(n)]
    return BR


def iterate(BR, x0, steps=4000):
    x = x0
    for _ in range(steps):
        x = BR(x)
    return x


def pl_float(knots_exact, pieces):
    kn = [(float(y), float(f)) for y, f in knots_exact]
    pc = [(float(s), float(c)) for s, c in pieces]

    def F(y):
        return min(f + min(s * max(0.0, y - yk) + c for s, c in pc) for yk, f in kn)
    return F


def main():
    allok = True

    def check(name, cond):
        nonlocal allok
        allok &= bool(cond)
        print(('ok   ' if cond else 'FAIL ') + name)

    # ---------------------------------------------------------------- A
    print('A. Proposition 5 (selection-only width)')
    worst_ratio = 0.0
    cnt = 0
    attain_ok = True
    for trial in range(60):
        inst = random_instance(random.choice([2, 3]))
        E = set(range(len(inst['chans'])))
        u0 = u_lp(inst, Fr(0), E)
        # attainment by (8): all channels shared, b_i = m_i/2, c_i = m_i x
        for sg in (1, -1):
            x = [(1 + sg * ui) / 2 for ui in u0]
            q = [inst['m'][i] / 2 for i in range(inst['n'])]
            for e, (i, a, pc) in enumerate(inst['chans']):
                s = dot(a, x) - Fr(1, 2)
                val = 0 if s == 0 else (1 if s > 0 else -1) * omega_eval(pc, 2 * abs(s)) / 2
                q[i] += val
            xb = [min(Fr(1), max(Fr(0), q[i] / inst['m'][i])) for i in range(inst['n'])]
            attain_ok &= (xb == x)
        # random games: greatest - least equilibrium <= u(0, E)
        for g in range(3):
            Fs = []
            for (i, a, pc) in inst['chans']:
                kn = random_knots(pc, 6)
                Fs.append(pl_float(kn, pc))
            b = [random.uniform(-0.5, 1.5) * float(inst['m'][i]) for i in range(inst['n'])]
            slopes = [float(inst['m'][i]) * random.uniform(1, 1.5) for i in range(inst['n'])]
            cinv = [(lambda q, s=s: q / s) for s in slopes]
            # spillovers use the modulus of the class with m_i; costs steeper only shrink
            BR = make_float_game(inst, Fs, b, cinv)
            lo = iterate(BR, [0.0] * inst['n'])
            hi = iterate(BR, [1.0] * inst['n'])
            for i in range(inst['n']):
                diff = hi[i] - lo[i]
                cnt += 1
                if diff > float(u0[i]) + 1e-9:
                    attain_ok = False
                    print('   violation', trial, i, diff, float(u0[i]))
                if u0[i] > 0:
                    worst_ratio = max(worst_ratio, diff / float(u0[i]))
    check(f'   (8) with shared schedules attains (1 +- u(0,E))/2 exactly; random greatest-least gaps <= u(0,E) '
          f'({cnt} coordinates, largest ratio {worst_ratio:.4f}) [float test]', attain_ok)

    # ---------------------------------------------------------------- B
    print('B. Vanishing distance')
    inst2 = {'n': 2, 'chans': [(0, [Fr(0), Fr(1)], [(Fr(2), Fr(0)), (Fr(0), Fr(1, 4))]),
                               (1, [Fr(1), Fr(0)], [(Fr(2), Fr(0)), (Fr(0), Fr(1, 4))])],
             'm': [Fr(1), Fr(1)], 'L': [Fr(1), Fr(1)]}
    uE = u_lp(inst2, Fr(0), {0, 1})
    uN = u_lp(inst2, Fr(0), set())
    check(f'   omega = min(2h, 1/4): u(0,E) = {uE} (width 1/4), u(0, none) = {uN} (width 1/2)',
          uE == [Fr(1, 4)] * 2 and uN == [Fr(1, 2)] * 2)
    # smooth critical example: psi(h) < h on (0, 1] for both kinds -> no nonzero v <= T(v)
    smooth_ok = all((h - h * h / 2) < h and (h - h * h / 4) < h for h in [Fr(k, 1000) for k in range(1, 1001)])
    check('   omega = h - h^2/2: omega(h) < h and 2 omega(h/2) = h - h^2/4 < h on (0,1] (grid); '
          'the largest coordinate of any v <= T(v) is then 0 (argument in Section 7.1)', smooth_ok)
    rho_ok = True
    formula_ok = True
    conv_ok = True
    tested_rho = [0, 0]
    for trial in range(80):
        inst = random_instance(random.choice([2, 3]))
        A = set(e for e in range(len(inst['chans'])) if random.random() < 0.5)
        J = J_matrix(inst)
        rho = spectral_radius(J)
        if abs(rho - 1) < 1e-6:
            continue
        u0 = u_lp(inst, Fr(0), A)
        nz = any(x != 0 for x in u0)
        rho_ok &= (nz == (rho >= 1))
        tested_rho[int(rho >= 1)] += 1
        if rho < 1:
            n = inst['n']
            IJ = [[(1 if i == j else 0) - J[i][j] for j in range(n)] for i in range(n)]
            base = solve_linear(IJ, [2 * inst['L'][i] / inst['m'][i] for i in range(n)])
            hit = None
            for k in range(1, 40):
                r = Fr(1, 2 ** k)
                ur = u_lp(inst, r, A)
                if ur == [r * x for x in base]:
                    hit = k
                    break
            if hit is None:
                formula_ok = False
            else:
                for k in range(hit, hit + 4):
                    r = Fr(1, 2 ** k)
                    formula_ok &= u_lp(inst, r, A) == [r * x for x in base]
        else:
            prev = None
            for k in range(0, 25):
                ur = u_lp(inst, Fr(1, 2 ** k), A)
                if prev is not None:
                    conv_ok &= all(a <= b for a, b in zip(ur, prev))
                prev = ur
            conv_ok &= all(abs(float(a - b)) < 1e-4 for a, b in zip(prev, u0))
    check(f'   u(0,A) != 0 exactly when rho(J) >= 1 (exact LP; {tested_rho[0]} instances with rho < 1, '
          f'{tested_rho[1]} with rho > 1)', rho_ok)
    check('   rho(J) < 1: u(r,A) = 2r (I-J)^{-1}(L_i/m_i) exactly for all small r tested', formula_ok)
    check('   rho(J) > 1: u(2^-k, A) is nonincreasing in k and approaches u(0, A)', conv_ok)

    # ---------------------------------------------------------------- C
    print('C. Extremal completions of Section 8')
    env_ok = True
    for trial in range(40):
        pc = random_omega()
        kn = random_knots(pc, 5)
        Fu, Fl = F_upper(kn, pc), F_lower(kn, pc)
        grid = sorted(set([Fr(k, 40) for k in range(41)] + [y for y, f in kn]))
        env_ok &= admissible_on_grid(Fu, pc, grid) and admissible_on_grid(Fl, pc, grid)
        env_ok &= all(Fu(y) == f and Fl(y) == f for y, f in kn)
        t = Fr(random.randint(0, 10), 10)
        Fm = lambda y: t * Fu(y) + (1 - t) * Fl(y)
        env_ok &= admissible_on_grid(Fm, pc, grid)
        env_ok &= all(Fl(y) <= Fm(y) <= Fu(y) for y in grid)
        # cost envelope: c(x) = m x + g(x), g nondecreasing with slope <= M - m
        m, M = Fr(random.randint(1, 4), 2), None
        M = m + Fr(random.randint(0, 6), 2)
        xs = sorted(set([Fr(random.randint(1, 20), 20) for _ in range(4)]))
        gk = [(Fr(0), Fr(0))]
        for x in xs:
            prevx, prevg = gk[-1]
            gk.append((x, prevg + Fr(random.randint(0, 4), 4) * (M - m) * (x - prevx)))
        clow = lambda x: m * x + max(g - (M - m) * max(Fr(0), xk - x) for xk, g in gk)
        cg = [Fr(k, 40) for k in range(41)] + xs
        cg = sorted(set(cg))
        cv = [clow(x) for x in cg]
        for a in range(len(cg)):
            for b in range(a + 1, len(cg)):
                d = cv[b] - cv[a]
                env_ok &= m * (cg[b] - cg[a]) <= d <= M * (cg[b] - cg[a])
        env_ok &= all(clow(x) == m * x + g for x, g in gk)
    check('   F-bar and F-underbar admissible, through the knots, and bracket a mixture; c-underbar admissible '
          'and through the knots (exact, on grids)', env_ok)
    least_ok = True
    nleast = 0
    for trial in range(60):
        inst = random_instance(random.choice([2, 3]))
        n = inst['n']
        kns = [random_knots(pc, 5) for (i, a, pc) in inst['chans']]
        Fs = [pl_float(kn, pc) for kn, (i, a, pc) in zip(kns, inst['chans'])]
        b = [random.uniform(-0.3, 1.0) * float(inst['m'][i]) for i in range(n)]
        sl = [float(inst['m'][i]) * random.uniform(1.0, 2.0) for i in range(n)]
        cinv = [(lambda q, s=s: q / s) for s in sl]
        BR = make_float_game(inst, Fs, b, cinv)
        xl = iterate(BR, [0.0] * n)
        xg = iterate(BR, [1.0] * n)
        # knots from the true economy at this row
        Fbar = []
        for e, (i, a, pc) in enumerate(inst['chans']):
            y = sum(float(a[j]) * xl[j] for j in range(n))
            knots = [(0.5, 0.0), (y, Fs[e](y))]
            pcf = [(float(s), float(c)) for s, c in pc]
            Fbar.append(lambda yy, knots=knots, pcf=pcf: min(f + min(s * max(0.0, yy - yk) + c for s, c in pcf)
                                                              for yk, f in knots))
        # cost knots (0,0), (x_i, s_i x_i); M_i = 2 m_i, lower envelope
        cinv_low = []
        for i in range(n):
            mi = float(inst['m'][i])
            Mi = 2 * mi
            xk, dk = xl[i], sl[i] * xl[i]

            def clow(x, mi=mi, Mi=Mi, xk=xk, dk=dk):
                return mi * x + max(0.0, dk - mi * xk - (Mi - mi) * max(0.0, xk - x))

            def inv(q, clow=clow):
                if q <= clow(0.0):
                    return 0.0
                if q >= clow(1.0):
                    return 1.0
                lo, hi = 0.0, 1.0
                for _ in range(60):
                    mid = (lo + hi) / 2
                    if clow(mid) < q:
                        lo = mid
                    else:
                        hi = mid
                return (lo + hi) / 2
            cinv_low.append(inv)
        BRc = make_float_game(inst, Fbar, b, cinv_low)
        xc = iterate(BRc, [0.0] * n)
        nleast += 1
        if max(abs(xc[i] - xl[i]) for i in range(n)) > 1e-6:
            least_ok = False
            print('   least-equilibrium test violated', trial, xl, xc)
    check(f'   least equilibrium of a true economy is still least in the completed game ({nleast} random rows) '
          f'[float test]', least_ok)

    # ---------------------------------------------------------------- D
    print('D. Nonattainment example')

    def least_play(theta, p):
        b = [Fr(1, 2) + theta * p, Fr(1, 2) + theta * p, 1 - theta * p]
        x = [Fr(0)] * 3
        for _ in range(10000):
            q = [b[0] + x[1] - Fr(1, 2), b[1] + x[0] - Fr(1, 2), b[2]]
            nx = [min(Fr(1), max(Fr(0), v)) for v in q]
            if nx == x:
                return x, q
            x = nx
        raise RuntimeError
    d_ok = True
    x0, q0 = least_play(Fr(0), 0)
    for th in [Fr(k, 64) for k in range(17)]:
        xa, qa = least_play(th, 0)
        d_ok &= (xa, qa) == (x0, q0) == ([Fr(0), Fr(0), Fr(1)], [Fr(0), Fr(0), Fr(1)])
        xb, qb = least_play(th, 1)
        mean = sum(xb) / 3
        if th == 0:
            d_ok &= xb == [Fr(0), Fr(0), Fr(1)] and mean == Fr(1, 3)
        else:
            d_ok &= xb == [Fr(1), Fr(1), 1 - th] and mean == 1 - th / 3 and Fr(11, 12) <= mean < 1
    check('   least play at p=0 is (0,0,1) with prices (0,0,1) for all theta; at p=1 it is (0,0,1) for theta=0 and '
          '(1,1,1-theta) for theta>0; means {1/3} and 1-theta/3 in [11/12,1) (exact, theta = k/64)', d_ok)
    # Without the one-parameter tie between the returns, the supremum IS attained:
    # same known costs and spillovers, returns only Lipschitz (L_i = 1/4, delta(0,1) = 1),
    # b(0) = (1/2, 1/2, 1) as revealed by the data, b(1) = (3/4, 3/4, 1) is admissible.
    b1 = [Fr(3, 4), Fr(3, 4), Fr(1)]
    x = [Fr(0)] * 3
    for _ in range(100):
        x = [min(Fr(1), max(Fr(0), v)) for v in (b1[0] + x[1] - Fr(1, 2), b1[1] + x[0] - Fr(1, 2), b1[2])]
    fixed = x == [min(Fr(1), max(Fr(0), v)) for v in (b1[0] + x[1] - Fr(1, 2), b1[1] + x[0] - Fr(1, 2), b1[2])]
    check('   without the tie b_3 = 3/2 - b_1 (returns only 1/4-Lipschitz), least play at p=1 can be (1,1,1): '
          'mean 1 is attained, so the example needs the one-parameter restriction', fixed and x == [Fr(1)] * 3)

    # ---------------------------------------------------------------- E
    print('E. Several targets with unique equilibria (exact construction)')
    e_ok = True
    nsat = 0
    ninst = 0
    for trial in range(40):
        inst = random_instance(3)
        n = inst['n']
        A = set(e for e in range(len(inst['chans'])) if random.random() < 0.5)
        r0 = Fr(random.randint(1, 6), 40)
        u0 = u_lp(inst, r0, A)
        d = []
        for e, (i, a, pc) in enumerate(inst['chans']):
            d.append(dot(a, u0))
        S = [Fr(0)] * n
        for e, (i, a, pc) in enumerate(inst['chans']):
            S[i] += psi_eval(pc, d[e], e in A)
        k = [min(2 * inst['L'][i] * r0, inst['m'][i] * u0[i]) for i in range(n)]
        lam = [((inst['m'][i] * u0[i] - k[i]) / S[i]) if S[i] > 0 else Fr(0) for i in range(n)]
        assert all(0 <= l <= 1 for l in lam)
        nsat += sum(1 for i in range(n) if lam[i] < 1 and S[i] > 0)

        def sched(e, sg):
            i, a, pc = inst['chans'][e]
            de = d[e]
            l = lam[i]
            aud = e in A

            def F(y):
                s = y - Fr(1, 2)
                if aud:
                    if abs(s) <= de / 2:
                        return l * omega_eval(pc, de) / de * s
                    sgn = 1 if s > 0 else -1
                    return l * sgn * omega_eval(pc, 2 * abs(s)) / 2
                t = sg * s
                if t <= 0:
                    return Fr(0)
                if t <= de / 2:
                    val = l * 2 * omega_eval(pc, de / 2) / de * t
                else:
                    val = l * omega_eval(pc, t)
                return sg * val
            # breakpoints
            bp = {Fr(0), Fr(1), Fr(1, 2)}
            for h in [de] + [2 * kk for kk in kinks(pc)] + [kk for kk in kinks(pc)]:
                for z in (Fr(1, 2) + h / 2, Fr(1, 2) - h / 2, Fr(1, 2) + h, Fr(1, 2) - h):
                    if 0 <= z <= 1:
                        bp.add(z)
            return F, sorted(bp)
        worlds = {}
        for sg in (1, -1):
            Fs = []
            for e, (i, a, pc) in enumerate(inst['chans']):
                F, bp = sched(e, sg)
                # exact admissibility: F is affine between breakpoints, so checking all pairs of
                # breakpoints is exact (F(v)-F(u)-omega(v-u) is convex on each cell)
                vals = [F(y) for y in bp]
                for p1 in range(len(bp)):
                    for p2 in range(p1 + 1, len(bp)):
                        dd = vals[p2] - vals[p1]
                        e_ok &= 0 <= dd <= omega_eval(pc, bp[p2] - bp[p1])
                e_ok &= F(Fr(1, 2)) == 0
                # affine between breakpoints: midpoint test
                for p1 in range(len(bp) - 1):
                    mid = (bp[p1] + bp[p1 + 1]) / 2
                    e_ok &= F(mid) == (vals[p1] + vals[p1 + 1]) / 2
                Fs.append((F, bp))
            worlds[sg] = Fs
            if sg == -1 and any(not (e in A) for e in range(len(inst['chans']))):
                pass
        # measured schedules are common to both worlds
        for e in A:
            F1, bp1 = worlds[1][e]
            F2, bp2 = worlds[-1][e]
            e_ok &= all(F1(y) == F2(y) for y in sorted(set(bp1 + bp2)))
        # contraction constant in the weighted norm max_i |z_i|/u0_i
        kappa = Fr(0)
        for sg in (1, -1):
            for i in range(n):
                tot = Fr(0)
                for e, (ii, a, pc) in enumerate(inst['chans']):
                    if ii != i:
                        continue
                    F, bp = worlds[sg][e]
                    slope = max((F(bp[p + 1]) - F(bp[p])) / (bp[p + 1] - bp[p]) for p in range(len(bp) - 1))
                    tot += slope * d[e]
                kappa = max(kappa, tot / (inst['m'][i] * u0[i]))
        e_ok &= kappa < 1
        # equilibria at history and at targets r >= r0
        for sg in (1, -1):
            for rr in (Fr(0), r0, 2 * r0, 3 * r0 + Fr(1, 10), Fr(1)):
                ur = u_lp(inst, rr, A) if rr > 0 else [Fr(0)] * n
                x = [(1 + sg * ui) / 2 for ui in ur]
                q = [inst['m'][i] / 2 + sg * inst['L'][i] * rr for i in range(n)]
                for e, (i, a, pc) in enumerate(inst['chans']):
                    q[i] += worlds[sg][e][0](dot(a, x))
                xb = [min(Fr(1), max(Fr(0), q[i] / inst['m'][i])) for i in range(n)]
                if xb != x:
                    e_ok = False
                    print('   not an equilibrium', trial, sg, rr, x, xb)
        ninst += 1
    check(f'   {ninst} random 3-player instances: schedules admissible, measured ones common, contraction '
          f'constant < 1, (1 +- u(r,A))/2 equilibria at distances 0, r0, 2r0, 3r0+1/10, 1 '
          f'({nsat} rows with lambda_i < 1 and S_i > 0 met)', e_ok)

    # ---------------------------------------------------------------- F
    print('F. Knapsack gadget of Section 9 (Proposition 9)')
    om = [(Fr(1), Fr(0)), (Fr(0), Fr(1, 2))]
    r = Fr(1, 4)
    gad = {'n': 2, 'chans': [(1, [Fr(1), Fr(0)], om)], 'm': [Fr(1), Fr(1)], 'L': [Fr(2), Fr(1, 2)]}
    ua = u_lp(gad, r, set())
    ub = u_lp(gad, r, {0})
    check(f'   source/sink pair with 2Lr = 1 and 1/4, omega = min(h, 1/2): u = {ua} before audit, {ub} after',
          ua == [Fr(1), Fr(1)] and ub == [Fr(1), Fr(3, 4)])

    # ---------------------------------------------------------------- G
    print('G. Regret formulas of Section 10 (Theorem 10, Proposition 11)')
    g_ok = True
    for trial in range(300):
        lo = Fr(random.randint(-20, 20), 16)
        hi = lo + Fr(random.randint(0, 30), 16)
        a, b = max(Fr(0), -lo), max(Fr(0), hi)
        grid = [Fr(k, 64) for k in range(65)]
        if a + b > 0:
            grid.append(b / (a + b))
        worst = lambda p: max(p * a, (1 - p) * b)
        lot = min(worst(p) for p in grid)
        pure = min(worst(Fr(0)), worst(Fr(1)))
        g_ok &= pure == min(a, b)
        g_ok &= lot == (a * b / (a + b) if a + b > 0 else 0)
        # every p in the fine grid is no better
        g_ok &= all(worst(p) >= lot for p in [Fr(k, 997) for k in range(998)])
        if lo < 0 < hi:
            g_ok &= pure <= (hi - lo) / 2 and lot <= (hi - lo) / 4
        else:
            g_ok &= pure == 0 and lot == 0
    check('   binary decision: pure regret min(a,b), lottery ab/(a+b) at p = b/(a+b), bounds 1/2 and 1/4 of the '
          'diameter in the crossing case, zero otherwise (exact)', g_ok)
    t_ok = True
    for trial in range(30):
        J = 3
        polys = [[[Fr(random.randint(-8, 8), 8) for _ in range(J)] for _ in range(4)] for _ in range(2)]
        verts = [v for P in polys for v in P]
        # LP: maximize -t  s.t. t >= v_j - p.v for all vertices v and j; p in simplex
        # variables p_0..p_{J-1} (>= 0), t (shifted by lb -10)
        cons = [({k: 1 for k in range(J)}, '==', 1)]
        for v in verts:
            for j in range(J):
                row = {J: 1}
                for k in range(J):
                    row[k] = row.get(k, 0) + v[k]
                cons.append((row, '>=', v[j]))
        st, val, x = lp_max(J + 1, cons, {J: -1}, [Fr(0)] * J + [Fr(-10)])
        lpv = -val
        hV = lambda c: max(sum(ci * vi for ci, vi in zip(c, v)) for v in verts)
        gridbest = None
        for i0 in range(21):
            for i1 in range(21 - i0):
                p = [Fr(i0, 20), Fr(i1, 20), Fr(20 - i0 - i1, 20)]
                w = max(hV([(1 if k == j else 0) - p[k] for k in range(J)]) for j in range(J))
                gridbest = w if gridbest is None else min(gridbest, w)
        p = x[:J]
        at_opt = max(hV([(1 if k == j else 0) - p[k] for k in range(J)]) for j in range(J))
        pure = min(max(hV([(1 if k == j else 0) - (1 if k == i else 0) for k in range(J)]) for j in range(J))
                   for i in range(J))
        t_ok &= at_opt == lpv and lpv <= gridbest and lpv <= pure
    check('   Theorem 10: the vertex LP gives a lottery whose worst regret equals the LP value, no grid lottery and '
          'no pure policy does better (exact, 30 random unions of polytopes)', t_ok)

    print('\nRESULT: PASS' if allok else '\nRESULT: FAIL')


if __name__ == '__main__':
    main()
