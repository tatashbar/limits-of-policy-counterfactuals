"""Exact check of the two-firm example (Section 11) and of the
numbers of Section 1 that come from it.

Model (Sections 2 and 11): two firms, c_i(x) = x (so m_i = M_i = 1), L_i = 1,
history H = {0} with x_i(0) = q_i(0) = 1/2, target t = 1/8 (distance r = 1/8),
two reciprocal channels: firm i receives F_i(x_j), j != i, with
F_i(1/2) = 0 and 0 <= F_i(v) - F_i(u) <= omega(v - u) for v >= u,
omega(h) = min(3h/4, 3/16).  Since F_i(1/2) = 0, the observed price gives
b_i(0) = 1/2, hence b_i(t) lies in [1/2 - r, 1/2 + r].

Everything is computed in exact rational arithmetic (fractions.Fraction)
with a small two-phase simplex method (Bland's rule) written below.  No
result of the text is used to compute the extrema: they come from a
complete enumeration of branches (corner/interior play of each firm, order
of the knots of every unknown schedule, segment of every known schedule),
one exact linear program per branch.  Interpolation of knots by an
admissible schedule is exact for pairwise constraints because the envelope
min_k { f_k + omega((y - y_k)_+) } is admissible and passes through
every knot that satisfies them.

Checks:
 1. the six extrema of the table (lowest/highest mean for 0, 1, 2 measured
    channels, measured schedules equal to the centered profile (8));
 2. the worst width over all possible measured schedules (pairs of
    economies that share the measured schedules), compared with w'u(r, A);
 3. u(r, A) from the single linear program of Section 5 and the fixed-point
    equation (6); the closed form u = min(1, 8r, 2r + c);
 4. widths, guaranteed errors and lottery/pure regrets of the table and of
    Section 1;
 5. the purchase decision: all eight purchase sets, tolerance 1/2,
    cost plus regret, net improvement 157/12800;
 6. uniqueness: the best-response map is a 3/4 contraction.
"""
from fractions import Fraction as Fr
from itertools import permutations, product

# ---------------------------------------------------------------- simplex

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


# ---------------------------------------------------------------- the model

HALF = Fr(1, 2)
OMEGA = [(Fr(3, 4), Fr(0)), (Fr(0), Fr(3, 16))]   # omega(h) = min over pieces


def omega(h):
    return min(s * h + c for s, c in OMEGA)


def psi(h, audited):
    return omega(h) if audited else 2 * omega(h / 2)


def centered(y):
    """Centered measured profile of (8): (1/2) sgn(s) omega(2|s|), s = y - 1/2."""
    s = y - HALF
    if s == 0:
        return Fr(0)
    sg = 1 if s > 0 else -1
    return sg * omega(2 * abs(s)) / 2


# The centered profile is affine on these segments of [0, 1]:
# [0, 3/8]: -3/32; [3/8, 5/8]: 3(y - 1/2)/4; [5/8, 1]: 3/32.
CENTER_SEGS = [(Fr(0), Fr(3, 8), Fr(0), Fr(-3, 32)),
               (Fr(3, 8), Fr(5, 8), Fr(3, 4), Fr(-3, 8)),
               (Fr(5, 8), Fr(1), Fr(0), Fr(3, 32))]   # (lo, hi, slope, intercept)


def check_center_segments():
    ok = True
    for lo, hi, sl, ic in CENTER_SEGS:
        for y in (lo, (lo + hi) / 2, hi):
            ok &= centered(y) == sl * y + ic
    return ok


def lin(*terms):
    d = {}
    const = Fr(0)
    for t in terms:
        if isinstance(t, tuple):
            k, v = t
            d[k] = d.get(k, Fr(0)) + Fr(v)
        else:
            const += Fr(t)
    return d, const


def add(e1, e2, s=1):
    d = dict(e1[0])
    for k, v in e2[0].items():
        d[k] = d.get(k, Fr(0)) + s * v
    return d, e1[1] + s * e2[1]


def scale(e, s):
    return {k: s * v for k, v in e[0].items()}, e[1] * s


def con(expr, sense, rhs):
    """expr (dict, const) sense rhs  ->  (dict, sense, rhs - const)."""
    return (expr[0], sense, Fr(rhs) - expr[1])


def schedule_constraints(knots):
    """Pairwise constraints (3) for a given order of knots (y_expr, f_expr)."""
    cs = []
    for a in range(len(knots)):
        for bidx in range(a + 1, len(knots)):
            ya, fa = knots[a]
            yb, fb = knots[bidx]
            dy = add(yb, ya, -1)
            df = add(fb, fa, -1)
            cs.append(con(dy, '>=', 0))
            cs.append(con(df, '>=', 0))
            for s, c in OMEGA:
                cs.append(con(add(df, scale(dy, -s)), '<=', c))
    return cs


def solve_branches(r, nmodels, shared, known, objective_sign):
    """Enumerate all branches and maximize objective.

    nmodels: 1 or 2.  Variables per model k: b1, b2, f1, f2 (index 4k + ...).
    shared:  set of channels whose unknown schedule is common to both models.
    known:   set of channels whose schedule is known (centered profile).
    other channels: unknown, separate per model.
    objective: sum over models k of objective_sign[k] * (x1 + x2) / 2.
    Returns the exact maximum (None if infeasible).
    """
    nv = 4 * nmodels
    lb = []
    for k in range(nmodels):
        lb += [HALF - r, HALF - r, Fr(-3, 16), Fr(-3, 16)]
    base = []
    for k in range(nmodels):
        for i in range(2):
            base.append(({4 * k + i: 1}, '<=', HALF + r))
            base.append(({4 * k + 2 + i: 1}, '<=', Fr(3, 16)))
    # corners are possible only if |q - 1/2| can reach 1/2
    corner_ok = r + Fr(3, 16) >= HALF
    clip_choices = ['int', 'lo', 'hi'] if corner_ok else ['int']
    best = None
    nbranch = 0
    for clips in product(clip_choices, repeat=2 * nmodels):
        # action expressions
        xs = {}
        cs_clip = []
        for k in range(nmodels):
            for i in range(2):
                q = lin((4 * k + i, 1), (4 * k + 2 + i, 1))
                c = clips[2 * k + i]
                if c == 'int':
                    xs[(k, i)] = q
                    cs_clip.append(con(q, '>=', 0))
                    cs_clip.append(con(q, '<=', 1))
                elif c == 'lo':
                    xs[(k, i)] = lin(0)
                    cs_clip.append(con(q, '<=', 0))
                else:
                    xs[(k, i)] = lin(1)
                    cs_clip.append(con(q, '>=', 1))
        # channel i (into firm i) has input x_j and value f_i
        chan_options = []
        for i in range(2):
            j = 1 - i
            opts = []
            if i in known:
                for segs in product(CENTER_SEGS, repeat=nmodels):
                    cs = []
                    for k in range(nmodels):
                        lo, hi, sl, ic = segs[k]
                        y = xs[(k, j)]
                        f = lin((4 * k + 2 + i, 1))
                        cs.append(con(y, '>=', lo))
                        cs.append(con(y, '<=', hi))
                        cs.append(con(add(f, scale(y, -sl)), '==', ic))
                    opts.append(cs)
            elif i in shared and nmodels == 2:
                pts = [(lin(HALF), lin(0))] + [(xs[(k, j)], lin((4 * k + 2 + i, 1))) for k in range(2)]
                for perm in permutations(range(3)):
                    opts.append(schedule_constraints([pts[p] for p in perm]))
            else:
                per_model = []
                for k in range(nmodels):
                    pts = [(lin(HALF), lin(0)), (xs[(k, j)], lin((4 * k + 2 + i, 1)))]
                    per_model.append([schedule_constraints([pts[p] for p in perm])
                                      for perm in permutations(range(2))])
                for combo in product(*per_model):
                    opts.append([c for cs in combo for c in cs])
            chan_options.append(opts)
        obj_expr = lin(0)
        for k in range(nmodels):
            obj_expr = add(obj_expr, scale(add(xs[(k, 0)], xs[(k, 1)]), Fr(objective_sign[k], 2)))
        for c0 in chan_options[0]:
            for c1 in chan_options[1]:
                nbranch += 1
                st, val, _ = lp_max(nv, base + cs_clip + c0 + c1, obj_expr[0], lb)
                if st == 'opt':
                    val += obj_expr[1]
                    if best is None or val > best:
                        best = val
                assert st != 'unbounded'
    return best, nbranch


def identified_mean_interval(r, known):
    mx, _ = solve_branches(r, 1, set(), known, [1])
    mn, _ = solve_branches(r, 1, set(), known, [-1])
    return -mn, mx


def worst_width(r, audited):
    val, nb = solve_branches(r, 2, set(audited), set(), [1, -1])
    return val, nb


# ------------------------------------------- u(r, A): LP of Section 5 and (6)

def T_map(v, r, A):
    out = []
    for i in range(2):
        j = 1 - i
        out.append(min(Fr(1), 2 * r + psi(v[j], i in A)))
    return out


def u_by_lp(r, A):
    # variables v1, v2, z1, z2 (z_i for the channel into firm i)
    cons = []
    for i in range(2):
        j = 1 - i
        cons.append(({i: 1}, '<=', 1))
        cons.append(({i: 1, 2 + i: -1}, '<=', 2 * r))
        if i in A:
            pieces = OMEGA
        else:
            pieces = [(s, 2 * c) for s, c in OMEGA]   # 2 omega(h/2)
        for s, c in pieces:
            cons.append(({2 + i: 1, j: -s}, '<=', c))
    st, val, x = lp_max(4, cons, {0: 1, 1: 1}, [Fr(0)] * 4)
    assert st == 'opt'
    v = x[:2]
    # certificate: v is a fixed point of T; with the LP optimum this makes it
    # the greatest fixed point (every v' <= T(v') is LP-feasible).
    assert T_map(v, r, A) == v, (r, A, v)
    return v


def u_closed_form(r, nmeasured):
    c = Fr(3, 8) if nmeasured == 0 else Fr(3, 16)
    return min(Fr(1), 8 * r, 2 * r + c)


# ---------------------------------------------------------------- regrets

def regrets(lo, hi, outside=HALF):
    l, h = lo - outside, hi - outside
    a, b = max(Fr(0), -l), max(Fr(0), h)
    pure = min(a, b)
    lot = a * b / (a + b) if a + b > 0 else Fr(0)
    return pure, lot


def lottery_regret_bruteforce(a, b, N=2000):
    """min over p on a grid of max(p a, (1-p) b); grid includes b/(a+b)."""
    grid = [Fr(k, N) for k in range(N + 1)]
    if a + b > 0:
        grid.append(b / (a + b))
    return min(max(p * a, (1 - p) * b) for p in grid)


# ---------------------------------------------------------------- main

def main():
    allok = True

    def check(name, cond):
        nonlocal allok
        allok &= bool(cond)
        print(('ok   ' if cond else 'FAIL ') + name)

    r = Fr(1, 8)
    check('centered measured profile is affine on [0,3/8],[3/8,5/8],[5/8,1]', check_center_segments())

    # 1. six extrema
    expected = {0: (Fr(3, 16), Fr(13, 16)), 1: (Fr(63, 256), Fr(193, 256)), 2: (Fr(9, 32), Fr(23, 32))}
    knownsets = {0: set(), 1: {0}, 2: {0, 1}}
    print('\n1. Identified interval of mean capacity use at t = 1/8, centered history,')
    print('   measured schedules equal to the centered profile (8):')
    for nm in (0, 1, 2):
        lo, hi = identified_mean_interval(r, knownsets[nm])
        print(f'   measured channels {nm}: [{lo}, {hi}]  width {hi - lo}')
        check(f'   extrema for {nm} measured = {expected[nm]}', (lo, hi) == expected[nm])
    lo1b, hi1b = identified_mean_interval(r, {1})
    check('   one measured channel: same interval whichever channel is measured',
          (lo1b, hi1b) == expected[1])

    # 2. worst width over all measured schedules (and over economies)
    print('\n2. Worst width over pairs of compatible economies that share the measured schedules:')
    for A, nm in ((set(), 0), ({0}, 1), ({1}, 1), ({0, 1}, 2)):
        val, nb = worst_width(r, A)
        u = u_by_lp(r, A)
        wu = (u[0] + u[1]) / 2
        print(f'   A = {sorted(A)}: enumerated {val} over {nb} branches; w\'u(r,A) = {wu}; u = {u}')
        check(f'   enumeration equals w\'u for A = {sorted(A)}', val == wu)

    # 3. u and closed form, table widths
    print('\n3. u(r, A) by the LP of Section 5 and closed form u = min(1, 8r, 2r + c):')
    u0 = u_by_lp(r, set())
    u2 = u_by_lp(r, {0, 1})
    u1 = u_by_lp(r, {0})
    print(f'   u(1/8, none) = {u0}, u(1/8, one) = {u1}, u(1/8, both) = {u2}')
    check('   u(1/8, none) = (5/8, 5/8) = closed form', u0 == [Fr(5, 8)] * 2 and u0[0] == u_closed_form(r, 0))
    check('   u(1/8, both) = (7/16, 7/16) = closed form', u2 == [Fr(7, 16)] * 2 and u2[0] == u_closed_form(r, 2))
    check('   u(1/8, one) = (7/16, 37/64) (measured channel into firm 1)', u1 == [Fr(7, 16), Fr(37, 64)])
    widths = {0: (u0[0] + u0[1]) / 2, 1: (u1[0] + u1[1]) / 2, 2: (u2[0] + u2[1]) / 2}
    check('   widths 5/8, 65/128, 7/16', [widths[0], widths[1], widths[2]] == [Fr(5, 8), Fr(65, 128), Fr(7, 16)])

    # 4. Table 1 and Section 1
    print('\n4. Table 1 and Section 1:')
    table = {0: (Fr(3, 16), Fr(13, 16), Fr(5, 8), Fr(5, 32)),
             1: (Fr(63, 256), Fr(193, 256), Fr(65, 128), Fr(65, 512)),
             2: (Fr(9, 32), Fr(23, 32), Fr(7, 16), Fr(7, 64))}
    for nm in (0, 1, 2):
        lo, hi = Fr(1, 2) - widths[nm] / 2, Fr(1, 2) + widths[nm] / 2
        pure, lot = regrets(lo, hi)
        print(f'   {nm} measured: means [{lo}, {hi}], width {hi - lo}, pure regret {pure}, lottery regret {lot}')
        check(f'   row {nm} of the table', (lo, hi, hi - lo, lot) == table[nm])
        check(f'   pure regret = half width, lottery = quarter width (row {nm})',
              pure == (hi - lo) / 2 and lot == (hi - lo) / 4)
        a = b = (hi - lo) / 2
        check(f'   lottery regret agrees with a grid search over adoption probabilities (row {nm})',
              lottery_regret_bruteforce(a, b) == lot)
    check('   Section 1: guaranteed error 5/16 = half of 5/8', widths[0] / 2 == Fr(5, 16))
    check('   Section 1: worst error after both audits 7/32 = half of 7/16', widths[2] / 2 == Fr(7, 32))

    # 5. purchase decision
    print('\n5. Purchase decision (each audit 1/50, pilot at 1/16 costs 1/25):')
    pilot_r = Fr(1, 16)
    best = None
    rows = []
    for pilot in (False, True):
        for A in (set(), {0}, {1}, {0, 1}):
            rr = pilot_r if pilot else r
            u = u_by_lp(rr, A)
            d = (u[0] + u[1]) / 2
            val, _ = worst_width(rr, A)
            assert val == d
            cost = (Fr(1, 25) if pilot else 0) + Fr(1, 50) * len(A)
            reg = d / 4
            rows.append((pilot, sorted(A), d, cost, reg, cost + reg))
            print(f'   pilot={pilot!s:5} audits={sorted(A)!s:7} width {d!s:7} cost {cost!s:5} '
                  f'regret {reg!s:7} total {cost + reg} (~{float(cost + reg):.6f})')
    tot = {(p, tuple(a)): t for p, a, d, c, g, t in rows}
    wid = {(p, tuple(a)): d for p, a, d, c, g, t in rows}
    cst = {(p, tuple(a)): c for p, a, d, c, g, t in rows}
    check('   pilot alone gives width 1/2', wid[(True, ())] == Fr(1, 2))
    check('   both audits give 7/16 at cost 1/25', wid[(False, (0, 1))] == Fr(7, 16) and cst[(False, (0, 1))] == Fr(1, 25))
    feasible = [c for k, c in cst.items() if wid[k] <= Fr(1, 2)]
    check('   tolerance 1/2 costs exactly 1/25 (a single audit gives 65/128 > 1/2)',
          min(feasible) == Fr(1, 25) and wid[(False, (0,))] == Fr(65, 128))
    m = min(tot.values())
    argmin = sorted(k for k, v in tot.items() if v == m)
    print(f'   minimizers of cost + regret: {argmin}')
    check('   minimizers are exactly a pilot plus one audit', argmin == [(True, (0,)), (True, (1,))])
    check('   width with pilot plus one audit is 43/128', wid[(True, (0,))] == Fr(43, 128))
    net = tot[(False, ())] - m
    print(f'   net improvement {net}')
    check('   net improvement = 5/32 - 43/512 - 3/50 = 157/12800',
          net == Fr(5, 32) - Fr(43, 512) - Fr(3, 50) == Fr(157, 12800))

    # 6. contraction
    print('\n6. Uniqueness:')
    check('   largest slope of omega is 3/4 < 1 = m_i, so best responses contract by 3/4 in the sup norm',
          max(s for s, c in OMEGA) == Fr(3, 4))

    print('\nRESULT: PASS' if allok else '\nRESULT: FAIL')


if __name__ == '__main__':
    main()
