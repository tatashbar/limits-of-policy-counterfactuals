"""Second, independent check of the two-firm example of Section 11 with the
z3 optimizer (exact rational arithmetic), this time over ALL feasible
histories, not only the centered one.

Two firms, c_i(x) = x, L_i = 1, one historical rule at distance r from the
target, omega(h) = min(3h/4, 3/16).  The historical profile z and prices p
are free (common to both economies), as are the direct returns at the
history and the target (|b_i(t) - b_i(h)| <= r), the unknown spillover
schedules, and the equilibrium selected at the target (any equilibrium).
Schedules of measured channels are common to the two economies; the others
may differ.  An admissible schedule through finitely many knots exists iff
every pair of knots satisfies 0 <= f' - f <= omega(y' - y) for y <= y'
(knot (1/2, 0) included): the envelope min_k {f_k + omega((y - y_k)_+)}
is then admissible and passes through all knots.

We maximize the difference in mean capacity use at the target between the
two economies.  Theorem 3 predicts sup = w'u(r, A); the value is compared
with u from the fixed-point equation (6) solved exactly.
"""
from fractions import Fraction as Fr
import z3

OM = [(Fr(3, 4), Fr(0)), (Fr(0), Fr(3, 16))]


def Q(x):
    return z3.RealVal(str(x))


def omega_le(df, dy):
    """df <= omega(dy) for omega = min of affine pieces."""
    return z3.And([df <= Q(s) * dy + Q(c) for s, c in OM])


def knots_ok(knots):
    cs = []
    for a in range(len(knots)):
        for b in range(a + 1, len(knots)):
            ya, fa = knots[a]
            yb, fb = knots[b]
            cs.append(z3.Implies(ya <= yb, z3.And(fb - fa >= 0, omega_le(fb - fa, yb - ya))))
            cs.append(z3.Implies(yb <= ya, z3.And(fa - fb >= 0, omega_le(fa - fb, ya - yb))))
    return cs


def clip_eq(x, q):
    return z3.Or(z3.And(x == 0, q <= 0), z3.And(x >= 0, x <= 1, x == q), z3.And(x == 1, q >= 1))


def worst_width(r, A):
    o = z3.Optimize()
    z = [z3.Real(f'z{i}') for i in range(2)]
    p = [z3.Real(f'p{i}') for i in range(2)]
    x = [[z3.Real(f'x{k}{i}') for i in range(2)] for k in range(2)]
    b0 = [[z3.Real(f'b0{k}{i}') for i in range(2)] for k in range(2)]
    bt = [[z3.Real(f'bt{k}{i}') for i in range(2)] for k in range(2)]
    g = [[z3.Real(f'g{k}{i}') for i in range(2)] for k in range(2)]   # F_i at history input
    f = [[z3.Real(f'f{k}{i}') for i in range(2)] for k in range(2)]   # F_i at target input
    half = Q(Fr(1, 2))
    for i in range(2):
        o.add(z[i] >= 0, z[i] <= 1)
        o.add(clip_eq(z[i], p[i]))
    for k in range(2):
        for i in range(2):
            j = 1 - i
            o.add(p[i] == b0[k][i] + g[k][i])
            o.add(bt[k][i] - b0[k][i] <= Q(r), b0[k][i] - bt[k][i] <= Q(r))
            o.add(clip_eq(x[k][i], bt[k][i] + f[k][i]))
    for i in range(2):
        j = 1 - i
        if i in A:
            o.add(g[0][i] == g[1][i])
            kn = [(half, Q(0)), (z[j], g[0][i]), (x[0][j], f[0][i]), (x[1][j], f[1][i])]
            o.add(knots_ok(kn))
        else:
            for k in range(2):
                kn = [(half, Q(0)), (z[j], g[k][i]), (x[k][j], f[k][i])]
                o.add(knots_ok(kn))
    obj = (x[0][0] + x[0][1] - x[1][0] - x[1][1]) / 2
    h = o.maximize(obj)
    assert o.check() == z3.sat
    v = o.upper(h)
    return Fr(str(v.as_fraction())) if hasattr(v, 'as_fraction') else Fr(str(v))


def omega(h):
    return min(s * h + c for s, c in OM)


def u_fixed_point(r, A):
    """Greatest fixed point of (6) for two reciprocal channels, exactly.

    Iteration from 1 decreases to the greatest fixed point; when it does not
    stop in finitely many steps, the limit is on the first (linear) piece of
    every psi and solves the linear system; we solve every combination of
    pieces and keep the greatest exact fixed point that the iteration
    bounds from above."""
    def psi(h, i):
        return omega(h) if i in A else 2 * omega(h / 2)

    def T(v):
        return [min(Fr(1), 2 * r + psi(v[1 - i], i)) for i in range(2)]
    # candidates: each row either 1, or 2r + piece(v_j)
    pieces = {i: (OM if i in A else [(s, 2 * c) for s, c in OM]) for i in range(2)}
    cands = []
    for c0 in ['one'] + pieces[0]:
        for c1 in ['one'] + pieces[1]:
            # solve v0 = rhs0(v1), v1 = rhs1(v0)
            def coef(cc):
                if cc == 'one':
                    return Fr(0), Fr(1)
                s, c = cc
                return s, 2 * r + c
            s0, k0 = coef(c0)
            s1, k1 = coef(c1)
            det = 1 - s0 * s1
            if det == 0:
                continue
            v0 = (k0 + s0 * k1) / det
            v1 = k1 + s1 * v0
            v = [v0, v1]
            if all(0 <= t <= 1 for t in v) and T(v) == v:
                cands.append(v)
    best = max(cands, key=lambda v: (v[0] + v[1], v))
    for v in cands:
        assert v[0] <= best[0] and v[1] <= best[1]
    return best


def main():
    ok = True
    cases = []
    for r in (Fr(1, 32), Fr(1, 16), Fr(1, 8), Fr(3, 16), Fr(1, 4), Fr(5, 16), Fr(3, 8), Fr(1, 2)):
        for A in ((), (0,), (0, 1)):
            cases.append((r, A))
    for r, A in cases:
        val = worst_width(r, set(A))
        u = u_fixed_point(r, set(A))
        wu = (u[0] + u[1]) / 2
        good = val == wu
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} r = {r!s:5} measured {list(A)!s:7} z3 sup over all histories {val!s:8} w'u = {wu}")
    print('RESULT: PASS' if ok else 'RESULT: FAIL')


if __name__ == '__main__':
    main()
