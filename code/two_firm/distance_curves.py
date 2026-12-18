"""Figure 1 (Section 11): the two distance curves of mean-output width.

No audits: w'u = min(1, 8r, 2r + 3/8); both audits: min(1, 8r, 2r + 3/16).
At 65 distances r = k/128, k = 0..64, for each curve (130 points) we compare
 (a) the closed form, (b) the greatest fixed point of (6) solved exactly, and
 (c) an independent z3 maximization over all histories, economies and
     schedules of the difference in mean capacity use (as in
     code/two_firm/all_histories.py).
We also check the kinks visible in the figure: no audits 1/2 at r = 1/16 and
1 from r = 5/16; both audits 1/4 at r = 1/32 and 1 from r = 13/32.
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


def closed(r, c):
    return min(Fr(1), 8 * r, 2 * r + c)


def main():
    ok = True
    for name, A, c in (('no audits', set(), Fr(3, 8)), ('both audits', {0, 1}, Fr(3, 16))):
        bad = 0
        for k in range(65):
            r = Fr(k, 128)
            u = u_fixed_point(r, A)
            wu = (u[0] + u[1]) / 2
            zv = worst_width(r, A)
            if not (wu == closed(r, c) == zv):
                bad += 1
                print('FAIL', name, r, wu, closed(r, c), zv)
        print(f"{'ok  ' if bad == 0 else 'FAIL'} {name}: 65 points, closed form = fixed point of (6) = z3 maximum")
        ok &= bad == 0
    kinks = [(closed(Fr(1, 16), Fr(3, 8)), Fr(1, 2)), (closed(Fr(5, 16), Fr(3, 8)), Fr(1)),
             (closed(Fr(1, 32), Fr(3, 16)), Fr(1, 4)), (closed(Fr(13, 32), Fr(3, 16)), Fr(1)),
             (closed(Fr(1, 8), Fr(3, 8)), Fr(5, 8)), (closed(Fr(1, 8), Fr(3, 16)), Fr(7, 16))]
    kok = all(a == b for a, b in kinks)
    # curves coincide exactly on [0, 1/32] and differ after
    coincide = all(closed(Fr(k, 1024), Fr(3, 8)) == closed(Fr(k, 1024), Fr(3, 16)) for k in range(33))
    differ = all(closed(Fr(k, 1024), Fr(3, 8)) > closed(Fr(k, 1024), Fr(3, 16)) for k in range(33, 416))
    print(f"{'ok  ' if kok else 'FAIL'} kinks and marked values of Figure 1")
    print(f"{'ok  ' if coincide and differ else 'FAIL'} curves coincide exactly for r <= 1/32 and differ for 1/32 < r < 13/32")
    ok &= kok and coincide and differ
    print('RESULT: PASS' if ok else 'RESULT: FAIL')


if __name__ == '__main__':
    main()
