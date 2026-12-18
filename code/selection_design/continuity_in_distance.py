"""Continuity of the worst width in the distance: alpha u(r, A) <= u(alpha r, A) <= u(r, A).

Proposition 6 of the paper (the width at vanishing distance), part (i), as strengthened in version 2.0: for a fixed audit set A
the worst-case width vector u(r, A) is continuous in the distance r, and for 0 < alpha < 1
    alpha u(r, A) <= u(alpha r, A) <= u(r, A)   in every coordinate.
Tested in exact rational arithmetic on 60 random instances (two or three players, one or two
incoming channels per player, concave polygonal moduli, some with a cap, random audit sets),
at r in {1/64, 1/16, 1/8, 1/3} and alpha in {1/4, 1/2, 9/10, 99/100}: u is computed as the
unique maximizer of sum(v) over {v in [0,1]^n : v <= T_{r,A}(v)} (the linear program of
Section 5, "A sharp bound on disagreement"), solved with z3 over the rationals, and certified as a
fixed point of the width map T_{r,A}.
Needs z3-solver.

Run from the repository root:  python3 -I -B code/selection_design/continuity_in_distance.py
"""
from fractions import Fraction as Fr
import random
import z3

random.seed(20261218)
ok = True


def to_fr(v):
    v = v.as_fraction() if hasattr(v, 'as_fraction') else v
    return Fr(v.numerator, v.denominator)


def psi(pieces, audited, x):
    """pieces: list of (slope, intercept) of a concave polygonal modulus omega = min of pieces (with omega(0)=0)."""
    if audited:
        return min(a * x + b for a, b in pieces)
    return min(2 * (a * x / 2 + b) for a, b in pieces)


def T(inst, r, A, v):
    n = inst['n']
    out = []
    for i in range(n):
        s = 2 * inst['L'][i] * r
        for e in inst['E'][i]:
            y = sum(inst['a'][e][j] * v[j] for j in range(n))
            s += psi(inst['pieces'][e], e in A, y)
        out.append(min(Fr(1), s / inst['m'][i]))
    return out


def u_exact(inst, r, A):
    n = inst['n']
    opt = z3.Optimize()
    v = [z3.Real('v%d' % i) for i in range(n)]
    zs = {}
    for i in range(n):
        opt.add(v[i] >= 0, v[i] <= 1)
        terms = []
        for e in inst['E'][i]:
            z = z3.Real('z%d' % e)
            zs[e] = z
            y = z3.Sum([z3.RealVal(str(inst['a'][e][j])) * v[j] for j in range(n)])
            opt.add(z >= 0)
            for a, b in inst['pieces'][e]:
                if e in A:
                    opt.add(z <= z3.RealVal(str(a)) * y + z3.RealVal(str(b)))
                else:
                    opt.add(z <= z3.RealVal(str(a)) * y + z3.RealVal(str(2 * b)))
            terms.append(z)
        opt.add(z3.RealVal(str(inst['m'][i])) * v[i] <= z3.RealVal(str(2 * inst['L'][i] * r)) + z3.Sum(terms + [z3.RealVal(0)]))
    opt.maximize(z3.Sum(v))
    assert opt.check() == z3.sat
    mdl = opt.model()
    u = [to_fr(mdl.eval(x, model_completion=True)) for x in v]
    assert T(inst, r, A, u) == u, 'not a fixed point'
    return u


def random_instance():
    n = random.choice([2, 3])
    E, a, pieces = [], [], []
    e = 0
    for i in range(n):
        k = random.choice([1, 1, 2])
        Ei = []
        for _ in range(k):
            w = [Fr(random.randint(0, 4)) if j != i else Fr(0) for j in range(n)]
            if sum(w) == 0:
                w[(i + 1) % n] = Fr(1)
            s = sum(w)
            a.append([x / s for x in w])
            slopes = sorted([Fr(random.randint(1, 12), 8) for _ in range(random.choice([1, 2, 3]))], reverse=True)
            # concave piecewise-linear modulus through 0: lines meeting at sorted breakpoints
            pcs = []
            bp = [Fr(0)] + sorted(Fr(random.randint(1, 15), 16) for _ in range(len(slopes) - 1))
            val = Fr(0)
            for idx, sl in enumerate(slopes):
                pcs.append((sl, val - sl * bp[idx]))
                if idx + 1 < len(slopes):
                    val = val + sl * (bp[idx + 1] - bp[idx])
            if random.random() < 0.3:
                pcs.append((Fr(0), val + slopes[-1] * Fr(random.randint(1, 4), 16)))  # a cap
            pieces.append(pcs)
            Ei.append(e)
            e += 1
        E.append(Ei)
    m = [Fr(random.randint(2, 8), 4) for _ in range(n)]
    L = [Fr(random.randint(0, 6), 4) for _ in range(n)]
    return {'n': n, 'E': E, 'a': a, 'pieces': pieces, 'm': m, 'L': L, 'ne': e}


print('Continuity of u(r,A) in r')
count = 0
for trial in range(60):
    inst = random_instance()
    A = {e for e in range(inst['ne']) if random.random() < 0.5}
    for r in [Fr(1, 64), Fr(1, 16), Fr(1, 8), Fr(1, 3)]:
        ur = u_exact(inst, r, A)
        for alpha in [Fr(1, 4), Fr(1, 2), Fr(9, 10), Fr(99, 100)]:
            ua = u_exact(inst, alpha * r, A)
            lhs = [alpha * x for x in ur]
            if not (all(l <= y for l, y in zip(lhs, ua)) and all(y <= x for y, x in zip(ua, ur))):
                ok = False
                print('FAIL', trial, r, alpha, ur, ua)
            count += 1
print('  %d (instance, r, alpha) triples: alpha*u(r) <= u(alpha r) <= u(r) held in every coordinate' % count)
print('RESULT: PASS' if ok else 'RESULT: FAIL')
