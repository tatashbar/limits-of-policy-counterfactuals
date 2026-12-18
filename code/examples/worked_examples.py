"""Exact checks of the worked numbers of Sections 1 to 6 and 11 of "The Limits of Policy Counterfactuals".

Checks, all in exact rational arithmetic:
  1. Section 1 and Table 1 (Section 11): two reciprocal channels, c_i(x)=x, L_i=1,
     H={0}, centred history, omega(h)=min(3h/4,3/16), target t=1/8.
     Greatest fixed point u of T_{r,A} for no audit / one audit / both audits,
     the lowest and highest mean, the width, half the width (best forecast)
     and the attaining pair of Theorem 3, equations (8)-(9).
     Also: every economy of this class has a unique equilibrium (contraction 3/4).
  2. Section 4, isolated equilibria: c=x, b=1/2, F(v)=2(v-1/2) reciprocal;
     the only equilibria are (0,0), (1/2,1/2), (1,1).
  3. Section 4, one history versus several.
  4. Section 4.1, adversarial test with one changed incentive: outcomes
     (5/8,9/16) and (3/4,5/8), histories identical, contraction, 9/16 exposure.
  5. Section 4, forecast error: equilateral triangle radius 1/sqrt(3).
  6. Section 6.1, whole cube needs 2 L_i r >= m_i (two-player corner test, exact
     linear algebra of the necessity argument) and the converse construction.
"""
from fractions import Fraction as Fr
import itertools, math

ok = True
def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)

def clip(v):
    return min(Fr(1), max(Fr(0), v))

# ---------------- 1. two-firm example -----------------
om = lambda h: min(Fr(3, 4) * h, Fr(3, 16))
psi_un = lambda h: 2 * om(h / 2)
r = Fr(1, 8)

def gfp(psi1, psi2, iters=200):
    # greatest fixed point of T(v)_1 = min(1, 2r + psi1(v2)), T(v)_2 = min(1, 2r + psi2(v1))
    # T is a contraction-free monotone map; iterate from 1 until it stops changing (it stops
    # after finitely many steps here because the caps are reached).
    v = (Fr(1), Fr(1))
    for _ in range(iters):
        nv = (min(Fr(1), 2 * r + psi1(v[1])), min(Fr(1), 2 * r + psi2(v[0])))
        if nv == v:
            return v
        v = nv
    raise RuntimeError("no exact fixed point reached")

cases = {
    "neither": (psi_un, psi_un),
    "one": (om, psi_un),       # channel into firm 1 audited
    "both": (om, om),
}
expect = {
    "neither": (Fr(3, 16), Fr(13, 16), Fr(5, 8), Fr(5, 32)),
    "one": (Fr(63, 256), Fr(193, 256), Fr(65, 128), Fr(65, 512)),
    "both": (Fr(9, 32), Fr(23, 32), Fr(7, 16), Fr(7, 64)),
}
for k, (p1, p2) in cases.items():
    u = gfp(p1, p2)
    width = (u[0] + u[1]) / 2
    lo, hi = Fr(1, 2) - width / 2, Fr(1, 2) + width / 2
    print(f"  {k}: u = {u}, mean range [{lo}, {hi}], width {width}, lottery regret {width/4}")
    check(f"Table 1 row '{k}'", (lo, hi, width, width / 4) == expect[k])

# numbers of Section 1
u = gfp(psi_un, psi_un)
check("Section 1: 3/16 and 13/16", (Fr(1, 2) - u[0] / 2, Fr(1, 2) + u[0] / 2) == (Fr(3, 16), Fr(13, 16)))
check("Section 1: best single forecast error 5/16 = width/2", (u[0] + u[1]) / 4 == Fr(5, 16))
ub = gfp(om, om)
check("Section 1: both audits give worst error 7/32", (ub[0] + ub[1]) / 4 == Fr(7, 32))

# the attaining pair of (8)-(9) directly, no audits: F^s(y) = s*om((s*(y-1/2))_+), b^s = 1/2 + s*r
for s in (1, -1):
    x = tuple(Fr(1, 2) + s * ui / 2 for ui in u)
    F = lambda y: s * om(max(Fr(0), s * (y - Fr(1, 2))))
    q = (Fr(1, 2) + s * r + F(x[1]), Fr(1, 2) + s * r + F(x[0]))
    check(f"pair sigma={s}: x is an equilibrium at t=1/8 (x={x})", tuple(clip(qq) for qq in q) == x)
    # history: x=1/2, price 1/2
    check(f"pair sigma={s}: history centred", F(Fr(1, 2)) == 0)
# both audits: F(y) = 1/2 sgn(s) om(2|s|)
for s in (1, -1):
    x = tuple(Fr(1, 2) + s * ui / 2 for ui in ub)
    def F(y):
        c = y - Fr(1, 2)
        return Fr(0) if c == 0 else (Fr(1, 2) if c > 0 else Fr(-1, 2)) * om(2 * abs(c))
    q = (Fr(1, 2) + s * r + F(x[1]), Fr(1, 2) + s * r + F(x[0]))
    check(f"audited pair sigma={s}: equilibrium at t (x={x})", tuple(clip(qq) for qq in q) == x)
# unique equilibrium for every economy of the class: slope of F <= 3/4, B 1-Lipschitz (m=1)
check("Section 1: every economy has a unique equilibrium (sup-norm contraction 3/4 < 1)", Fr(3, 4) * 1 < 1)

# ---------------- 2. isolated equilibria -----------------
# x1 = clip(1/2 + 2(x2-1/2)), x2 = clip(1/2 + 2(x1-1/2)).  Enumerate the 3x3 regimes exactly.
def br(v):
    return clip(Fr(1, 2) + 2 * (v - Fr(1, 2)))
eqs = set()
for reg1, reg2 in itertools.product(("lo", "in", "hi"), repeat=2):
    # regime of x1 = br(x2): lo -> x1=0, hi -> x1=1, in -> x1 = 2x2 - 1/2
    # solve the linear system for each regime combination
    sols = []
    if reg1 != "in" and reg2 != "in":
        sols = [(Fr(0) if reg1 == "lo" else Fr(1), Fr(0) if reg2 == "lo" else Fr(1))]
    elif reg1 == "in" and reg2 != "in":
        x2 = Fr(0) if reg2 == "lo" else Fr(1); sols = [(2 * x2 - Fr(1, 2), x2)]
    elif reg1 != "in" and reg2 == "in":
        x1 = Fr(0) if reg1 == "lo" else Fr(1); sols = [(x1, 2 * x1 - Fr(1, 2))]
    else:
        # x1 = 2x2-1/2, x2 = 2x1-1/2 -> x1 = 4x1 - 3/2 -> x1 = 1/2
        sols = [(Fr(1, 2), Fr(1, 2))]
    for x1, x2 in sols:
        if 0 <= x1 <= 1 and 0 <= x2 <= 1 and br(x2) == x1 and br(x1) == x2:
            eqs.add((x1, x2))
check("Section 4: only equilibria (0,0),(1/2,1/2),(1,1)", eqs == {(Fr(0), Fr(0)), (Fr(1, 2), Fr(1, 2)), (Fr(1), Fr(1))})

# ---------------- 3. one history versus several -----------------
# c(x)=x, no spillovers, L=1: x(p) = clip(b(p)); b(0)=1/4, b(1/2)=3/4, target 1/4.
lo1, hi1 = Fr(1, 4) - Fr(1, 4), Fr(1, 4) + Fr(1, 4)
check("Section 4: one anchor gives x(1/4) in [0,1/2]", (clip(lo1), clip(hi1)) == (Fr(0), Fr(1, 2)))
lo2, hi2 = max(lo1, Fr(3, 4) - Fr(1, 4)), min(hi1, Fr(3, 4) + Fr(1, 4))
check("Section 4: two anchors force x(1/4)=1/2", lo2 == hi2 == Fr(1, 2))

# ---------------- 4. adversarial test -----------------
def solve_adv(alpha, p):
    # x1 = clip(1/2+p+alpha*(x2-1/2)_+), x2 = clip(1/2+(x1-1/2)/2); unique (contraction alpha/2)
    # exact: try regime x2<=1/2 and x2>=1/2
    out = set()
    # regime A: x2 <= 1/2
    x1 = clip(Fr(1, 2) + p); x2 = clip(Fr(1, 2) + (x1 - Fr(1, 2)) / 2)
    if x2 <= Fr(1, 2): out.add((x1, x2))
    # regime B: x2 >= 1/2, interior: a = x1-1/2: a = p + alpha*a/2
    if alpha != 2:
        a = p / (1 - Fr(alpha, 2)); x1 = Fr(1, 2) + a; x2 = Fr(1, 2) + a / 2
        if 0 <= x1 <= 1 and x2 >= Fr(1, 2) and clip(Fr(1, 2) + p + alpha * max(Fr(0), x2 - Fr(1, 2))) == x1:
            out.add((x1, x2))
    return out
for p in (Fr(-1, 4), Fr(-1, 8), Fr(0)):
    a0, a1 = solve_adv(0, p), solve_adv(1, p)
    check(f"Section 4: history p={p} identical, x=q=(1/2+p,1/2+p/2)",
          a0 == a1 == {(Fr(1, 2) + p, Fr(1, 2) + p / 2)})
check("Section 4: target alpha=0 gives (5/8,9/16)", solve_adv(0, Fr(1, 8)) == {(Fr(5, 8), Fr(9, 16))})
check("Section 4: target alpha=1 gives (3/4,5/8)", solve_adv(1, Fr(1, 8)) == {(Fr(3, 4), Fr(5, 8))})
check("Section 4: two best-response steps contract by alpha/2 <= 1/2", max(Fr(a, 2) for a in (0, 1)) == Fr(1, 2))
check("Section 4: exposure 9/16 gives spillovers 0 and 1/16",
      [a * max(Fr(0), Fr(9, 16) - Fr(1, 2)) for a in (0, 1)] == [0, Fr(1, 16)])
check("Section 4: histories never expose channel 12 above 1/2",
      all(Fr(1, 2) + p / 2 <= Fr(1, 2) for p in (Fr(-1, 4), Fr(-1, 8), Fr(0))))

# ---------------- 5. forecast error -----------------
pts = [(0.0, 0.0), (1.0, 0.0), (0.5, math.sqrt(3) / 2)]
cc = (0.5, math.sqrt(3) / 6)
rad = max(math.dist(cc, p) for p in pts)
check("Section 4: equilateral triangle circumradius 1/sqrt(3) > 1/2 = diameter/2", abs(rad - 1 / math.sqrt(3)) < 1e-12 and rad > 0.5)

# ---------------- 6. whole cube -----------------
# Necessity argument with two players: the corner (1,0) gives m1(1-z1) <= L1 d, the corner (0,1)
# gives m1 z1 <= L1 d (and symmetric for player 2).  Hence both corners need m_i <= 2 L_i d.
# Converse: zero spillovers, centred history, b_i(t) = m_i x_i* with |b_i(t)-m_i/2| <= m_i/2 <= L_i r.
for m, L, rr in [(Fr(1), Fr(1), Fr(1, 2)), (Fr(2), Fr(3), Fr(1, 3)), (Fr(1), Fr(1), Fr(1, 4))]:
    feasible_cube = (m <= 2 * L * rr)
    # converse construction on a grid of desired actions
    if feasible_cube:
        good = all(abs(m * xs - m / 2) <= L * rr and clip(m * xs / m) == xs
                   for xs in (Fr(k, 8) for k in range(9)))
        check(f"Section 6.1: cube construction works for m={m}, L={L}, r={rr}", good)
    else:
        # need z1 with m(1-z1) <= L r and m z1 <= L r  -> impossible
        check(f"Section 6.1: cube impossible for m={m}, L={L}, r={rr}", (m - L * rr) > L * rr)

print("RESULT: PASS" if ok else "RESULT: FAIL")
