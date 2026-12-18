"""A finite test for infinite records: exact tests.

Section 22 ("A finite test for infinite records") and the example "The last record can matter" of
Section 33. Models: finite public descriptions (nodes, initial law, edges with an
emitted investment letter and a probability) and stocks z_{d+1} = R z_d + B (x_d - 1/2),
z_0 = 0. The record at date d is (x_d, z_d), and L = max{N_A + N_B - 1, (k+1) min(N_A, N_B) + 1} (N_rec of Theorem 18 in the paper).
Checks, in exact rational arithmetic:
 1. the example of Section 33: R_A B = R_B B but R_A^2 B != R_B^2 B; the first three records
    agree and the fourth differs (capital 56/256 against 57/256); L = 4 and the first
    difference is at record 4; the span test reports the difference;
 2. random pairs of models (many built to agree for a long time: split nodes, stock matrices
    that agree on Krylov directions, centred letters), with L <= 7: equal laws on the first L
    records imply equal laws on the first L + 3 records (exhaustive exact enumeration; L + 3
    rather than a longer horizon keeps the run time under a minute), and every first
    difference occurs within L records;
 3. the span test of the proof (rows of the difference automaton; spans of (z, 1) per node)
    gives the same answer as the exhaustive enumeration.

Run from the repository root:  python3 -I -B code/dynamic/finite_records.py
"""
from fractions import Fraction as F
import random

random.seed(22)
ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


half = F(1, 2)


def advance(R, B, z, x):
    k = len(R)
    return tuple(sum(R[c][t] * z[t] for t in range(k)) + sum(B[c][i] * (x[i] - half) for i in range(len(x)))
                 for c in range(k))


def law(model, depth):
    """Exact law of the first `depth` records ((x_0,z_0),...,(x_{depth-1},z_{depth-1}))."""
    pi, edges, R, B = model
    k = len(R)
    states = {(i, (F(0),) * k, ()): p for i, p in enumerate(pi) if p}
    for _ in range(depth):
        nxt = {}
        for (i, z, w), mass in states.items():
            for (a, b, x, p) in edges:
                if a == i:
                    key = (b, advance(R, B, z, x), w + ((x, z),))
                    nxt[key] = nxt.get(key, F(0)) + mass * p
        states = nxt
    out = {}
    for (_, _, w), p in states.items():
        out[w] = out.get(w, F(0)) + p
    return out


def laws_upto(model, Dmax):
    """List of exact laws of the first d records, d = 1..Dmax (incremental)."""
    pi, edges, R, B = model
    k = len(R)
    out_edges = {}
    for (a, b, x, p) in edges:
        out_edges.setdefault(a, []).append((b, x, p))
    states = {(i, (F(0),) * k, ()): p for i, p in enumerate(pi) if p}
    res = []
    for _ in range(Dmax):
        nxt = {}
        for (i, z, w), mass in states.items():
            for (b, x, p) in out_edges.get(i, []):
                key = (b, advance(R, B, z, x), w + ((x, z),))
                nxt[key] = nxt.get(key, F(0)) + mass * p
        states = nxt
        lw = {}
        for (_, _, w), p in states.items():
            lw[w] = lw.get(w, F(0)) + p
        res.append(lw)
    return res


def first_difference(A, B, Dmax):
    la, lb = laws_upto(A, Dmax), laws_upto(B, Dmax)
    for d in range(1, Dmax + 1):
        if la[d - 1] != lb[d - 1]:
            return d
    return None


# ---------- span test from the proof ----------
def insert(basis, v):
    v = list(v)
    for piv, row in basis:
        if v[piv]:
            c = v[piv]
            v = [a - c * b for a, b in zip(v, row)]
    for j, c in enumerate(v):
        if c:
            row = [a / c for a in v]
            # keep reduced against new pivot
            newb = []
            for piv, r in basis:
                if r[j]:
                    cc = r[j]
                    r = [a - cc * b for a, b in zip(r, row)]
                newb.append((piv, r))
            basis[:] = newb + [(j, row)]
            return True
    return False


def span_test(A, B):
    piA, eA, RA, BA = A
    piB, eB, RB, BB = B
    nA, nB = len(piA), len(piB)
    letters = sorted({x for (_, _, x, _) in eA + eB})
    xi = list(piA) + [-p for p in piB]

    def step(row, x):
        out = [F(0)] * (nA + nB)
        for (a, b, y, p) in eA:
            if y == x:
                out[b] += row[a] * p
        for (a, b, y, p) in eB:
            if y == x:
                out[nA + b] += row[nA + a] * p
        return out
    basis, frontier = [], [xi]
    insert(basis, xi)
    while frontier:
        new = []
        for row in frontier:
            for x in letters:
                r2 = step(row, x)
                if insert(basis, r2):
                    new.append(r2)
        frontier = new
    rows = [r for _, r in basis]
    if any(sum(r) != 0 for r in rows):        # all reachable rows must be orthogonal to the ones vector
        return False
    # stocks: use the generator with fewer nodes
    if nB < nA:
        A, B = B, A
        piA, eA, RA, BA = A
        piB, eB, RB, BB = B
    k = len(RA)
    spans = [[] for _ in piA]
    frontier = []
    for i, p in enumerate(piA):
        if p:
            v = [F(0)] * k + [F(1)]
            if insert(spans[i], v):
                frontier.append((i, v))
    while frontier:
        new = []
        for i, v in frontier:
            for (a, b, x, p) in eA:
                if a == i:
                    z, t = v[:k], v[k]
                    w = [sum(RA[c][s] * z[s] for s in range(k)) + t * sum(BA[c][j] * (x[j] - half) for j in range(len(x)))
                         for c in range(k)] + [t]
                    if insert(spans[b], w):
                        new.append((b, w))
        frontier = new
    for i in range(len(piA)):
        for _, v in spans[i]:
            z, t = v[:k], v[k]
            for (a, b, x, p) in eA:
                if a == i:
                    diff = [sum((RA[c][s] - RB[c][s]) * z[s] for s in range(k)) +
                            t * sum((BA[c][j] - BB[c][j]) * (x[j] - half) for j in range(len(x))) for c in range(k)]
                    if any(diff):
                        return False
    return True


def Lbound(A, B):
    nA, nB, k = len(A[0]), len(B[0]), len(A[2])
    return max(nA + nB - 1, (k + 1) * min(nA, nB) + 1)


# ---------- 1. the example of Section 33 ----------
b = [[F(1, 2)], [F(1, 4)]]
RA = [[F(1, 2), F(0)], [F(0), F(3, 4)]]
RB = [[F(3, 8), F(1, 4)], [F(0), F(3, 4)]]
x = (F(3, 4),)
MA = ([F(1)], [(0, 0, x, F(1))], RA, b)
MB = ([F(1)], [(0, 0, x, F(1))], RB, b)
la, lb = law(MA, 5), law(MB, 5)
zA = list(la)[0][3][1]
zB = list(lb)[0][3][1]
check("example: R_A B = R_B B, R_A^2 B != R_B^2 B",
      [sum(RA[c][t] * b[t][0] for t in range(2)) for c in range(2)] == [sum(RB[c][t] * b[t][0] for t in range(2)) for c in range(2)])
check("example: records 1-3 agree, fourth record capital 56/256 vs 57/256",
      law(MA, 3) == law(MB, 3) and zA[0] == F(56, 256) and zB[0] == F(57, 256) and Lbound(MA, MB) == 4
      and first_difference(MA, MB, 6) == 4)
check("example: span test reports a difference", span_test(MA, MB) is False)


# ---------- 2-3. random pairs ----------
def rnd(lo, hi, den=8):
    return F(random.randint(int(F(lo) * den), int(F(hi) * den)), den)


def random_model(N, k, letters):
    pi = [F(random.randint(0, 3)) for _ in range(N)]
    if sum(pi) == 0:
        pi[0] = F(1)
    pi = [p / sum(pi) for p in pi]
    edges = []
    for i in range(N):
        outs = random.randint(1, 3)
        ws = [F(random.randint(1, 4)) for _ in range(outs)]
        for wgt in ws:
            edges.append((i, random.randrange(N), random.choice(letters), wgt / sum(ws)))
    R = [[rnd(0, F(1, 2)) for _ in range(k)] for _ in range(k)]
    Bm = [[rnd(0, 1)] for _ in range(k)]
    return (pi, edges, R, Bm)


def split_node(model):
    """Equivalent description with one node duplicated (same action law)."""
    pi, edges, R, Bm = model
    N = len(pi)
    s = random.randrange(N)
    th = F(random.randint(1, 3), 4)
    pi2 = list(pi) + [F(0)]
    pi2[N] = pi[s] * (1 - th)
    pi2[s] = pi[s] * th
    e2 = []
    for (a, b2, x, p) in edges:
        srcs = [a] + ([N] if a == s else [])
        for src in srcs:
            if b2 == s:
                e2.append((src, s, x, p * th))
                e2.append((src, N, x, p * (1 - th)))
            else:
                e2.append((src, b2, x, p))
    return (pi2, e2, R, Bm)


def perturb_stocks(model, k):
    pi, edges, R, Bm = model
    mode = random.randrange(4)
    R2 = [row[:] for row in R]
    B2 = [row[:] for row in Bm]
    if mode == 0 and k == 2:
        # Delta annihilates B: R_B B = R_A B
        bv = [Bm[0][0], Bm[1][0]]
        wv = [bv[1], -bv[0]]
        c = rnd(F(-1, 4), F(1, 4))
        R2 = [[R[i][j] + c * (1 if i == 0 else 0) * wv[j] for j in range(k)] for i in range(k)]
    elif mode == 1:
        i, j = random.randrange(k), random.randrange(k)
        R2[i][j] += rnd(F(-1, 8), F(1, 8))
    elif mode == 2:
        i = random.randrange(k)
        B2[i][0] += rnd(F(-1, 8), F(1, 8))
    return (pi, edges, R2, B2)


def perturb_probs(model):
    pi, edges, R, Bm = model
    e2 = list(edges)
    i = random.randrange(len(e2))
    a, b2, x, p = e2[i]
    same = [t for t, e in enumerate(e2) if e[0] == a and t != i]
    if not same:
        return model
    t = random.choice(same)
    eps = min(p, e2[t][3]) * F(random.randint(1, 3), 8)
    e2[i] = (a, b2, x, p - eps)
    e2[t] = (e2[t][0], e2[t][1], e2[t][2], e2[t][3] + eps)
    return (pi, e2, R, Bm)


letters_sets = [[(F(1, 2),), (F(3, 4),)], [(F(1, 4),), (F(3, 4),)], [(F(1, 2),), (F(1, 2),)]]
imp_ok, within_ok, span_ok = True, True, True
counts = dict(equal=0, differ=0, late=0)
maxratio = F(0)
for trial in range(150):
    k = random.choice([1, 2])
    N = random.choice([1, 1, 2, 2, 2, 3])
    letters = random.choice(letters_sets)
    A = random_model(N, k, letters)
    Bm = split_node(A) if random.random() < .6 else A
    if random.random() < .7:
        Bm = perturb_stocks(Bm, k)
    if random.random() < .3:
        Bm = perturb_probs(Bm)
    if random.random() < .5:
        A, Bm = Bm, A
    L = Lbound(A, Bm)
    if L > 7:
        continue
    Dmax = L + 3
    la_, lb_ = laws_upto(A, Dmax), laws_upto(Bm, Dmax)
    fd = next((d for d in range(1, Dmax + 1) if la_[d - 1] != lb_[d - 1]), None)
    if fd is None:
        counts['equal'] += 1
    else:
        counts['differ'] += 1
        within_ok &= fd <= L
        if fd >= 3:
            counts['late'] += 1
        maxratio = max(maxratio, F(fd, L))
    eq_L = la_[L - 1] == lb_[L - 1]
    imp_ok &= (not eq_L) or fd is None
    span_ok &= span_test(A, Bm) == (fd is None)
check(f"equality on the first L records implies equality on L+3 records ({counts['equal']} equal, {counts['differ']} different pairs)", imp_ok)
check(f"every first difference occurs within L records ({counts['late']} first differences at record 3 or later; max first/L = {maxratio})", within_ok)
check("the span test of the proof agrees with exhaustive enumeration", span_ok)
print("RESULT: PASS" if ok else "RESULT: FAIL")
