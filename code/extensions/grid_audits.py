"""Section 14.1 and Proposition 14, "Finite probes": the per-channel bound, convergence of the
probe frontier to the audit frontier, and the (I - J)^{-1} error bound.

(a) Per-channel inequality (exact rational arithmetic). omega(h) = min(a h, b).
    Two nondecreasing schedules F1, F2 with modulus omega, F(1/2) = 0, equal on
    a probe grid of spacing g (grid includes 0 and 1). For every history input
    z and every rise h+ and fall h- on a fine grid,
        [F1(z + h+) - F1(z)] + [F2(z) - F2(z - h-)]
            <= min{ 2 omega(v/2), omega(v) + 2 omega(g) },   v = h+ + h-,
    and the same with F1, F2 exchanged. Also |F1 - F2| <= omega(g) everywhere.
(b) Fixed points (floating point). Random networks, all channels probed with
    spacing 1/N. u_N = greatest fixed point of the probe map (phi_e =
    min{2 omega(h/2), omega(h) + 2 omega(1/N)}), u* = u(r, all channels
    audited). Checks: u* <= u_N <= u(r, no audit); u_N is nonincreasing along
    N = 2, 4, ..., 64 and reaches u* within 1e-3 (at N = 2^20 where the
    convergence is slow); and when rho(J) < 1,
        u_N - u* <= (I - J)^{-1} ( 2 sum_{e in E_i} omega_e(1/N) / m_i )_i .
"""
import random
from fractions import Fraction as Fr

import numpy as np


# ---------------------------------------------------------------- part (a)
def rand_increments(rng, total, k, cap):
    """k increments in [0, cap] summing to total (needs total <= k cap)."""
    inc = [total / k] * k
    for _ in range(4 * k):
        i, j = rng.randrange(k), rng.randrange(k)
        if i == j:
            continue
        room = min(inc[i], cap - inc[j])
        if room <= 0:
            continue
        t = room * Fr(rng.randint(0, 8), 8)
        inc[i] -= t
        inc[j] += t
    return inc


def part_a(rng):
    ok = True
    cases = 0
    for trial in range(30):
        D = 24                       # fine grid 0, 1/D, ..., 1
        N = rng.choice([2, 4, 6, 8, 12])  # spacing g = 1/N; N even so 1/2 (where F = 0) is a probe point
        g = Fr(1, N)
        k = D // N
        a = Fr(rng.randint(1, 8), 4)
        b = Fr(rng.randint(1, 8), 8)
        om = lambda h: min(a * h, b)
        cap = a / D
        # F1: nondecreasing, slope <= a, total range <= b
        total = min(b, a) * Fr(rng.randint(1, 8), 8)
        inc1 = rand_increments(rng, total, D, cap)
        F1 = [Fr(0)]
        for t in inc1:
            F1.append(F1[-1] + t)
        F2 = [Fr(0)]
        for c in range(N):
            seg = F1[(c + 1) * k] - F1[c * k]
            for t in rand_increments(rng, seg, k, cap):
                F2.append(F2[-1] + t)
        shift1, shift2 = F1[D // 2], F2[D // 2]
        F1 = [f - shift1 for f in F1]
        F2 = [f - shift2 for f in F2]
        assert all(F1[c * k] == F2[c * k] for c in range(N + 1))
        # modulus check of both schedules on the fine grid
        for F in (F1, F2):
            for i in range(D + 1):
                for j in range(i, D + 1):
                    d = F[j] - F[i]
                    assert 0 <= d <= om(Fr(j - i, D))
        if max(abs(x - y) for x, y in zip(F1, F2)) > om(g):
            ok = False
            print("difference exceeds omega(g)")
        for z in range(D + 1):
            for hp in range(0, D + 1 - z):
                for hm in range(0, z + 1):
                    v = Fr(hp + hm, D)
                    bound = min(2 * om(v / 2), om(v) + 2 * om(g))
                    for (P, Q) in ((F1, F2), (F2, F1)):
                        s = (P[z + hp] - P[z]) + (Q[z] - Q[z - hm])
                        cases += 1
                        if s > bound:
                            ok = False
                            print("per-channel bound violated", trial, z, hp, hm)
    print(f"(a) 30 schedule pairs, {cases} rise/fall comparisons: per-channel bound holds")
    return ok


# ---------------------------------------------------------------- part (b)
def omega_of(pieces):
    return lambda h: min(s * h + c for (s, c) in pieces)


def random_net(rng):
    n = rng.randint(2, 4)
    m = [rng.uniform(0.5, 2.0) for _ in range(n)]
    L = [rng.uniform(0.05, 1.0) for _ in range(n)]
    chans = []
    for i in range(n):
        for _ in range(rng.randint(1, 2)):
            raw = [0.0 if j == i else rng.random() for j in range(n)]
            s = sum(raw)
            av = [x / s for x in raw]
            s1 = rng.uniform(0.1, 1.2)
            s2 = rng.uniform(0.0, s1)
            kk = rng.uniform(0.05, 0.6)
            pieces = [(s1, 0.0), (s2, (s1 - s2) * kk), (0.0, rng.uniform(0.1, 0.9))]
            chans.append((i, av, pieces))
    return n, m, L, chans


def gfp(n, m, L, chans, r, phi):
    v = [1.0] * n
    for _ in range(500000):
        tot = [2 * L[i] * r for i in range(n)]
        for (i, av, pieces) in chans:
            tot[i] += phi(pieces, sum(x * y for x, y in zip(av, v)))
        w = [min(1.0, tot[i] / m[i]) for i in range(n)]
        if max(abs(x - y) for x, y in zip(v, w)) < 1e-15:
            return w
        v = w
    return v


def part_b(rng):
    ok = True
    n_rho = 0
    worst_slack = float("inf")
    max_gap64 = 0.0
    slow = []
    for trial in range(200):
        n, m, L, chans = random_net(rng)
        r = rng.uniform(0.001, 0.2)
        aud = lambda p, h: omega_of(p)(h)
        unaud = lambda p, h: 2 * omega_of(p)(h / 2)
        ustar = gfp(n, m, L, chans, r, aud)
        unone = gfp(n, m, L, chans, r, unaud)
        J = np.zeros((n, n))
        for (i, av, pieces) in chans:
            J[i] += pieces[0][0] * np.array(av) / m[i]
        rho = max(abs(np.linalg.eigvals(J)))
        prev = None
        for N in (2, 4, 8, 16, 32, 64):
            def probe(p, h, N=N):
                om = omega_of(p)
                return min(2 * om(h / 2), om(h) + 2 * om(1.0 / N))
            uN = gfp(n, m, L, chans, r, probe)
            if any(uN[i] < ustar[i] - 1e-9 or uN[i] > unone[i] + 1e-9 for i in range(n)):
                ok = False
                print("ordering u* <= u_N <= u(no audit) fails", trial, N)
            if prev is not None and any(uN[i] > prev[i] + 1e-9 for i in range(n)):
                ok = False
                print("u_N not monotone in nested grids", trial, N)
            prev = uN
            if rho < 1:
                c = np.zeros(n)
                for (i, av, pieces) in chans:
                    c[i] += 2 * omega_of(pieces)(1.0 / N) / m[i]
                bound = np.linalg.solve(np.eye(n) - J, c)
                slack = min(bound[i] - (uN[i] - ustar[i]) for i in range(n))
                worst_slack = min(worst_slack, slack)
                if slack < -1e-9:
                    ok = False
                    print("(I-J)^{-1} bound violated", trial, N, slack)
        if rho < 1:
            n_rho += 1
        gap64 = max(abs(a - b) for a, b in zip(prev, ustar))
        max_gap64 = max(max_gap64, gap64)
        if gap64 > 1e-3:
            # convergence is slow when the active slopes amplify (rho(J) >= 1); go much finer
            def probe(p, h, N=2 ** 20):
                om = omega_of(p)
                return min(2 * om(h / 2), om(h) + 2 * om(1.0 / N))
            uf = gfp(n, m, L, chans, r, probe)
            gapf = max(abs(a - b) for a, b in zip(uf, ustar))
            slow.append((float(rho), gap64, gapf))
            if gapf > 1e-3:
                ok = False
                print("no convergence towards the audit frontier", trial)
    print(f"(b) 200 random networks: u* <= u_N <= u(no audit), u_N nonincreasing in N")
    print(f"    largest gap max_i (u_64 - u*)_i = {max_gap64:.4f}; {len(slow)} networks have gap > 1e-3"
          f" at N = 64; at N = 2^20 their largest gap is {max(g for (_, _, g) in slow):.1e}"
          f" (largest rho(J) among them {max(x for (x, _, _) in slow):.3f})")
    print(f"    {n_rho} networks with rho(J) < 1: (I-J)^(-1) bound holds, least slack {worst_slack:.3e}")
    return ok


def main():
    rng = random.Random(12)
    ok = part_a(rng)
    ok = part_b(rng) and ok
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    main()
