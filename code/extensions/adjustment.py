"""Section 13.2, "Selection under an explicit adjustment convention".

Claim: in the two economies (8) (costs c_i = m_i x, b^sigma_i(p) =
m_i/2 + sigma L_i dist(p,H), schedules F^sigma_e of (8)), simultaneous
best-response iteration started at the legacy profile 1/2 gives, at a target
at distance r, iterates x^k = (1 + sigma v^k)/2 with v^0 = 0 and
v^{k+1} = T_{r,A}(v^k) (map (6)); and if every L_i r > 0 the least fixed point
l of T_{r,A} equals the greatest fixed point u. So the convention selects
(9), the attaining profile of Theorem 3.

Checks (floating point; the claims are about limits of iterations):
 (a) random networks with polygonal concave moduli, random audit sets and
     L_i r > 0: run the ACTUAL best-response dynamics of both economies (8)
     from 1/2, compare with (1 + sigma u)/2 where u is the greatest fixed
     point (iteration of T from 1);
 (b) the iterate identity x^k = (1 + sigma v^k)/2 holds step by step;
 (c) the hypothesis L_i r > 0 matters: at r = 0 with omega(h) = min(2h, 1/4)
     and two reciprocal links (example of Section 7.1) the least fixed point is 0
     while u = 1/4 (audited) or 1/2 (unaudited).
"""
import random

TOL = 1e-9


def make_omega(pieces):
    # concave polygonal modulus: min over affine pieces s*h + c (first piece c = 0)
    return lambda h: min(s * h + c for (s, c) in pieces)


def random_instance(rng):
    n = rng.randint(2, 4)
    m = [rng.uniform(0.5, 2.0) for _ in range(n)]
    L = [rng.uniform(0.05, 1.0) for _ in range(n)]
    chans = []  # (receiver i, exposure vector a, omega pieces, audited)
    for i in range(n):
        for _ in range(rng.randint(1, 2)):
            raw = [0.0 if j == i else rng.random() for j in range(n)]
            s = sum(raw)
            a = [x / s for x in raw]
            s1 = rng.uniform(0.2, 2.0)
            s2 = rng.uniform(0.0, s1)
            k = rng.uniform(0.05, 0.6)
            pieces = [(s1, 0.0), (s2, (s1 - s2) * k)]
            if rng.random() < 0.5:
                pieces.append((0.0, rng.uniform(0.05, 0.8)))
            chans.append((i, a, pieces, rng.random() < 0.5))
    return n, m, L, chans


def T(v, n, m, L, chans, r):
    tot = [2 * L[i] * r for i in range(n)]
    for (i, a, pieces, aud) in chans:
        om = make_omega(pieces)
        h = sum(aj * vj for aj, vj in zip(a, v))
        tot[i] += om(h) if aud else 2 * om(h / 2)
    return [min(1.0, tot[i] / m[i]) for i in range(n)]


def fixed_point(start, n, m, L, chans, r, iters=200000):
    v = start[:]
    for _ in range(iters):
        w = T(v, n, m, L, chans, r)
        if max(abs(x - y) for x, y in zip(v, w)) < 1e-15:
            return w
        v = w
    return v


def F_sigma(y, pieces, aud, sigma):
    om = make_omega(pieces)
    s = y - 0.5
    if aud:
        sg = (s > 0) - (s < 0)
        return 0.5 * sg * om(2 * abs(s))
    return sigma * om(max(0.0, sigma * s))


def br_dynamics(n, m, L, chans, r, sigma, iters=200000):
    x = [0.5] * n
    v = [0.0] * n
    max_dev = 0.0
    for _ in range(iters):
        q = [m[i] / 2 + sigma * L[i] * r for i in range(n)]
        for (i, a, pieces, aud) in chans:
            q[i] += F_sigma(sum(aj * xj for aj, xj in zip(a, x)), pieces, aud, sigma)
        xn = [min(1.0, max(0.0, q[i] / m[i])) for i in range(n)]
        v = T(v, n, m, L, chans, r)
        max_dev = max(max_dev, max(abs(xn[i] - (1 + sigma * v[i]) / 2) for i in range(n)))
        if max(abs(p - s) for p, s in zip(x, xn)) < 1e-15:
            x = xn
            break
        x = xn
    return x, max_dev


def main():
    rng = random.Random(7)
    ok = True
    worst_gap = 0.0
    worst_dev = 0.0
    N = 300
    for _ in range(N):
        n, m, L, chans = random_instance(rng)
        r = rng.uniform(0.001, 0.3)
        u = fixed_point([1.0] * n, n, m, L, chans, r)
        l = fixed_point([0.0] * n, n, m, L, chans, r)
        worst_gap = max(worst_gap, max(abs(a - b) for a, b in zip(u, l)))
        for sigma in (1, -1):
            x, dev = br_dynamics(n, m, L, chans, r, sigma)
            worst_dev = max(worst_dev, dev)
            target = [(1 + sigma * ui) / 2 for ui in u]
            if max(abs(a - b) for a, b in zip(x, target)) > 1e-7:
                ok = False
                print("convention does not select (9):", x, target)
    print(f"(a) {N} random instances with L_i r > 0: max |l - u| = {worst_gap:.2e}")
    print(f"(b) max deviation of x^k from (1 + sigma v^k)/2 along the dynamics = {worst_dev:.2e}")
    ok = ok and worst_gap < 1e-7 and worst_dev < 1e-12
    # (c) r = 0 counterexample to dropping the hypothesis
    pieces = [(2.0, 0.0), (0.0, 0.25)]
    for aud, expect in ((True, 0.25), (False, 0.5)):
        chans = [(0, [0.0, 1.0], pieces, aud), (1, [1.0, 0.0], pieces, aud)]
        u = fixed_point([1.0, 1.0], 2, [1.0, 1.0], [1.0, 1.0], chans, 0.0)
        l = fixed_point([0.0, 0.0], 2, [1.0, 1.0], [1.0, 1.0], chans, 0.0)
        print(f"(c) r = 0, audited={aud}: least fixed point {l}, greatest {u}")
        ok = ok and max(l) == 0.0 and abs(u[0] - expect) < 1e-12 and abs(u[1] - expect) < 1e-12
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    main()
