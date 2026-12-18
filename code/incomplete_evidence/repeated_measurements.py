"""What repeated measurements can resolve: exact checks of the joint bound.

Proposition 22 of the paper: Section 27 ("What repeated measurements can resolve"). Model: n independent panels; each panel is
the positive economy of the announcement example with probability p (target T = 1/3 + p/3).
A panel's classification record is missing with probability 1 - lam; when recorded it equals
one with probability 1/2 + rho (j - 1/2) + b for the latent indicator j, so the single-panel
law is (missing, zero, one) = (1-lam, lam(1-mu), lam mu) with mu = 1/2 + rho (p - 1/2) + b,
|b| <= B <= (1-rho)/2, b common to all panels.

Checked exactly (fractions and integers), for 169 parameter cases (n lam a perfect square, so
that sqrt(n lam) is rational):
  P1. at mu = 1/2 the population radius on the p scale is a = min(1/2, B/rho) (1/2 if
      rho = 0), and p = 1/2 -+ a with biases +-rho a have identical single-panel laws;
  P2. the exact law of the sufficient statistic (k observed, j ones) sums to one; for the pair
      p = 1/2 +- delta, b = 0, delta = min(1/4, 1/(8 rho sqrt(n lam))), the single-panel
      affinity is >= 1 - 1/(16n), the exact total variation of the n-panel laws is < 1/2
      (indeed <= sqrt(31)/16), and the two-point risk floor (1 - TV) delta is >= delta/2;
  P3. the exact risk of the estimator of the text (midpoint, or the clipped inverse
      1/2 + sum I_k (Y_k - 1/2)/(n lam rho), whichever has the smaller guarantee) is at most
      min(1/2, (B + 1/(2 sqrt(n lam)))/rho) at p in {0, 1/8, ..., 1} and b in {-B, 0, B} and
      two random rational biases (the count of exact risk evaluations is printed);
  P4. the lower bounds are consistent: max(a, delta/2) <= upper bound, and the estimator's
      risk at the two compensating endpoints is >= a;
  P6. (1 - 1/(16n))^n >= 15/16 for n = 1..400, so the product affinity is at least 15/16;
      and the variance of I (Y - 1/2) equals lam/4 - lam^2 (mu - 1/2)^2 <= lam/4 in every case.
Checked in floating point: P5. the Hoeffding intervals of the text have exact binomial coverage
>= 1 - alpha for alpha in {0.1, 0.05} on a grid of (n, lam, rho, B, p, b).

Run from the repository root:  python3 -I -B code/incomplete_evidence/repeated_measurements.py
"""
import math
import random
from fractions import Fraction as Fr

random.seed(27)
FAIL = []
HALF = Fr(1, 2)


def law(lam, rho, p, b):
    mu = HALF + rho * (p - HALF) + b
    out = (1 - lam, lam * (1 - mu), lam * mu)
    assert min(out) >= 0 and sum(out) == 1
    return out


def stat_law(n, lw):
    """Exact law of (k observed, j ones), as a dict of Fractions."""
    miss, zero, one = lw
    out = {}
    for k in range(n + 1):
        base = math.comb(n, k) * miss ** (n - k)
        for j in range(k + 1):
            out[(k, j)] = base * math.comb(k, j) * zero ** (k - j) * one ** j
    return out


def frac_sqrt(x):
    r = Fr(math.isqrt(x.numerator), math.isqrt(x.denominator))
    assert r * r == x
    return r


def case(n, lam, rho, B):
    root = frac_sqrt(n * lam)
    # P1
    a = min(HALF, B / rho) if rho > 0 else HALF
    lo, hi = HALF - a, HALF + a
    if rho > 0:
        if not (law(lam, rho, lo, rho * a) == law(lam, rho, hi, -rho * a) == (1 - lam, lam / 2, lam / 2)):
            FAIL.append(("P1", n, lam, rho, B))
    # P2
    delta = min(Fr(1, 4), 1 / (8 * rho * root)) if rho > 0 else Fr(1, 4)
    L1, L2 = law(lam, rho, HALF - delta, 0), law(lam, rho, HALF + delta, 0)
    # affinity 1-lam+lam*sqrt(1-4 rho^2 delta^2) >= 1 - 1/(16n): compare squares
    rhs = lam - Fr(1, 16 * n)
    if rhs > 0 and lam * lam * (1 - 4 * rho * rho * delta * delta) < rhs * rhs:
        FAIL.append(("P2 affinity", n, lam, rho, B))
    S1, S2 = stat_law(n, L1), stat_law(n, L2)
    if sum(S1.values()) != 1 or sum(S2.values()) != 1:
        FAIL.append(("P2 law sums", n, lam, rho))
    tv = sum(abs(S1[c] - S2[c]) for c in S1) / 2
    if not (tv < HALF and tv * tv <= Fr(31, 256)):
        FAIL.append(("P2 TV", n, lam, rho, tv))
    floor = (1 - tv) * delta
    if floor < delta / 2:
        FAIL.append(("P2 floor", n, lam, rho))
    # P3
    upper = min(HALF, (B + 1 / (2 * root)) / rho) if rho > 0 else HALF
    use_mid = (upper == HALF)
    def est(k, j):
        if use_mid:
            return HALF
        return min(Fr(1), max(Fr(0), HALF + Fr(2 * j - k) / (2 * n * lam * rho)))
    E = {(k, j): est(k, j) for k in range(n + 1) for j in range(k + 1)}
    biases = sorted({-B, Fr(0), B} | {Fr(random.randint(-8, 8), 8) * B for _ in range(2)})
    worst = Fr(0)
    evals = 0
    for p in [Fr(i, 8) for i in range(9)]:
        for b in biases:
            S = stat_law(n, law(lam, rho, p, b))
            risk = sum(S[c] * abs(E[c] - p) for c in S)
            evals += 1
            worst = max(worst, risk)
            if risk > upper:
                FAIL.append(("P3", n, lam, rho, B, p, b, risk, upper))
    # P6 (variance of one summand)
    for pp in (Fr(0), HALF, Fr(1)):
        for bb in (-B, Fr(0), B):
            mu = HALF + rho * (pp - HALF) + bb
            mean = lam * (mu - HALF)
            second = lam * Fr(1, 4)          # (Y - 1/2)^2 = 1/4 when recorded
            var = second - mean * mean
            if not (var == lam / 4 - lam * lam * (mu - HALF) ** 2 and var <= lam / 4):
                FAIL.append(("P6 variance", n, lam, rho, B))
    # P4
    if max(a, delta / 2) > upper:
        FAIL.append(("P4 order", n, lam, rho, B))
    if rho > 0:
        S = stat_law(n, law(lam, rho, lo, rho * a))
        r_lo = sum(S[c] * abs(E[c] - lo) for c in S)
        r_hi = sum(S[c] * abs(E[c] - hi) for c in S)
        if max(r_lo, r_hi) < a:
            FAIL.append(("P4 endpoints", n, lam, rho, B))
    return evals, worst, upper, max(a, delta / 2)


def hoeffding_coverage():
    worst = 1.0
    count = 0
    for alpha in (0.1, 0.05):
        for n in (5, 12, 25):
            for lam in (1.0, 0.5):
                for rho in (0.25, 0.5, 1.0):
                    for B in sorted({0.0, (1 - rho) / 4}):
                        for p in [i / 6 for i in range(7)]:
                            for b in sorted({-B, 0.0, B}):
                                mu = 0.5 + rho * (p - 0.5) + b
                                cov = 0.0
                                for k in range(n + 1):
                                    pk = math.comb(n, k) * (1 - lam) ** (n - k) * lam ** k
                                    if k == 0:
                                        cov += pk
                                        continue
                                    eps = math.sqrt(math.log(2 / alpha) / (2 * k))
                                    for j in range(k + 1):
                                        pj = math.comb(k, j) * mu ** j * (1 - mu) ** (k - j)
                                        m = j / k
                                        Lp = max(0.0, 0.5 + (m - eps - 0.5 - B) / rho)
                                        Up = min(1.0, 0.5 + (m + eps - 0.5 + B) / rho)
                                        inside = (Lp <= p <= Up) if Lp <= Up else True
                                        if inside:
                                            cov += pk * pj
                                worst = min(worst, cov - (1 - alpha))
                                count += 1
                                if cov < 1 - alpha - 1e-12:
                                    FAIL.append(("P5", alpha, n, lam, rho, B, p, b, cov))
    print("P5: Hoeffding interval coverage minus (1-alpha) >= %.4f over %d grid points" % (worst, count))


def main():
    print("Repeated measurements: the joint bound")
    cases = []
    for lam, ns in ((Fr(1), (1, 4, 9, 16, 36)), (Fr(1, 2), (2, 8, 18, 32)), (Fr(1, 4), (4, 16, 36, 64))):
        for rho in (Fr(0), Fr(1, 8), Fr(1, 2), Fr(3, 4), Fr(1)):
            for B in sorted({Fr(0), (1 - rho) / 4, (1 - rho) / 2}):
                for n in ns:
                    cases.append((n, lam, rho, B))
    total = 0
    for c in cases:
        evals, worst, upper, lower = case(*c)
        total += evals
    print("cases:", len(cases), " exact risk evaluations:", total)
    for n in range(1, 401):
        if (1 - Fr(1, 16 * n)) ** n < Fr(15, 16):
            FAIL.append(("P6 product affinity", n))
    print("P6: (1 - 1/(16n))^n >= 15/16 for n = 1..400 and summand variance <= lam/4: checked")
    hoeffding_coverage()
    print("failures:", FAIL[:5])
    print("RESULT:", "PASS" if not FAIL else "FAIL")


if __name__ == "__main__":
    main()
