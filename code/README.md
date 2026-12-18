# Programs

Each program runs from the repository root with `python3 -I -B code/<folder>/<name>.py`, prints what it checks and ends with `RESULT: PASS`. Its saved output is `code/outputs/<name>.txt`. Section, statement and equation numbers are those of the paper (version 1.0). Packages: see `requirements.txt` (z3-solver for exact rational optimization, numpy, matplotlib for the figure); everything else is the Python 3 standard library. Random instances use fixed seeds. Run times were measured on a laptop. `bash replay.sh` runs all of them.

The programs check computed statements and test the theorems on examples; the proofs are in the paper.

## figures

- `figures/mean_width_by_distance.py`: draws Figure 1 from u = min(1, 8r, 2r + c) (Section 11) into `paper/mean_width_by_distance.pdf`, and checks exactly the marked values 5/8 and 7/16 and the kinks of both curves. Needs matplotlib. About 5 seconds.

## examples

- `examples/worked_examples.py`: the worked numbers of Sections 1, 4, 6.1 and 11 in exact rational arithmetic: the numbers 3/16, 13/16, 5/16, 7/32 and the rows of Table 1 with their attaining pair (8)-(9); the isolated equilibria, the two anchors and the adversarial example of Section 4; the equilateral triangle of the forecast-error paragraph (floating point); the whole-cube condition of Section 6.1. About 1 second.

## exact_test

- `exact_test/two_economy_programs.py`: Theorems 1 and 3. For random games (up to three players, audited and unaudited channels, one or two histories) it computes u(r, A) by the linear program of Section 5 and checks it as a fixed point of (6); solves the finite program of Theorem 1 for two economies with a common free history exactly (z3, rational arithmetic) and checks that the outer maximum equals u_i and w'u; and rebuilds both whole economies from each optimal solution (linear cost interpolation, Lemma 2, extension (5)) and checks class membership, equality of audited schedules and the equilibrium property at every row. Needs z3-solver. About 2.5 minutes.

## sharp_bound

- `sharp_bound/random_pairs.py`: the upper bound of Theorem 3 on random pairs of whole economies compatible with the same data, with the extreme equilibria at the target computed exactly by z3; independent of the program of Theorem 1. Needs z3-solver. About 40 seconds.
- `sharp_bound/witnesses.py`: the constructions (8)-(9) of Theorem 3 (class membership, common data, attainment at several policies) and of Theorem 4 (chords, the line (1 + tau u)/2, uniqueness of equilibrium checked by z3 at the target, a history and a farther rule), and the line at r = 0. Needs z3-solver. About 15 seconds.

## selection_design

- `selection_design/selection_and_design.py`: Sections 7 to 10. A: Proposition 5 (the attaining equilibria exactly; the upper bound on random games in floating point). B: Proposition 6 (threshold rho(J) >= 1 and small-distance formula; exact linear programs with fixed-point certificates, rho(J) in floating point). C, D: the least-equilibrium completions and the nonattainment example of Section 8 (C partly in floating point, D exact). E: Proposition 7, exact construction. F: Proposition 9, the knapsack gadget. G: Theorem 10 and Proposition 11 (binary regret formulas; the lottery linear program against a grid). Needs numpy (spectral radius only). About 4 minutes.

## two_firm

- `two_firm/example.py`: Section 11 and Table 1 in exact rational arithmetic: the six extrema of the table by a complete branch enumeration with one exact linear program per branch; the worst width over pairs sharing the audited schedules; u(r, A) and its closed form; the regrets, all eight purchase sets of Section 11.1 and the contraction constant 3/4. Standard library only. About 40 seconds.
- `two_firm/all_histories.py`: the same example maximized over all histories, returns, schedules and selections (z3) at several distances and audit sets; equal to w'u(r, A) every time. Needs z3-solver. About 5 seconds.
- `two_firm/distance_curves.py`: the two curves of Figure 1 at r = k/128, k = 0..64: closed form, exact fixed point of (6) and the z3 maximum over all histories agree; kinks and marked values. Needs z3-solver. About 25 seconds.

## extensions

- `extensions/signed_width.py`: Propositions 12 and 13: the disjunctive system of Proposition 12 solved exactly (z3) on random rational instances; where the hypotheses of Proposition 13 hold, the optimum equals (14) and the explicit construction attains it; where only the size condition fails, the optimum is at most the right side of (14). Needs z3-solver. About 15 seconds.
- `extensions/adjustment.py`: Section 13.2: best-response dynamics from 1/2 in the economies (8) on random networks (floating point); the limit is (1 +- u)/2; the r = 0 example of Section 7.1 shows that the hypothesis L_i r > 0 is needed. About 2 seconds.
- `extensions/grid_audits.py`: Proposition 14: rise and fall comparisons of random schedule pairs that agree on a grid (exact), and the greatest fixed points with grids of spacing 1/N, their convergence and the bound of part (iv) (floating point). Needs numpy. About 15 seconds.
- `extensions/clamp_and_sampling.py`: Section 14: the clamp argument of the local test for the three kinds of D (exact), and the Hoeffding count of Section 14.1. About 10 seconds.
