# The Limits of Policy Counterfactuals: Partial Identification, Strategic Interaction, and Optimal Experimentation

**Work in progress.** This text is still being revised. The latest version is always in this repository: check here for updates.

The Limits of Economic Policy — Research Series, Paper III. The series has eleven papers, all work in progress; for the most recent version of each, check its GitHub repository:

- Paper I: [The Limits of Economic Reform: Political Implementability, Private Information, and Credible Compensation](https://github.com/tatashbar/limits-of-economic-reform), DOI 10.5281/zenodo.25374272
- Paper II: [The Limits of Rational Expectations: Belief Misspecification, Equilibrium Robustness, Learning, and Welfare](https://github.com/tatashbar/limits-of-rational-expectations), DOI 10.5281/zenodo.25374124
- Paper III (this repository): [The Limits of Policy Counterfactuals: Partial Identification, Strategic Interaction, and Optimal Experimentation](https://github.com/tatashbar/limits-of-policy-counterfactuals), DOI 10.5281/zenodo.25372833
- Paper IV: [The Limits of Economic Aggregation: Heterogeneous Agents, Policy Switching, and Sharp Approximation Bounds](https://github.com/tatashbar/limits-of-economic-aggregation), DOI 10.5281/zenodo.25400047
- Paper V: [The Predictive Limits of Nash Equilibrium: Learning, Information, and Equilibrium Selection](https://github.com/tatashbar/predictive-limits-of-nash-equilibrium), DOI 10.5281/zenodo.25400049
- Paper VI: [The Limits of Market Stability: General Equilibrium and Optimal Price Adjustment under Information Delays](https://github.com/tatashbar/limits-of-market-stability), DOI 10.5281/zenodo.25400051
- Paper VII: [The Limits of Mechanism Design: Communication Constraints, Payment Caps, and Welfare in Multi-Item Auctions](https://github.com/tatashbar/limits-of-mechanism-design), DOI 10.5281/zenodo.25400054
- Paper VIII: [The Limits of AI and the Value of Human Judgment in Economic Policy](https://github.com/tatashbar/limits-of-ai-and-the-value-of-human-judgment), DOI 10.5281/zenodo.25435012
- Paper IX: [The Unobservable Foundations and Limits of Macroeconomic Policy: Joint Identification of Natural Interest Rates, Potential Output, Fiscal Capacity, and Optimal Stabilization](https://github.com/tatashbar/unobservable-foundations-and-limits-of-macroeconomic-policy), DOI 10.5281/zenodo.25574584
- Paper X: [The Distributional Foundations and Limits of Macroeconomic Policy: Household Heterogeneity, Wealth–Earnings Dependence, and Optimal Monetary and Fiscal Policy](https://github.com/tatashbar/distributional-foundations-and-limits-of-macroeconomic-policy), DOI 10.5281/zenodo.25574816
- Paper XI: [The Limits of Monetary Diagnosis: When the Gaps Are Unknown but the Policy Is Clear. Natural Interest Rates, Potential Output, and Fiscal Capacity under Debt-Service Feedback](https://github.com/tatashbar/limits-of-monetary-diagnosis), DOI 10.5281/zenodo.25577768

Tohid Atashbar. Version 2.2, 23 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25372833 (all versions). Version 2.2: https://doi.org/10.5281/zenodo.25614628

## What this is

A paper (`paper/limits_of_policy_counterfactuals.pdf`, with its LaTeX source `paper/limits_of_policy_counterfactuals.tex`, one file with the reference list inside, and the three figures `paper/mean_width_by_distance.pdf`, `paper/announcement_paths.pdf` and `paper/regret_by_accuracy.pdf` that it includes), twenty-six programs that recompute the numbers of the paper and test its theorems on examples (twenty-three checking programs and three figure scripts, in `code/`), and their saved outputs (`code/outputs/`).

## Changes in version 2.2

The series footnote and the series paragraph list Papers IX, X and XI.

Version 2.1 remains available under the DOI https://doi.org/10.5281/zenodo.25435426.

## Changes in version 2.1

Paper VIII of the series is named in the first-page footnote and in the paragraph on the series, and the abstract now counts eight papers; the paragraph on the series also gives the DOIs of Papers IV to VIII. No result changed. The longer footnote moves the introduction to page 2, so the paper now has 50 pages (49 before).

Version 2.0 remains available under the DOI https://doi.org/10.5281/zenodo.25399947.

## Changes in version 2.0

- **New material (Sections 16 to 31).** Investment that builds capital and institutional capacity through a linear stock law, with announced subsidies and purchases of public news (Sections 16 to 23: Theorems 16, 17 and 18, the announcement example and Figure 2); hidden types, missing prices, finite samples and repeated measurements (Sections 24 to 27: Theorem 19, Proposition 20, Theorem 21, Proposition 22 and Table 2); experiments under a hard budget cap (Sections 28 to 31: Theorem 23, Table 3, Proposition 24 and Figure 3).
- **Changes to the material of version 1.0.** Part (i) of Proposition 6 is stronger: the worst width is continuous in the distance and alpha u(r, A) <= u(alpha r, A) <= u(r, A). The forecast-error paragraph of Section 4 adds that forecasts restricted to the three vertices of the triangle have radius one. Theorem 10 states the timing of lotteries (nature chooses the economy after seeing the lottery and before the draw). Grid audits (Section 14.1) now take both endpoints in the grid; the case without them, as in version 1.0, is stated in the set-up and argued in the proof of part (i). The set-up of Section 12 now says "for any target outside a finite H", and the equivalence sentence of Section 9 adds that at least one purchased report must distinguish each pair of compatible economies whose forecasts differ by more than the tolerance. The proof of Theorem 8 says that the transcript is predictable before either economy is fixed. Section 15 is now titled "A finite dynamic game" and leads to the new material. In Section 32 the sentence that the response in (6) can be discontinuous is replaced: the selected equilibrium can jump although the width is continuous in distance. No statement of version 1.0 was weakened and no number of version 1.0 changed.
- **Front and closing pages.** New abstract, JEL codes (C57, C73, D04, C44) and keywords; introduction, "Relation to earlier work" (new credits: Tzeng 1992 and Kiefer et al. 2013; Han 2024; Molinari 2008; Donoho and Liu 1991; Juditsky and Nemirovski 2009; Polyanskiy and Wu 2021; Koller and Megiddo 1992; Nitinawarat, Atia and Veeravalli 2013; and others), "What is proved and what remains open" and "How this work was carried out" rewritten for the whole text. The title of Paper II is now "The Limits of Rational Expectations: Belief Misspecification, Equilibrium Robustness, Learning, and Welfare". The series now has seven papers; a footnote on page 1 and the paragraph "The series" of Section 32 list all seven with their repositories.
- **Programs.** Thirteen new programs (twenty-six in all); the thirteen programs of version 1.0 are unchanged and give the same outputs.

## Statement numbers: version 1.0 to version 2.0

No statement of version 1.0 changed its number: the numbered statements of version 1.0 come first in version 2.0, in the same order, and the new statements continue after them.

| Statement | Version 1.0 | Version 2.0 |
|---|---|---|
| An exact finite test | Theorem 1 | Theorem 1 |
| Interpolation of a schedule from its knots | Lemma 2 | Lemma 2 |
| Sharp bound on disagreement | Theorem 3 | Theorem 3 |
| Unique equilibria and the full range | Theorem 4 | Theorem 4 |
| Disagreement due to selection alone | Proposition 5 | Proposition 5 |
| Width at vanishing distance | Proposition 6 | Proposition 6 (part (i) stronger) |
| Several targets with unique equilibria | Proposition 7 | Proposition 7 |
| Uniform design | Theorem 8 | Theorem 8 |
| Choosing audits encodes knapsack | Proposition 9 | Proposition 9 |
| Exact regret of deterministic and lottery decisions | Theorem 10 | Theorem 10 |
| Regret of binary adoption decisions | Proposition 11 | Proposition 11 |
| Signed interactions: the exact worst width | Proposition 12 | Proposition 12 |
| Closed form at short distances | Proposition 13 | Proposition 13 |
| Audits on a grid | Proposition 14 | Proposition 14 |
| Finite dynamic games: decidability | Proposition 15 | Proposition 15 |

Sections 1 to 15 and equations (1) to (14) also keep their numbers. Sections 16 to 18 of version 1.0 ("Relation to earlier work", "What is proved and what remains open", "How this work was carried out") are now Sections 32 to 34, and Table 2 of version 1.0 (main results and open questions) is now Table 4.

New statements in version 2.0: Theorem 16 (a finite test for dynamic records), Theorem 17 (a sharp bound for a whole trajectory), Theorem 18 (a finite test for infinite records), Theorem 19 (hidden types: the sharp population set), Proposition 20 (when lost information can be recovered), Theorem 21 (finite samples: minimax absolute error), Proposition 22 (bias and sampling error for one misclassified record), Theorem 23 (least error and least cost of a design), Proposition 24 (two reforms and one budget).

## The question

A subsidy changes one firm's return; its expansion raises the return to a supplier, whose expansion in turn makes the first firm more productive. Data on both firms under every old subsidy can leave the strength of this feedback unresolved. How far can the prediction of an untried policy then miss? The paper answers this for complete-information games in which each player chooses a capacity in [0,1], marginal costs have known lower and upper slopes, the direct return to each player is Lipschitz in a distance between policies, investments interact through nondecreasing spillover schedules with known concave moduli, and the selection of an equilibrium is unrestricted. It then lets investment build capital and institutional capacity over time, and asks what imperfect records and costly experiments can reveal.

## Results and their status

Statement numbers are those of version 2.0.

1. **Theorem 1 (an exact finite test) and Lemma 2.** With piecewise-linear moduli, finitely many tried and target policies, a finite (possibly very large) family of linear programs tests the data and gives the exact set of joint predictions. *Proved; tested on random instances in exact rational arithmetic.*
2. **Theorem 3 (sharp bound on disagreement).** The largest disagreement over all data the tried policies could have produced is w'u, where u is the greatest fixed point of an explicit monotone map that depends on the distance to the nearest tried policy; a technology audit of a spillover schedule replaces 2 omega(h/2) by omega(h) in the map. One pair of economies attains the bound at all untried policies at once. *Proved; tested exactly.*
3. **Theorem 4 and Proposition 7 (unique equilibria).** With positive Lipschitz constants and a positive distance, the bound is attained by economies with a unique equilibrium at every policy, at one target (Theorem 4) or at finitely many (Proposition 7). *Proved; tested exactly.*
4. **Propositions 5 and 6 (selection alone; vanishing distance).** The width due only to the choice of equilibrium is w'u(0,E); the worst width is continuous in the distance; for piecewise-linear moduli the width at zero distance is positive exactly when a spectral radius is at least one. *Proved; Proposition 5's attaining economy tested exactly and its upper bound in floating point; Proposition 6 tested with exact linear programs and the spectral radius in floating point.*
5. **Theorem 8 and Proposition 9 (what information is worth buying).** The least worst-case cost of pilot policies and technology audits that guarantees prediction tolerances is a covering problem in the widths of Theorem 3; adaptive purchases do not lower it; choosing audits encodes a knapsack problem. *Proved; the example is recomputed exactly.*
6. **Theorem 10 and Proposition 11 (regret).** Exact deterministic and lottery regret over the joint welfare set; for a binary adoption decision the known minimax-regret values of Manski (2007, 2009) give at most half the width without randomization and one quarter with it, attained by the pair of Theorem 3. *Proved; part (i) of Proposition 11 is quoted from Manski; tested exactly.*
7. **Two-firm example (Section 11).** Predicted average capacity use 3/16 and 13/16 (error at least 5/16 for any single forecast); auditing both schedules cuts the worst error to 7/32; every economy has a unique equilibrium. *Computed in exact rational arithmetic, also as a maximum over all histories.*
8. **Extensions.** Propositions 12 and 13 (strategic substitutes with a known interaction matrix; the closed form needs a P-matrix and short distances), Proposition 14 (audits on a grid), Proposition 15 (finite dynamic games, decidable by quantifier elimination; no distance law). *Proved under the stated hypotheses; Propositions 12 and 13 tested exactly; Proposition 14 partly exactly and partly in floating point; Proposition 15 not tested by a program.*
9. **Investment over time (Theorems 16 to 18).** A finite system of polynomial inequalities tests dynamic records (Theorem 16). Under strong conditions (historical stocks recorded; a linear stock law from a known finite list; a policy and strategies that ignore stock levels; one historical rule that shadows the target path date by date with no news bought along it) the largest disagreement about the whole path of investment and stocks is an explicit discounted sum, attained by one pair of economies for every finite part of the path and for the discounted infinite horizon (Theorem 17). Finitely many records decide whether two infinite stationary records agree (Theorem 18; for the investment records this is the equivalence test for weighted automata of Tzeng 1992). *Proved; the identities behind Theorem 16 checked exactly on random instances, the full polynomial test not implemented; Theorem 17 tested exactly on random classes with deterministic policy paths, two firms and two stocks; Theorem 18 tested exactly against enumeration; every number of the announcement example (Section 23) recomputed exactly, the 420-variable linear program in floating point.*
10. **Incomplete evidence (Theorem 19, Proposition 20, Theorem 21, Proposition 22).** With a known observation matrix and a known finite catalog of types, the sharp set of an affine target is an interval between two linear programs, with a criterion for when it is a point; with independent panels the minimax absolute error lies between half the population diameter and a Hellinger modulus of continuity; for one misclassified binary record a bias term that no number of panels removes is separated from sampling error. *Proved; Theorem 19 and Proposition 20 tested exactly on random instances; Theorem 21 partly exactly and partly in floating point; Proposition 22 (one example) with exact risks and floating-point coverage.*
11. **Experiments under a cap (Theorem 23, Table 3, Proposition 24).** Least error probabilities and least costs of deterministic and randomized designs are values of finite linear programs over design trees (Theorem 23). In one constructed example the values of Table 3 and the least worst expected regret when information purchases and two interacting reforms share one budget are computed exactly (Proposition 24). *Theorem 23 proved; Table 3 and Proposition 24 proved for this one example and checked exactly at finitely many rational parameter pairs; the values 7/2 and 3/2 of Figure 3 by enumeration only.*

## What is known and is used as such

Bounding equilibrium outcomes by piecewise-linear programs (Reguant and Pareschi 2023) and finite linear tests of Nash play (Carvajal, Deb, Fenske and Quah 2013; Lazzati, Quah and Shirai 2025); least and greatest equilibria and the jump between them in saturated networks (Massai, Como and Fagnani 2022); the Perron-Frobenius theorem; the minimax-regret rule for a binary choice (Manski 2007, 2009); the uniqueness argument for positive fixed points of concave maps (Kennan 2001); the characterization of P-matrices used by Chen and Xiang (2007); real quantifier elimination; the equivalence test for weighted automata (Tzeng 1992; Kiefer, Murawski, Ouaknine, Wachter and Worrell 2013); linear-programming bounds over response types and observation matrices (Han 2024; Molinari 2008); the modulus of continuity for linear functionals (Donoho and Liu 1991; Juditsky and Nemirovski 2009; Polyanskiy and Wu 2021); linear-programming duality for zero-sum games in extensive form (Koller and Megiddo 1992). Section 32 of the paper gives all comparisons.

## Limits

The static class is narrow: known slope bounds, Lipschitz constants, moduli and exposure weights, exact population data, complete information and deterministic selection. Theorem 3 is a worst case over histories and need not be sharp for the data in hand (Theorem 1 is the fixed-data answer, and its size grows quickly). In the signed extension the interaction matrix must be known. The dynamic bound of Theorem 17 holds only under the strong conditions listed above, which remove the feedback from stocks to play; nothing here covers a policy or strategies that respond to installed capital, persistent private signals or political changes of the implementation state. Theorem 23 is a characterization over trees that can be exponential in the menu, not a fast algorithm. Table 3 and Proposition 24 concern one constructed example. Nothing has been tested on empirical data.

## How to check

From the repository root, with Python 3 and the packages of `requirements.txt` (z3-solver, numpy, scipy, sympy, matplotlib):

    python3 -I -B code/two_firm/example.py

Each program prints what it checks and ends with `RESULT: PASS`; `bash replay.sh` runs all twenty-six (about fifteen minutes in all) and `code/README.md` describes each one and its run time. The saved outputs are in `code/outputs/`. `bash build.sh` typesets the paper in a new folder. `MANIFEST.sha256` lists the SHA-256 of every file (text files read with LF line ends).

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI) and Claude Fable 5.2 (Anthropic), along with his own AI modeling tool, Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance. The author chose the problem, directed the work at each stage, decided which results to pursue and set the standards of verification. Under that direction the results, their proofs and the first version of the text were obtained with Astra; separate checks, made with Claude Fable 5.2, went through the proofs, recomputed the examples and the numbers in exact arithmetic and compared the cited results with their sources, and led to corrections. The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to a second AI system, Claude Fable 5.2, which checked the arguments in separate readings and corrected them where needed. The author is responsible for the content and for any errors. The results have not yet been peer reviewed.

See the section of that name in the paper.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive Board, or IMF management.

## Licence

Text, data and saved outputs: CC BY 4.0. Programs: MIT. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *The Limits of Policy Counterfactuals: Partial Identification, Strategic Interaction, and Optimal Experimentation.* Version 2.2, 23 December 2026. https://doi.org/10.5281/zenodo.25372833 (all versions); https://github.com/tatashbar/limits-of-policy-counterfactuals. See `CITATION.cff`.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
