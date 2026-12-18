# The Limits of Policy Counterfactuals: Partial Identification, Strategic Interaction, and Optimal Experimentation

**Work in progress.** This text is still being revised. The latest version is always in this repository: check here for updates.

The Limits of Economic Policy — Research Series, Paper III. Paper I: [The Limits of Economic Reform: Political Implementability, Private Information, and Credible Compensation](https://github.com/tatashbar/limits-of-economic-reform). Paper II: [The Limits of Rational Expectations: Belief Misspecification, Equilibrium Robustness, and Welfare](https://github.com/tatashbar/limits-of-rational-expectations).

Tohid Atashbar. Version 1.0, 18 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25372833 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.25372834

## What this is

A paper (`paper/limits_of_policy_counterfactuals.pdf`, with its LaTeX source `paper/limits_of_policy_counterfactuals.tex`, one file with the reference list inside, and the figure `paper/mean_width_by_distance.pdf` that it includes), thirteen programs that recompute the numbers of the paper and test its theorems on examples (`code/`), and their saved outputs (`code/outputs/`).

## The question

A subsidy changes one firm's return; its expansion raises the return to a supplier, whose expansion in turn makes the first firm more productive. Data on both firms under every old subsidy can leave the strength of this feedback unresolved. How far can the prediction of an untried policy then miss? The paper answers this for complete-information games in which each player chooses a capacity in [0,1], marginal costs have known lower and upper slopes, the direct return to each player is Lipschitz in a distance between policies, investments interact through nondecreasing spillover schedules with known concave moduli, and the selection of an equilibrium is unrestricted.

## Results and their status

Statement numbers are those of version 1.0.

1. **Theorem 1 (an exact finite test) and Lemma 2.** With piecewise-linear moduli, finitely many tried and target policies, a finite (possibly very large) family of linear programs tests the data and gives the exact set of joint predictions. *Proved; tested on random instances in exact rational arithmetic.*
2. **Theorem 3 (sharp bound on disagreement).** The largest disagreement over all data the tried policies could have produced is w'u, where u is the greatest fixed point of an explicit monotone map that depends on the distance to the nearest tried policy; a technology audit of a spillover schedule replaces 2 omega(h/2) by omega(h) in the map. One pair of economies attains the bound at all untried policies at once. *Proved; tested exactly.*
3. **Theorem 4 and Proposition 7 (unique equilibria).** With positive Lipschitz constants and a positive distance, the bound is attained by economies with a unique equilibrium at every policy, at one target (Theorem 4) or at finitely many (Proposition 7). *Proved; tested exactly.*
4. **Propositions 5 and 6 (selection alone; vanishing distance).** The width due only to the choice of equilibrium is w'u(0,E); for piecewise-linear moduli it is positive exactly when a spectral radius is at least one. *Proved; Proposition 5's attaining economy tested exactly and its upper bound in floating point; Proposition 6 tested with exact linear programs and the spectral radius in floating point.*
5. **Theorem 8 and Proposition 9 (what information is worth buying).** The least worst-case cost of pilot policies and technology audits that guarantees prediction tolerances is a covering problem in the widths of Theorem 3; adaptive purchases do not lower it; choosing audits encodes a knapsack problem. *Proved; the example is recomputed exactly.*
6. **Theorem 10 and Proposition 11 (regret).** Exact deterministic and lottery regret over the joint welfare set; for a binary adoption decision the known minimax-regret values of Manski (2007, 2009) give at most half the width without randomization and one quarter with it, attained by the pair of Theorem 3. *Proved; part (i) of Proposition 11 is quoted from Manski; tested exactly.*
7. **Two-firm example (Section 11).** Predicted average capacity use 3/16 and 13/16 (error at least 5/16 for any single forecast); auditing both schedules cuts the worst error to 7/32; every economy has a unique equilibrium. *Computed in exact rational arithmetic, also as a maximum over all histories.*
8. **Extensions.** Propositions 12 and 13 (strategic substitutes with a known interaction matrix; the closed form needs a P-matrix and short distances), Proposition 14 (audits on a grid), Proposition 15 (finite dynamic games, decidable by quantifier elimination). *Proved under the stated hypotheses; Propositions 12 and 13 tested exactly; Proposition 14 partly exactly and partly in floating point; Proposition 15 not tested by a program.*

## What is known and is used as such

Bounding equilibrium outcomes by piecewise-linear programs (Reguant and Pareschi 2023) and finite linear tests of Nash play (Carvajal, Deb, Fenske and Quah 2013; Lazzati, Quah and Shirai 2025); least and greatest equilibria and the jump between them in saturated networks (Massai, Como and Fagnani 2022); the Perron-Frobenius theorem; the minimax-regret rule for a binary choice (Manski 2007, 2009); the uniqueness argument for positive fixed points of concave maps (Kennan 2001); the characterization of P-matrices used by Chen and Xiang (2007); real quantifier elimination. Section 16 of the paper gives all comparisons.

## Limits

The class is narrow: known slope bounds, Lipschitz constants, moduli and exposure weights, exact population data, complete information and deterministic selection. Theorem 3 is a worst case over histories and need not be sharp for the data in hand (Theorem 1 is the fixed-data answer, and its size grows quickly). In the signed extension the interaction matrix must be known. Nothing here covers endogenous information, political changes or state transitions, and nothing has been tested on empirical data.

## How to check

From the repository root, with Python 3 and the packages of `requirements.txt` (z3-solver, numpy, matplotlib):

    python3 -I -B code/two_firm/example.py

Each program prints what it checks and ends with `RESULT: PASS`; `bash replay.sh` runs all thirteen (about nine minutes in all) and `code/README.md` describes each one and its run time. The saved outputs are in `code/outputs/`. `bash build.sh` typesets the paper in a new folder. `MANIFEST.sha256` lists the SHA-256 of every file (text files read with LF line ends).

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI) and Claude Fable 5.2 (Anthropic), along with his own AI modeling tool, Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance. The author chose the problem, directed the work at each stage, decided which results to pursue and set the standards of verification. Under that direction the results, their proofs and the first version of the text were obtained with Astra; separate checks, made with Claude Fable 5.2, went through the proofs, recomputed the examples and the numbers in exact arithmetic and compared the cited results with their sources, and led to corrections. The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to a second AI system, Claude Fable 5.2, which checked the arguments in separate readings and corrected them where needed. The author is responsible for the content and for any errors. The results have not yet been peer reviewed.

See the section of that name in the paper.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive Board, or IMF management.

## Licence

Text, data and saved outputs: CC BY 4.0. Programs: MIT. See `LICENSE`.

> This repository is part of my **experiments** with [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio), using different AI models ([summary of all repositories](https://github.com/tatashbar/tatashbar/blob/main/REPOSITORIES.md)). I choose each problem, suggest how to attack it, and guide the work step by step. I follow the main reasoning, and accept it, reject it, or suggest another way. I usually do not read every line of the texts or the code, except in specific cases. So if you ask me later about a specific line, I will most probably need to go back and read it to refresh my memory. Any errors are mine. The results are not yet peer reviewed.
