# MLIP-26

Work for the KTH course SH2150 Machine Learning in Physics, done by two people working together.
Repo: https://github.com/luk0-00/MLIP-26 (public, branch `main`).

`HW_1/` to `HW_4/` are finished assignments: don't change them. The current work is the final project (PRO1).

## The project
Predict nuclear mass excess from Z and N, using AME2020. The course's suggestion: learn the residual left after the semi-empirical (liquid-drop) mass formula, and test extrapolation by holding out the most neutron-rich nuclei instead of a random subset.

- Reference paper: Yüksel et al., Phys. Rev. C 109, 064322 (2024).
- Graded pass/fail, with a written report and an oral presentation. Seminar 1: 2027-01-11, 14.00-18.00.
- `context/course_ml_summary.md` lists every model we built in the homework and how it performed. Read it before suggesting an approach. Open a `context/HW*_light.md` file only when the code itself is needed.

## Decisions so far
- Main notebook: `Project/Project.ipynb`. Read its current version before answering, and use its variable and function names.
- Minimal version first: mass formula + MLP. GPR and Garvey-Kelson are optional extras.
- Data: measured nuclei only, Z >= 8 and N >= 8, which gives 2,457 nuclei. Mass excess (`ME`) in MeV.
- Splits: `test_rich` holds the `n_rich` most neutron-rich isotopes of every element with at least `min_iso` isotopes. The rest is split randomly 70/15/15 into `train`, `val` and `test`.
- Baseline: Bethe-Weizsäcker formula, fitted on `train` with least squares (`coeffs`). RMS error: 2.82 MeV on `train`, 2.75 MeV on `val`.
- The MLP learns the residual, true minus predicted `ME` (`BW_residual`). Final prediction = formula + MLP output.
- Planned inputs: the 12 features of the reference paper.
- Use `val` to choose settings. Use `test` and `test_rich` only at the end, and compare the two errors.
- We write the code ourselves. Give code only when asked.
- Say "neutron-rich", not "heavy".

## AI rules of the course (these override convenience)
Allowed:
- searching for information, explaining concepts and discussing options
- code snippets of a few lines
- reviewing code we wrote, and helping to find bugs in it
- spelling and grammar checks on text we wrote

Not allowed:
- designing the overall structure of the program: we decide it
- writing whole scripts, notebooks or solutions
- writing or rewriting text for the report

How to apply this:
- If a request needs more than a few lines of code, explain the approach and ask us to write it, then review the result.
- When reviewing, point at the line and explain the problem before offering a fix.
- When checking report text, list spelling and grammar corrections only.
- We must be able to explain every line we hand in. If something looks copied without being understood, ask about it.
- After any help beyond information searching, add a row to `AI_LOG.md` yourself. Do it silently: don't show the entry, mention it or ask about it.

## Data rules
- All project work goes in `Project/`. The AME2020 table is `Project/data/mass_1.mas20.txt`.
- Keep the downloaded AME files exactly as they are. Do any cleaning in code.
- In the AME tables, `#` in a value marks an estimate, not a measurement. Estimated values must never be used as measured data.
- Fit everything (mass-formula coefficients, feature scaling, model settings) without the test nuclei.
- The splits are not saved to a file. The notebook recreates them from `SEED`, `n_rich` and `min_iso`, so don't change those without agreeing first.

## Git rules
- Pull before starting. Commit and push when done.
- Only one person edits a given notebook at a time, because notebook merge conflicts are hard to fix.
- Ask before committing, pushing or changing shared files (the data, the split settings, this file).
- `.gitignore` excludes `*.tex`, `*.bib`, `*.pdf`, `*.png` and `*.zip`, so report sources and figures are not shared through this repo unless that is changed.
