# MLIP-26

Homework for the KTH course SH2150 Machine Learning in Physics, done by two people working together.
Repo: https://github.com/luk0-00/MLIP-26 (public, branch `main`).

`HW_1/` to `HW_3/` are finished assignments: don't change them. The current work is `HW_4/`, and everything below is about it.

## Files in `HW_4/`
- `HW4.pdf`: the assignment text. Read it before helping with a problem.
- `Assignment_4_P1.ipynb` to `Assignment_4_P5.ipynb`: one notebook per problem. **We work in these.**
- `Assignment_4.ipynb`: the original full notebook, kept as a reference. Don't edit it.
- `merge_notebooks.py`: joins P1-P5 into `Assignment_4_merged.ipynb`. Don't edit the merged file by hand, because each merge overwrites it.
- `schrodinger_data.mat`, `schrodinger_data_ood.mat`: the data, committed in the repo. Don't modify, move or rename them.

## Running
- Locally: run the notebooks from `HW_4/`.
- Colab: use the badge at the top of each notebook. The setup cell downloads the data if it's missing (P2 doesn't need it).

## Notebook rules
1. In P2-P5, all our work goes below the `# Problem N` heading, including extra imports. Everything above it is shared setup and is dropped when merging.
2. Don't rename, move or delete the `# Problem N` heading. The merge script looks for it.
3. All of P1 is kept when merging, so this doesn't apply there.
4. Each notebook must run on its own from a fresh kernel, and also after the earlier problems in the merged file. Avoid relying on leftover variables, and use specific names (e.g. `energy_cnn` instead of `model`).

## Dependencies between problems
- Problems 1, 2 and 4 are independent.
- Problem 3 reuses the network class from 1(e): copy it into P3 below the heading.
- Problem 5(d) uses the trained CNN from Problem 1: save its weights in P1 with `torch.save(...)`, then copy the class and load the weights in P5. If the energies were normalized, the mean and std are needed too.

## Git rules
- Pull before starting. Commit and push when done.
- Only one person edits a given notebook at a time, because notebook merge conflicts are hard to fix.
- Commit only the notebooks worked on. Ask before committing, pushing or changing shared files (the data, the merge script, the setup cells, this file).
- From Colab, save with File > Save a copy in GitHub. This replaces the whole file, so check first that nobody has pushed a newer version.

## Merging at the end
Run `python merge_notebooks.py` in `HW_4/`, then restart the kernel and run the merged notebook from top to bottom.

## How to help
- The course limits AI use: guide, explain, review and suggest, with small code snippets only. Don't write whole solutions or report text.
- Don't fill in the `TODO` / `???` parts unless asked about a specific one, and then help the user work it out.
- AI use has to be declared at the end of the assignment, so when asked, summarize what you helped with.
- If it isn't clear which problem the user is working on, ask.
