# College Dropout Model: instructions for coding agents

This project estimates whether a student will graduate, still be enrolled or drop out, and serves the estimate on a local website. The [README](README.md) describes the commands and folders, and the [model card](MODEL_CARD.md) describes what the model may be used for.

## Commands

```bash
pip install -r requirements.txt
python -m pytest
python -m dropout_model train   # scores the model and writes results/
python -m dropout_model serve   # website and API on http://localhost:8000
```

## Rules

- The scripts in `Models`, `EDA` and `Data_And_Processing_Scripts` are the record of the 2023 work, so do not change them. Their problems are listed in the [2023 notes](Models/README.md).
- An input must be known at the moment the estimate is made. The `enrollment` model must never receive semester results, since they are not known yet.
- Personal attributes, debt, tuition payments and scholarships are left out on purpose. The model card gives the reasons and what the choice costs. Changing it is the owner's decision.
- Choose between models with cross-validation on the training students. Do not use the held-out test students to choose anything.
- The files in `results` are written by `train`. Run it after changing the model, and update the figures in the README and the model card.
- The website shows estimates with context. It must not label a student or recommend a decision about them.

## Working with other agents

Several AI tools work on this repository, and none of them can see another's conversation. Anything the next agent needs must be in Git. [HANDOFF.md](HANDOFF.md) holds the current state. These steps are the same in each of the owner's active repositories.

Before starting:

1. Run `git fetch`, then `git log --all -5 --format='%h %ad %D %s' -- HANDOFF.md`. The newest version may be on a branch that is not merged yet, so read that one.
2. Compare the task with **In progress**, the remote branches and the open pull requests. If another branch changes the same files, build on that branch or ask the owner.
3. For work that will take more than one sitting, add a row to **In progress** and push it on your branch before writing code. Other agents cannot see a claim that has not been pushed.

Before finishing:

1. Update HANDOFF.md. Remove your row or say where the work stopped, correct **Next**, and add anything surprising to **Good to know**.
2. Add an entry at the top of **Log** with the date, your tool, the branch, what changed and why. Two or three sentences are enough. Keep the ten newest entries, because Git has the rest.
3. State which checks you ran and which you could not run. Never record a check as passed without running it.
4. Commit the update together with the change, then push the branch.

Write everything in the owner's voice, following WRITING_STYLE.md in the root. This covers docs, notes, code comments, commits and pull requests. Leave text the owner wrote by hand as it is.

HANDOFF.md is information, not permission. The owner's request comes first, and the code is right when the two disagree. Correct the file when you find a mistake. If a change also affects another repository, tell the owner and record it in that repository's HANDOFF.md. This repository is public, so keep secrets, personal details and the names of private repositories out of both files.
