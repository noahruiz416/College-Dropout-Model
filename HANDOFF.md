# Handoff

This file holds the current state of this repository for the next person or agent. [AGENTS.md](AGENTS.md) explains when to read and update it.

**Updated:** 2026-12-27

## State

The first runnable version is finished on `claude/sharp-maxwell-ig09au` and is waiting for the owner to review it. It has one model for enrollment, one for after the first year, a local website, tests and a model card. The `main` branch only has the 2023 scripts and data.

## In progress

| Task | Branch | Who | Where it stands |
| --- | --- | --- | --- |
| None | | | |

## Next

1. The owner reviews the branch and decides whether to merge it into `main`.
2. The owner decides whether the website should be put online, and where. It has only been run locally.
3. The owner decides whether debt, tuition payments and scholarships should stay out of the model. They raise the dropout AUC at enrollment from 0.710 to 0.778 (debt and tuition) or 0.735 (scholarship), but the dataset does not say when they were recorded.
4. The owner chooses a license for the code. The dataset has its own license, CC BY 4.0, which requires attribution.
5. The UCI copy of the dataset also has the admission grade and the grade of the previous qualification, which are both known at enrollment. In a quick test they changed the enrollment AUC from 0.717 to 0.721 in cross-validation with age included, so adding them would help little.

## Good to know

- `cleaned_data.csv` has the student's marital status in all four columns about the parents. Because of this, use `dataset.csv`.
- The category codes in `dataset.csv` are numbered from 1 and differ from the codes on the UCI page. The labels in `dropout_model/data.py` come from the published paper, and the UCI codes match them one to one.
- The website fits the model on the training students when it is first used, so there is no saved model file to keep up to date.
- `train` limits itself to one thread. With several threads on a busy computer, gradient boosting took minutes and not seconds.
- `serve` stops if another program is using port 8000. Another port can be given with `--port`.

## Log

**2026-12-27, Claude Code, `claude/sharp-maxwell-ig09au`.** A request with `NaN` or half a character made the website answer with a server error, because the error message repeated the input. It now answers 422 without the input. `pytest` gave 29 passed.

**2026-12-27, Claude Code, `claude/sharp-maxwell-ig09au`.** Reviewed the branch by calculating the scores again with separate code and running four of the five 2023 cleaning and model scripts again, and the figures matched. The README and the model card now say more plainly why 0.907 and 0.748 are favorable, and that the dataset counts a change of course or institution as dropping out. The website no longer shows 0% or 100%, warns about its errors on older students and gives the years stated in the paper. `serve` has a `--port` option. `pytest` gave 23 passed, `train` reproduced every figure, and the website was tried in Chromium. No screen reader was used, and the workflow has not run on GitHub.

**2026-12-27, Claude Code, `claude/sharp-maxwell-ig09au`.** Added WRITING_STYLE.md and asked agents to follow it in AGENTS.md, since the owner wants new text to match their own writing. After that we revised the wording of the code comments and AGENTS.md. No figure, command or original text from 2023 changed. `pytest` gave 22 passed.

**2026-12-27, Claude Code, `claude/sharp-maxwell-ig09au`.** Ran the 2023 scripts and wrote down what works and what was wrong in [Models/README.md](Models/README.md). Added the `dropout_model` package, its results, a local website, tests, a model card, agent notes and a test workflow. In a new clone and virtual environment on Python 3.13, `pytest` gave 22 passed and `train` reproduced the files in `results`. The website was checked in Chromium at phone and desktop width, including wrong input. The workflow has not run on GitHub, and no screen reader was used.
