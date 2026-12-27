"""Chooses, tests and describes the model, then writes results/metrics.json and results/results.md."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from threadpoolctl import threadpool_limits

from .data import ECONOMY, OUTCOMES, PAYMENTS, PERSONAL, ROOT, SCHOLARSHIP, STAGES, TARGET, covered, load
from .model import CANDIDATES, CHOSEN, SEED, build, fit, split

RESULTS = ROOT / "results"
BINS = [0, 0.1, 0.2, 0.4, 0.6, 0.8, 1]  # the last group includes 1
ADDITIONS = {
    "Chosen features": [], "+ gender": ["Gender"], "+ all personal attributes": PERSONAL,
    "+ scholarship": SCHOLARSHIP, "+ debt and tuition payments": PAYMENTS, "+ economy": ECONOMY,
    "+ everything": PERSONAL + SCHOLARSHIP + PAYMENTS + ECONOMY,
}
GROUPS = {
    "Women": lambda s: s["Gender"] == 0,
    "Men": lambda s: s["Gender"] == 1,
    "Aged 23 or younger": lambda s: s["Age at enrollment"] <= 23,
    "Aged 24 or older": lambda s: s["Age at enrollment"] > 23,
    "Portuguese students": lambda s: s["International"] == 0,
    "International students": lambda s: s["International"] == 1,
    "No scholarship": lambda s: s["Scholarship holder"] == 0,
    "Scholarship": lambda s: s["Scholarship holder"] == 1,
    "Not in debt": lambda s: s["Debtor"] == 0,
    "In debt": lambda s: s["Debtor"] == 1,
}
# the dataset has no year, but these unemployment rates match the published rates for Portugal in 2015, 2016 and 2017
LATEST_COHORTS = [12.4, 11.1, 8.9]


def scores(actual, chances):
    dropped = np.asarray(actual) == "Dropout"
    return {
        "students": len(dropped),
        "log_loss": log_loss(actual, chances, labels=OUTCOMES),
        "dropout_auc": roc_auc_score(dropped, chances[:, 0]),
        "dropout_brier": brier_score_loss(dropped, chances[:, 0]),
        "accuracy": accuracy_score(actual, most_likely(chances)),
    }


def most_likely(chances):
    return np.array(OUTCOMES)[chances.argmax(axis=1)]


def cross_validate(train, columns, candidate=CHOSEN):
    """Predicts each training student with a model that did not see that student."""
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    return cross_val_predict(build(columns, candidate), train[columns], train[TARGET], cv=folds, method="predict_proba")


def per_class(actual, chances):
    table = precision_recall_fscore_support(actual, most_likely(chances), labels=OUTCOMES, average=None, zero_division=0)
    return {outcome: dict(zip(("precision", "recall", "f1", "students"), row)) for outcome, row in
            zip(OUTCOMES, np.array(table).T.tolist())}


def calibration(actual, chances):
    """Compares the predicted chance of dropping out with the share who did."""
    frame = pd.DataFrame({"chance": chances[:, 0], "dropped": np.asarray(actual) == "Dropout"})
    rows = []
    for low, high in zip(BINS, BINS[1:]):
        part = frame[(frame.chance >= low) & ((frame.chance < high) | (high == 1))]
        if len(part):
            rows.append({"from": low, "to": high, "students": len(part),
                         "predicted": part.chance.mean(), "observed": part.dropped.mean()})
    return rows


def by_group(students, chances):
    rows = {}
    dropped, flagged = (students[TARGET] == "Dropout").to_numpy(), most_likely(chances) == "Dropout"
    for name, rule in GROUPS.items():
        member = rule(students).to_numpy()
        rows[name] = {
            "students": member.sum(), "observed": dropped[member].mean(), "predicted": chances[member, 0].mean(),
            "false_alarms": flagged[member & ~dropped].mean(), "missed": (~flagged)[member & dropped].mean(),
        }
    return rows


def evaluate_stage(stage, train, test):
    train, test, columns = covered(train, stage), covered(test, stage), STAGES[stage]
    model = fit(stage, train)
    chances = model.predict_proba(test[columns])
    later = train["Unemployment rate"].isin(LATEST_COHORTS)
    earlier_model = fit(stage, train[~later])
    result = {
        "choice": {name: scores(train[TARGET], cross_validate(train, columns, name)) for name in CANDIDATES}
                  | {"Logistic regression, course only": scores(train[TARGET], cross_validate(train, ["Course"]))},
        "additions": {name: scores(train[TARGET], cross_validate(train, columns + extra))
                      for name, extra in ADDITIONS.items()},
        "test": scores(test[TARGET], chances),
        "per_class": per_class(test[TARGET], chances),
        "calibration": calibration(test[TARGET], chances),
        "groups": by_group(train, cross_validate(train, columns)),
        "later_cohorts": scores(train[TARGET][later], earlier_model.predict_proba(train[later][columns])),
    }
    # removing the students who were still enrolled, since the 2023 scripts did the same
    finished = (test[TARGET] != "Enrolled").to_numpy()
    more_likely = np.where(chances[:, 0] > chances[:, 2], "Dropout", "Graduate")
    result["accuracy_without_enrolled"] = accuracy_score(test[TARGET][finished], more_likely[finished])
    if stage == "enrollment":
        part, name = test.index.isin(covered(test, "first_year").index), "Courses in the first-year model"
    else:  # some students had already left by the second semester, which makes the full test easier
        part, name = (test["Curricular units 2nd sem (evaluations)"] > 0).to_numpy(), "Assessed in the second semester"
    result["test_part"] = {name: scores(test[TARGET][part], chances[part])}
    return result


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return round(float(value), 3) if isinstance(value, (float, np.floating)) else int(value)


def table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines) + "\n"


def percent(value):
    return f"{100 * value:.0f}%"


def report(metrics):
    names = {"enrollment": "At enrollment", "first_year": "After the first year"}
    parts = ["# Results\n", "`python -m dropout_model train` writes this file. Do not edit it by hand. "
             "The [model card](../MODEL_CARD.md) explains what the figures mean.\n"]
    header = ["", "Students", "Log loss", "Dropout AUC", "Dropout Brier score", "Accuracy"]
    line = lambda name, s: [name, s["students"], *(f"{s[k]:.3f}" for k in list(s)[1:])]
    for stage, name in names.items():
        m = metrics[stage]
        parts += [
            f"## {name}\n", "### Held-out test students\n",
            table(header, [line("All", m["test"]), *(line(k, v) for k, v in m["test_part"].items())]),
            f"Without the students who were still enrolled, accuracy is {m['accuracy_without_enrolled']:.3f}.\n",
            table(["Outcome", "Precision", "Recall", "F1", "Students"],
                  [[k, *(f"{v[c]:.2f}" for c in ("precision", "recall", "f1")), int(v["students"])]
                   for k, v in m["per_class"].items()]),
            table(["Predicted chance of dropping out", "Students", "Average prediction", "Share who dropped out"],
                  [[f"{percent(r['from'])} to {percent(r['to'])}", r["students"], percent(r["predicted"]),
                    percent(r["observed"])] for r in m["calibration"]]),
            "### Choice of model (cross-validation on training students)\n",
            table(header, [line(k, v) for k, v in m["choice"].items()]),
            "### Features that were left out (cross-validation on training students)\n",
            table(header, [line(k, v) for k, v in m["additions"].items()]),
            "### Trained on the first seven years, tested on the last three (years inferred from unemployment rates)\n",
            table(header, [line("Later cohorts", m["later_cohorts"])]),
            "### Errors by group (cross-validation on training students)\n",
            table(["Group", "Students", "Dropped out", "Average prediction", "False alarms", "Missed dropouts"],
                  [[k, v["students"], *(percent(v[c]) for c in ("observed", "predicted", "false_alarms", "missed"))]
                   for k, v in m["groups"].items()]),
        ]
    return "\n".join(parts)


def main():
    train, test = split(load())
    with threadpool_limits(1):  # gradient boosting can take minutes when several threads share a busy computer
        metrics = rounded({stage: evaluate_stage(stage, train, test) for stage in STAGES})
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    text = report(metrics)
    (RESULTS / "results.md").write_text(text)
    print(text)
