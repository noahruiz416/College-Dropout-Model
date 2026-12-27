import json

import numpy as np
import pytest

from dropout_model import data, evaluate, model


@pytest.fixture(scope="module")
def students():
    return data.load()


@pytest.fixture(scope="module")
def halves(students):
    return model.split(students)


def test_dataset_is_the_published_one(students):
    assert students[data.TARGET].value_counts().to_dict() == {"Graduate": 2209, "Dropout": 1421, "Enrolled": 794}
    assert not students.isna().any().any() and not students.duplicated().any()
    for column, labels in [("Course", data.COURSES), ("Application mode", data.APPLICATION_MODES),
                           ("Previous qualification", data.QUALIFICATIONS)]:
        assert set(students[column]) == set(labels)


def test_split_is_fixed_and_separate(students, halves):
    train, test = halves
    assert (len(train), len(test)) == (3539, 885)
    assert not set(train.index) & set(test.index)
    assert train.index.equals(model.split(students)[0].index)


def test_inputs_are_known_in_time():
    late = [c for c in data.load() if "sem (" in c]
    assert not set(data.ENROLLMENT) & set(late)
    left_out = data.PERSONAL + data.PAYMENTS + data.SCHOLARSHIP + data.ECONOMY + [data.TARGET]
    assert not set(data.STAGES["first_year"]) & set(left_out)


def test_preprocessing_learns_from_training_students_only(halves):
    train = data.covered(halves[0], "first_year")
    scaler = model.fit("first_year")[0].named_transformers_["standardscaler"]
    numeric = [c for c in data.STAGES["first_year"] if c not in data.CODED]
    assert np.allclose(scaler.mean_, train[numeric].mean())


def test_test_students_get_the_same_preprocessing(halves):
    """The 2023 script scaled and encoded the training students only, so it predicted that everyone graduates."""
    test = data.covered(halves[1], "first_year")
    guesses = model.fit("first_year").predict(test[data.STAGES["first_year"]])
    assert set(guesses) == set(data.OUTCOMES)


def test_course_without_first_year_results_is_not_covered(students):
    animation = students[students["Course"] == data.NO_FIRST_YEAR_RECORD]
    assert len(animation) == 215
    assert (animation["Curricular units 1st sem (enrolled)"] == 0).sum() == 180
    rest = data.covered(students, "first_year")
    assert len(rest) == 4424 - 215 and (rest["Curricular units 1st sem (enrolled)"] > 0).all()


@pytest.mark.parametrize("stage", data.STAGES)
def test_saved_results_come_from_this_code(stage, halves):
    saved = json.loads((evaluate.RESULTS / "metrics.json").read_text())[stage]
    test = data.covered(halves[1], stage)
    chances = model.fit(stage).predict_proba(test[data.STAGES[stage]])
    assert evaluate.scores(test[data.TARGET], chances) == pytest.approx(saved["test"], abs=0.002)
    assert saved["test"]["log_loss"] < saved["choice"]["Outcome shares only"]["log_loss"]


def test_saved_report_matches_saved_metrics():
    metrics = json.loads((evaluate.RESULTS / "metrics.json").read_text())
    assert (evaluate.RESULTS / "results.md").read_text() == evaluate.report(metrics)


def test_calibration_counts_every_student_once():
    chances = np.array([[0.05, 0, 0.95], [0.1, 0, 0.9], [1.0, 0, 0]])
    rows = evaluate.calibration(["Graduate", "Dropout", "Dropout"], chances)
    assert sum(r["students"] for r in rows) == 3
