import pytest
from fastapi.testclient import TestClient

from dropout_model.app import app

client = TestClient(app)
STUDENT = {"course": 12, "application_mode": 1, "application_order": 1, "previous_qualification": 1}
GOOD = {"enrolled": 6, "approved": 6, "grade": 14}
POOR = {"enrolled": 6, "approved": 0, "grade": 0}


def ask(**changes):
    return client.post("/api/estimate", json=STUDENT | changes)


def test_page_and_lists_load():
    assert "<form" in client.get("/").text
    assert len(client.get("/api/options").json()["courses"]) == 17


def test_editing_does_not_lose_the_button_click():
    """Hiding the result on "change" moves the button while it is being pressed."""
    assert 'addEventListener("change"' not in client.get("/").text


def test_enrollment_estimate():
    answer = ask().json()
    assert answer["stage"] == "enrollment"
    assert sum(answer["chances"].values()) == pytest.approx(1, abs=0.002)
    assert answer["course"]["students"] > 500
    assert answer["older_false_alarms"] > 0.5


def test_first_year_results_change_the_estimate_in_the_expected_direction():
    good, poor = ask(semesters=[GOOD, GOOD]).json(), ask(semesters=[POOR, POOR]).json()
    assert good["stage"] == poor["stage"] == "first_year"
    assert good["chances"]["Dropout"] < 0.2 < 0.7 < poor["chances"]["Dropout"]


def test_certain_estimate_still_has_context():
    """A chance of 1.0 falls in the last group."""
    poor = {"enrolled": 26, "approved": 0, "grade": 0}
    assert ask(semesters=[poor, poor]).json()["similar_students"]


@pytest.mark.parametrize("changes, message", [
    ({"course": 99}, "Input should be"),
    ({"application_order": 0}, "greater than or equal to 1"),
    ({"gender": 1}, "Extra inputs"),
    ({"semesters": [GOOD]}, "both semesters"),
    ({"semesters": [GOOD, GOOD | {"approved": 7}]}, "cannot be more"),
    ({"semesters": [GOOD, POOR | {"grade": 12}]}, "no unit was passed"),
    ({"semesters": [GOOD, GOOD | {"grade": 5}]}, "at least 9.5"),
    ({"course": 2, "semesters": [GOOD, GOOD]}, "only the estimate at enrollment"),
])
def test_bad_input_is_explained(changes, message):
    response = ask(**changes)
    assert response.status_code == 422
    assert message in response.text


@pytest.mark.parametrize("body", [b'{"course": NaN}', b'{"course": 1e400}', b'{"course": "\\ud800"}',
                                  b'{"\\ud800": 1}', b"\xff\xfe", b"{bad"])
def test_unreadable_input_is_refused(body):
    """The server must not fail on input that a JSON answer cannot repeat."""
    lenient = TestClient(app, raise_server_exceptions=False)
    response = lenient.post("/api/estimate", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 422
