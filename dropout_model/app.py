"""A local website and API. Nothing that a visitor enters is stored."""
import json
from functools import cache
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .data import APPLICATION_MODES, COURSES, NO_FIRST_YEAR_RECORD, OUTCOMES, QUALIFICATIONS, STAGES, TARGET, load
from .evaluate import RESULTS
from .model import fit, split

PAGE = Path(__file__).with_name("index.html")
PASS_MARK = 9.5  # Portuguese grades run from 0 to 20

app = FastAPI(title="College Dropout Model")


@app.exception_handler(RequestValidationError)
async def explain_bad_input(request, error):
    """Leaves out the input, which can hold NaN or characters that a JSON answer cannot repeat."""
    detail = [{key: item[key] for key in ("type", "loc", "msg")} for item in error.errors()]
    return Response(json.dumps({"detail": detail}), 422, media_type="application/json")


class Semester(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enrolled: Annotated[int, Field(ge=1, le=26)]
    approved: Annotated[int, Field(ge=0, le=26)]
    grade: Annotated[float, Field(ge=0, le=20, allow_inf_nan=False)]

    @model_validator(mode="after")
    def consistent(self):
        if self.approved > self.enrolled:
            raise ValueError("Units passed cannot be more than units enrolled.")
        if self.approved == 0 and self.grade != 0:
            raise ValueError("The average grade covers passed units only, so enter 0 when no unit was passed.")
        if self.approved > 0 and self.grade < PASS_MARK:
            raise ValueError(f"The average grade of passed units must be at least {PASS_MARK}.")
        return self


class Student(BaseModel):
    model_config = ConfigDict(extra="forbid")
    course: Literal[tuple(COURSES)]
    application_mode: Literal[tuple(APPLICATION_MODES)]
    application_order: Annotated[int, Field(ge=1, le=6)]
    previous_qualification: Literal[tuple(QUALIFICATIONS)]
    semesters: Annotated[list[Semester], Field(max_length=2)] = []


@cache
def models():
    return {stage: fit(stage) for stage in STAGES}


@cache
def training_students():
    return split(load())[0]


@cache
def metrics():
    return json.loads((RESULTS / "metrics.json").read_text())


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(PAGE)


@app.get("/api/options")
def options():
    return {"courses": COURSES, "application_modes": APPLICATION_MODES, "qualifications": QUALIFICATIONS,
            "no_first_year_record": NO_FIRST_YEAR_RECORD}


@app.post("/api/estimate")
def estimate(student: Student):
    if len(student.semesters) == 1:
        raise HTTPException(422, "Enter both semesters or neither.")
    stage = "first_year" if student.semesters else "enrollment"
    if stage == "first_year" and student.course == NO_FIRST_YEAR_RECORD:
        raise HTTPException(422, "The dataset has almost no first-year results for this course, "
                                 "so only the estimate at enrollment is available.")
    values = [student.application_mode, student.application_order, student.course, student.previous_qualification]
    for semester in student.semesters:
        values += [semester.enrolled, semester.approved, semester.grade]
    row = pd.DataFrame([values], columns=STAGES[stage])
    chances = models()[stage].predict_proba(row)[0]

    similar = next((row for row in metrics()[stage]["calibration"] if row["from"] <= chances[0] <= row["to"]), None)
    classmates = training_students().query("Course == @student.course")[TARGET]
    return {
        "stage": stage,
        "chances": dict(zip(OUTCOMES, chances.round(3).tolist())),
        "similar_students": similar,
        "older_false_alarms": metrics()[stage]["groups"]["Aged 24 or older"]["false_alarms"],
        "course": {"students": len(classmates),
                   "shares": {o: round(float((classmates == o).mean()), 3) for o in OUTCOMES}},
    }
