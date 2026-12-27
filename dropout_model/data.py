"""Loads the dataset and names its columns and codes."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "Data_And_Processing_Scripts" / "dataset.csv"

TARGET = "Target"
OUTCOMES = ["Dropout", "Enrolled", "Graduate"]  # the order scikit-learn uses

ENROLLMENT = ["Application mode", "Application order", "Course", "Previous qualification"]
FIRST_YEAR = [f"Curricular units {semester} sem ({measure})"
              for semester in ("1st", "2nd") for measure in ("enrolled", "approved", "grade")]
STAGES = {"enrollment": ENROLLMENT, "first_year": ENROLLMENT + FIRST_YEAR}

# leaving these columns out of the model, though evaluate.py measures what each group would add
PERSONAL = ["Gender", "Age at enrollment", "Marital status", "Nacionality", "International", "Displaced",
            "Educational special needs", "Mother's qualification", "Father's qualification",
            "Mother's occupation", "Father's occupation"]
PAYMENTS = ["Debtor", "Tuition fees up to date"]
SCHOLARSHIP = ["Scholarship holder"]
ECONOMY = ["Unemployment rate", "Inflation rate", "GDP"]

CODED = ["Application mode", "Course", "Previous qualification", "Marital status", "Nacionality",
         "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation"]

# 180 of the 215 students in this course have no first-year units recorded, so their zeros are missing data
NO_FIRST_YEAR_RECORD = 2

# using the labels from the appendix of Realinho et al. (2022)
COURSES = {
    1: "Biofuel Production Technologies", 2: "Animation and Multimedia Design", 3: "Social Service (evening)",
    4: "Agronomy", 5: "Communication Design", 6: "Veterinary Nursing", 7: "Informatics Engineering",
    8: "Equiniculture", 9: "Management", 10: "Social Service", 11: "Tourism", 12: "Nursing", 13: "Oral Hygiene",
    14: "Advertising and Marketing Management", 15: "Journalism and Communication", 16: "Basic Education",
    17: "Management (evening)",
}
APPLICATION_MODES = {
    1: "1st phase, general contingent", 2: "Ordinance No. 612/93", 3: "1st phase, special contingent (Azores)",
    4: "Holder of another higher course", 5: "Ordinance No. 854-B/99", 6: "International student (bachelor)",
    7: "1st phase, special contingent (Madeira)", 8: "2nd phase, general contingent",
    9: "3rd phase, general contingent", 10: "Ordinance No. 533-A/99, item b2 (different plan)",
    11: "Ordinance No. 533-A/99, item b3 (other institution)", 12: "Over 23 years old", 13: "Transfer",
    14: "Change of course", 15: "Technological specialization diploma holder", 16: "Change of institution or course",
    17: "Short cycle diploma holder", 18: "Change of institution or course (international)",
}
QUALIFICATIONS = {
    1: "Secondary education", 2: "Higher education, bachelor's degree", 3: "Higher education, degree",
    4: "Higher education, master's", 5: "Higher education, doctorate", 6: "Some higher education",
    7: "12th year of schooling, not completed", 8: "11th year of schooling, not completed",
    9: "Other, 11th year of schooling", 10: "10th year of schooling", 11: "10th year of schooling, not completed",
    12: "Basic education, 3rd cycle", 13: "Basic education, 2nd cycle", 14: "Technological specialization course",
    15: "Higher education, degree (1st cycle)", 16: "Professional higher technical course",
    17: "Higher education, master's (2nd cycle)",
}


def load():
    return pd.read_csv(DATASET, encoding="utf-8-sig")


def covered(students, stage):
    """Returns the students that a stage can describe."""
    if stage == "enrollment":
        return students
    return students[students["Course"] != NO_FIRST_YEAR_RECORD]
