"""The model: logistic regression with three outcomes, fitted on the training students."""
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CODED, STAGES, TARGET, covered, load

SEED = 2022
CHOSEN = "Logistic regression"
CANDIDATES = {
    "Outcome shares only": lambda: DummyClassifier(strategy="prior"),
    CHOSEN: lambda: LogisticRegression(max_iter=1000),
    "Random forest": lambda: RandomForestClassifier(400, min_samples_leaf=5, random_state=SEED),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=150, random_state=SEED),
}


def split(students):
    """Holds out 20% of students. They are never used to choose or fit anything."""
    return train_test_split(students, test_size=0.2, stratify=students[TARGET], random_state=SEED)


def build(columns, candidate=CHOSEN):
    """Preprocessing is inside the pipeline, so it learns from the training students only."""
    coded = [c for c in columns if c in CODED]
    preprocess = make_column_transformer(
        (OneHotEncoder(min_frequency=20, handle_unknown="infrequent_if_exist", sparse_output=False), coded),
        (StandardScaler(), [c for c in columns if c not in coded]),
    )
    return make_pipeline(preprocess, CANDIDATES[candidate]())


def fit(stage, train=None):
    """Fits the model for one stage. The website serves exactly the model that evaluate.py scores."""
    train = covered(split(load())[0] if train is None else train, stage)
    return build(STAGES[stage]).fit(train[STAGES[stage]], train[TARGET])
