"""Educational symptom classification demo. Synthetic data is not clinical evidence."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "sample_patients.csv"
MODEL_PATH = ROOT / "artifacts" / "decision_tree.json"
REPORT_PATH = ROOT / "artifacts" / "evaluation.json"

SYMPTOMS = {
    "fever": "Fever",
    "cough": "Cough",
    "sore_throat": "Sore throat",
    "runny_nose": "Runny nose",
    "body_aches": "Body aches",
    "sneezing": "Sneezing",
    "itchy_eyes": "Itchy eyes",
    "nausea": "Nausea",
    "diarrhea": "Diarrhea",
    "headache": "Headache",
    "light_sensitivity": "Sensitivity to light",
    "urinary_burning": "Burning while urinating",
    "frequent_urination": "Frequent urination",
}
FEATURES = list(SYMPTOMS)
LABEL = "condition"
WARNING = (
    "Educational demo only. These labels are learned from synthetic examples, "
    "not validated for diagnosis, treatment, or triage. Consult a qualified clinician."
)
URGENT_WARNING = (
    "Chest pain, severe breathing trouble, or sudden weakness can be emergency signs. "
    "Seek emergency care or call your local emergency number now."
)


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Validate input, clean duplicates, and prepare numeric symptom features."""
    frame = pd.read_csv(path, keep_default_na=False, na_values=[""])
    missing = set(FEATURES + [LABEL]) - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(sorted(missing))}")
    before = len(frame)
    frame = frame.drop_duplicates().copy()
    unique_rows = len(frame)
    frame = frame[FEATURES + [LABEL]]
    frame[LABEL] = frame[LABEL].astype("string").str.strip()
    frame = frame.dropna(subset=[LABEL])
    frame = frame[frame[LABEL] != ""]
    for feature in FEATURES:
        try:
            frame[feature] = pd.to_numeric(frame[feature], errors="raise")
        except ValueError as exc:
            raise ValueError(f"{feature} must contain only 0, 1, or blank") from exc
        invalid = frame[feature].dropna().loc[lambda values: ~values.isin([0, 1])]
        if not invalid.empty:
            raise ValueError(f"{feature} must contain only 0, 1, or blank")
    counts = frame[LABEL].value_counts()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError("At least two condition classes with two rows each are required")
    return frame[FEATURES], frame[LABEL], {
        "rows_read": before,
        "rows_after_cleaning": len(frame),
        "duplicates_removed": before - unique_rows,
        "unlabeled_removed": unique_rows - len(frame),
        "missing_symptom_values": int(frame[FEATURES].isna().sum().sum()),
        "class_counts": {str(k): int(v) for k, v in counts.items()},
    }


def stratified_split(X: pd.DataFrame, y: pd.Series) -> tuple[list[int], list[int]]:
    rng = random.Random(42)
    training, test = [], []
    for label in sorted(y.unique()):
        indices = [i for i, value in enumerate(y) if value == label]
        rng.shuffle(indices)
        count = max(1, round(len(indices) * .25))
        test.extend(indices[:count])
        training.extend(indices[count:])
    return training, test


def gini(labels: list[str]) -> float:
    counts = Counter(labels)
    total = len(labels)
    return 1 - sum((count / total) ** 2 for count in counts.values())


def build_tree(rows: list[dict], labels: list[str], available: list[str],
               depth: int = 0) -> dict:
    counts = Counter(labels)
    majority = sorted(counts, key=lambda label: (-counts[label], label))[0]
    node = {"label": majority, "samples": len(labels)}
    if depth >= 6 or len(counts) == 1 or not available:
        return node
    best_feature, best_score = None, gini(labels)
    for feature in available:
        left = [labels[i] for i, row in enumerate(rows) if row[feature] == 0]
        right = [labels[i] for i, row in enumerate(rows) if row[feature] == 1]
        if min(len(left), len(right)) < 3:
            continue
        score = (len(left) * gini(left) + len(right) * gini(right)) / len(labels)
        if score < best_score - 1e-12:
            best_feature, best_score = feature, score
    if best_feature is None:
        return node
    node["feature"] = best_feature
    remaining = [feature for feature in available if feature != best_feature]
    for value, branch in ((0, "no"), (1, "yes")):
        selected = [i for i, row in enumerate(rows) if row[best_feature] == value]
        node[branch] = build_tree([rows[i] for i in selected],
                                  [labels[i] for i in selected], remaining, depth + 1)
    return node


def tree_predict(tree: dict, row: dict, path: list | None = None) -> str:
    node = tree
    while "feature" in node:
        if path is not None:
            path.append((node["feature"], row[node["feature"]]))
        node = node["yes" if row[node["feature"]] else "no"]
    return node["label"]


def evaluate(actual: list[str], predicted: list[str]) -> dict:
    labels = sorted(set(actual) | set(predicted))
    matrix = [[sum(a == true and p == guess for a, p in zip(actual, predicted))
               for guess in labels] for true in labels]
    scores = {}
    for index, label in enumerate(labels):
        tp = matrix[index][index]
        support = sum(matrix[index])
        predicted_count = sum(row[index] for row in matrix)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        scores[label] = {
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(2 * precision * recall / (precision + recall), 4)
            if precision + recall else 0.0,
            "support": support,
        }
    return {
        "accuracy": round(sum(a == p for a, p in zip(actual, predicted)) / len(actual), 4),
        "classification_report": scores,
        "confusion_matrix": {"labels": labels, "values": matrix},
    }


def train(data_path: Path = DATA_PATH, model_path: Path = MODEL_PATH,
          report_path: Path = REPORT_PATH) -> dict:
    X, y, cleaning = load_data(data_path)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    training, test = stratified_split(X, y)
    X_train, X_test = X.iloc[training], X.iloc[test]
    y_train, y_test = y.iloc[training].tolist(), y.iloc[test].tolist()
    # Imputation is fitted on training rows only, avoiding holdout leakage.
    fill_values = {feature: int(X_train[feature].mode(dropna=True).iloc[0])
                   if not X_train[feature].mode(dropna=True).empty else 0
                   for feature in FEATURES}
    train_rows = X_train.fillna(fill_values).astype(int).to_dict("records")
    test_rows = X_test.fillna(fill_values).astype(int).to_dict("records")
    tree = build_tree(train_rows, y_train, FEATURES)
    predictions = [tree_predict(tree, row) for row in test_rows]
    report = {
        "dataset": data_path.name,
        "data_origin": "synthetic demonstration data",
        "cleaning": cleaning,
        "split": {"training_rows": len(X_train), "test_rows": len(X_test),
                  "test_fraction": 0.25, "stratified": True, "random_seed": 42},
        **evaluate(y_test, predictions),
        "limitation": "Test results measure fit to synthetic labels only; they do not measure clinical performance.",
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(json.dumps({"tree": tree, "features": FEATURES,
                                      "fill_values": fill_values}, indent=2), encoding="utf-8")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def predict(symptoms: dict[str, int], model_path: Path = MODEL_PATH, *, path=None) -> str:
    if set(symptoms) != set(FEATURES) or any(value not in (0, 1) for value in symptoms.values()):
        raise ValueError("Provide a 0 or 1 for every listed symptom")
    bundle = json.loads(model_path.read_text(encoding="utf-8"))
    if bundle["features"] != FEATURES:
        raise ValueError("Model features differ from this version of the app; retrain the model")
    return tree_predict(bundle["tree"], symptoms, path)


def ask_yes_no(question: str) -> bool:
    while True:
        answer = input(f"{question} [y/n]: ").strip().lower()
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("Please answer y or n.")


def chat(model_path: Path = MODEL_PATH) -> None:
    if not model_path.exists():
        raise FileNotFoundError("No trained model found. Run: python medical_assistant.py train")
    print("\nPersonalised Medical Assistance — learning demo")
    print(WARNING)
    print("Use only fictional examples. Answer a few yes/no questions. Type Ctrl+C to stop.\n")
    while True:
        if (
            ask_yes_no("Do you have chest pain or pressure?") or
            ask_yes_no("Do you have severe trouble breathing?") or
            ask_yes_no("Do you have sudden weakness or trouble speaking?")
        ):
            print(f"\n{URGENT_WARNING}\n")
            return
        else:
            answers = {key: int(ask_yes_no(f"{label}?"))
                       for key, label in SYMPTOMS.items()}
            if not any(answers.values()):
                print("\nNo modeled symptoms were selected. No category shown.\n")
            else:
                path = []
                prediction = predict(answers, model_path, path=path)
                print(f"\nClosest synthetic pattern: {prediction}")
                print("Decision path through the synthetic tree:")
                for feature, value in path:
                    print(f"  {SYMPTOMS[feature]} = {'yes' if value else 'no'}")
                print(f"{WARNING}\n")
        if not ask_yes_no("Check another symptom set?"):
            break


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("train", help="Train and evaluate the Decision Tree")
    train_parser.add_argument("--data", type=Path, default=DATA_PATH)
    sub.add_parser("chat", help="Start the question-and-answer interface")
    args = parser.parse_args()
    if args.command == "train":
        report = train(args.data)
        print(f"Trained on {report['split']['training_rows']} rows; evaluated on "
              f"{report['split']['test_rows']} held-out rows.")
        print(f"Synthetic holdout accuracy: {report['accuracy']:.3f}")
        print(f"Model: {MODEL_PATH}\nEvaluation: {REPORT_PATH}")
        print(WARNING)
    else:
        try:
            chat()
        except (KeyboardInterrupt, EOFError):
            print("\nSession ended.")


if __name__ == "__main__":
    main()
