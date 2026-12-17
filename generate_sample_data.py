"""Create reproducible, entirely synthetic examples for the portfolio demo."""

from __future__ import annotations

import csv
import random
from pathlib import Path

from medical_assistant import DATA_PATH, FEATURES


PROFILES = {
    "Cold-like pattern": {
        "cough": .75, "sore_throat": .65, "runny_nose": .8, "sneezing": .5,
        "fever": .2, "headache": .25,
    },
    "Flu-like pattern": {
        "fever": .9, "cough": .75, "sore_throat": .5, "body_aches": .85,
        "headache": .65, "runny_nose": .25,
    },
    "Allergy-like pattern": {
        "runny_nose": .8, "sneezing": .9, "itchy_eyes": .85,
        "cough": .2, "headache": .15,
    },
    "Stomach-illness pattern": {
        "nausea": .85, "diarrhea": .85, "fever": .25,
        "headache": .25, "body_aches": .15,
    },
    "Migraine-like pattern": {
        "headache": .95, "light_sensitivity": .85, "nausea": .55,
    },
    "Urinary-symptom pattern": {
        "urinary_burning": .9, "frequent_urination": .9, "fever": .15,
        "nausea": .1,
    },
}


def generate(path: Path = DATA_PATH, rows_per_class: int = 100) -> Path:
    rng = random.Random(42)
    rows = []
    for label, profile in PROFILES.items():
        for _ in range(rows_per_class):
            row = {feature: int(rng.random() < profile.get(feature, .025))
                   for feature in FEATURES}
            row["condition"] = label
            row["sample_id"] = len(rows) + 1
            rows.append(row)
    # Demonstrate a small amount of missing-data handling and duplicate removal.
    for index in range(0, len(rows), 37):
        feature = FEATURES[index % len(FEATURES)]
        rows[index][feature] = ""
    rows.extend(dict(row) for row in rows[:6])
    rng.shuffle(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id"] + FEATURES + ["condition"])
        writer.writeheader()
        writer.writerows(rows)
    return path


if __name__ == "__main__":
    print(f"Generated synthetic dataset: {generate()}")
