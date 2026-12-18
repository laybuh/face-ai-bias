import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

DATA_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RANDOM_SEED = 42
RACES = ["White", "Black", "East Asian", "Southeast Asian", "Indian", "Middle Eastern", "Latino_Hispanic"]
SHOWN_NAMES = {"Indian": "South Asian", "Latino_Hispanic": "Latino/Hispanic"}
GENDER_WORDS = {"Male": "men", "Female": "women"}

saved = {}


def load_data():
    if saved:
        return saved
    faces = np.load(os.path.join(DATA_FOLDER, "features.npz"))
    final_layer = np.load(os.path.join(DATA_FOLDER, "gender_final_layer.npz"))
    saved["features"] = dict(zip(faces["files"], faces["features"]))
    saved["weights"] = final_layer["weights"]
    saved["bias"] = final_layer["bias"]
    saved["test_labels"] = pd.read_csv(os.path.join(DATA_FOLDER, "fairface_label_val.csv"))
    saved["training_labels"] = pd.read_csv(os.path.join(DATA_FOLDER, "fairface_label_train.csv"))
    return saved


def shown_name(race):
    return SHOWN_NAMES.get(race, race)


def pick_photos(labels, counts):
    chosen = []
    for race in RACES:
        for gender in ["Male", "Female"]:
            how_many = counts.get(race, {}).get(gender, 0)
            if how_many == 0:
                continue
            matching = labels[(labels["race"] == race) & (labels["gender"] == gender)]
            if how_many > len(matching):
                raise ValueError("There are only " + str(len(matching)) + " " + shown_name(race) + " "
                                 + GENDER_WORDS[gender] + " photos available.")
            chosen.append(matching.sample(n=how_many, random_state=RANDOM_SEED))
    if not chosen:
        return labels.iloc[0:0]
    return pd.concat(chosen)


def add_features(photos, features):
    photos = photos[photos["file"].isin(features.keys())].copy()
    photos["features"] = [features[photo_file] for photo_file in photos["file"]]
    return photos


def percent_correct(rows, column):
    if len(rows) == 0 or column not in rows:
        return None
    return round(100 * float((rows[column] == rows["gender"]).mean()), 1)


def make_row(name, rows, has_retrained):
    return {
        "name": name,
        "photos": int(len(rows)),
        "original": percent_correct(rows, "original"),
        "retrained": percent_correct(rows, "retrained") if has_retrained else None,
    }


def build_results(test_photos, has_retrained):
    is_woman = test_photos["gender"] == "Female"
    summary = [
        make_row("All photos", test_photos, has_retrained),
        make_row("Men", test_photos[~is_woman], has_retrained),
        make_row("Women", test_photos[is_woman], has_retrained),
    ]
    by_race = []
    by_race_and_gender = []
    for race in RACES:
        race_rows = test_photos[test_photos["race"] == race]
        if len(race_rows) == 0:
            continue
        by_race.append(make_row(shown_name(race), race_rows, has_retrained))
        for gender in ["Male", "Female"]:
            rows = race_rows[race_rows["gender"] == gender]
            if len(rows) > 0:
                by_race_and_gender.append(make_row(shown_name(race) + " " + GENDER_WORDS[gender], rows,
                                                   has_retrained))
    return {"summary": summary, "by_race": by_race, "by_race_and_gender": by_race_and_gender}


def run_experiment(test_counts, training_counts):
    data = load_data()
    test_photos = pick_photos(data["test_labels"], test_counts)
    training_photos = pick_photos(data["training_labels"], training_counts)
    test_picked = len(test_photos)
    training_picked = len(training_photos)
    test_photos = add_features(test_photos, data["features"])
    training_photos = add_features(training_photos, data["features"])
    if len(test_photos) == 0:
        raise ValueError("No faces were found in the test photos.")

    test_features = np.stack(test_photos["features"])
    scores = test_features @ data["weights"] + data["bias"]
    test_photos["original"] = np.where(scores[:, 0] > scores[:, 1], "Female", "Male")

    notes = []
    has_retrained = training_photos["gender"].nunique() == 2
    if has_retrained:
        model = LogisticRegression(max_iter=3000)
        model.fit(np.stack(training_photos["features"]), list(training_photos["gender"]))
        test_photos["retrained"] = model.predict(test_features)
    elif len(training_photos) > 0:
        notes.append("Retraining needs at least one man and one woman in the training photos, "
                     "so only the original AI was tested.")
    test_skipped = test_picked - len(test_photos)
    training_skipped = training_picked - len(training_photos)
    if test_skipped:
        notes.append(str(test_skipped) + " test photos were skipped because no face was found.")
    if training_skipped:
        notes.append(str(training_skipped) + " training photos were skipped because no face was found.")

    results = build_results(test_photos, has_retrained)
    results["has_retrained"] = bool(has_retrained)
    results["notes"] = notes
    results["test_total"] = int(len(test_photos))
    results["training_total"] = int(len(training_photos))
    return results
