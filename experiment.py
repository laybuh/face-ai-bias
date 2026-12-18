import json
import os
import pickle
import sys
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd

import settings

RACES = ["White", "Black", "East Asian", "Southeast Asian", "Indian", "Middle Eastern", "Latino_Hispanic"]
SHOWN_NAMES = {"Indian": "South Asian", "Latino_Hispanic": "Latino/Hispanic"}
GENDER_WORDS = {"Male": "men", "Female": "women"}
FEATURES_FILE = "deepface_gender_features_" + settings.FACE_FINDER + ".pkl"
STATUS_FILE = "status.json"

status = {}


def shown_name(race):
    return SHOWN_NAMES.get(race, race)


def save_status(**changes):
    status.update(changes)
    temporary_file = STATUS_FILE + ".tmp"
    with open(temporary_file, "w") as status_file:
        json.dump(status, status_file)
    for attempt in range(50):
        try:
            os.replace(temporary_file, STATUS_FILE)
            return
        except PermissionError:
            time.sleep(0.1)
    os.replace(temporary_file, STATUS_FILE)


def load_saved_features():
    if os.path.exists(FEATURES_FILE):
        with open(FEATURES_FILE, "rb") as saved_file:
            return pickle.load(saved_file)
    return {}


def save_features(saved_features):
    temporary_file = FEATURES_FILE + ".tmp"
    with open(temporary_file, "wb") as saved_file:
        pickle.dump(saved_features, saved_file)
    os.replace(temporary_file, FEATURES_FILE)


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
            chosen.append(matching.sample(n=how_many, random_state=settings.RANDOM_SEED))
    if not chosen:
        return labels.iloc[0:0]
    return pd.concat(chosen)


def load_gender_parts():
    from deepface.models.demography import Gender
    from tensorflow.keras.models import Model

    gender_model = Gender.load_model()
    final_layer = gender_model.get_layer("predictions")
    feature_model = Model(inputs=gender_model.input, outputs=final_layer.input)
    final_weights, final_bias = final_layer.get_weights()
    return feature_model, final_weights.reshape(4096, 2), final_bias


def make_features(photo_path, feature_model):
    from deepface import DeepFace
    from deepface.modules import preprocessing

    if not os.path.exists(photo_path):
        raise FileNotFoundError("Missing photo: " + photo_path)
    try:
        faces = DeepFace.extract_faces(img_path=photo_path, detector_backend=settings.FACE_FINDER,
                                       enforce_detection=True, align=True)
    except ValueError as error:
        if "could not be detected" in str(error).lower():
            return None
        raise
    face = faces[0]["face"][:, :, ::-1]
    face = preprocessing.resize_image(img=face, target_size=(224, 224))
    features = feature_model(face, training=False).numpy()
    return features.reshape(-1).astype(np.float32)


def add_features(photos, saved_features):
    features = []
    for photo_file in photos["file"]:
        features.append(saved_features.get(photo_file))
    photos = photos.copy()
    photos["features"] = features
    return photos[photos["features"].notna()], int(photos["features"].isna().sum())


def find_new_faces(all_photos, saved_features, feature_model):
    new_files = [photo_file for photo_file in dict.fromkeys(all_photos["file"]) if photo_file not in saved_features]
    for number, photo_file in enumerate(new_files, start=1):
        photo_path = os.path.join(settings.FAIRFACE_FOLDER, photo_file)
        saved_features[photo_file] = make_features(photo_path, feature_model)
        if number % 25 == 0 or number == len(new_files):
            save_features(saved_features)
            save_status(step="Finding faces in new photos (" + str(number) + " of " + str(len(new_files)) + ")",
                        progress=0.1 + 0.8 * number / len(new_files))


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


def main():
    with open(sys.argv[1], "r") as settings_file:
        run_settings = json.load(settings_file)
    status.update({"run_id": run_settings["run_id"], "state": "running"})
    save_status(step="Picking photos", progress=0.02)

    test_labels = pd.read_csv(os.path.join(settings.FAIRFACE_FOLDER, "fairface_label_val.csv"))
    training_labels = pd.read_csv(os.path.join(settings.FAIRFACE_FOLDER, "fairface_label_train.csv"))
    test_photos = pick_photos(test_labels, run_settings["test"])
    training_photos = pick_photos(training_labels, run_settings["train"])

    save_status(step="Loading the face AI", progress=0.05)
    feature_model, final_weights, final_bias = load_gender_parts()
    saved_features = load_saved_features()
    find_new_faces(pd.concat([test_photos, training_photos]), saved_features, feature_model)

    save_status(step="Checking the AI's guesses", progress=0.92)
    test_photos, test_skipped = add_features(test_photos, saved_features)
    training_photos, training_skipped = add_features(training_photos, saved_features)
    if len(test_photos) == 0:
        raise ValueError("No faces were found in the test photos.")

    test_features = np.stack(test_photos["features"])
    scores = test_features @ final_weights + final_bias
    test_photos["original"] = np.where(scores[:, 0] > scores[:, 1], "Female", "Male")

    notes = []
    has_retrained = training_photos["gender"].nunique() == 2
    if has_retrained:
        save_status(step="Retraining the AI", progress=0.96)
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(max_iter=3000)
        model.fit(np.stack(training_photos["features"]), list(training_photos["gender"]))
        test_photos["retrained"] = model.predict(test_features)
    elif len(training_photos) > 0:
        notes.append("Retraining needs at least one man and one woman in the training photos, "
                     "so only the original AI was tested.")
    if test_skipped:
        notes.append(str(test_skipped) + " test photos were skipped because no face was found.")
    if training_skipped:
        notes.append(str(training_skipped) + " training photos were skipped because no face was found.")

    results = build_results(test_photos, has_retrained)
    results["has_retrained"] = bool(has_retrained)
    results["notes"] = notes
    results["test_total"] = int(len(test_photos))
    results["training_total"] = int(len(training_photos))
    save_status(state="done", step="Done", progress=1.0, results=results)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        save_status(state="error", error=str(error))
        raise
