import os

from flask import Flask, jsonify, render_template, request

from experiment import run_experiment

RACES = [
    ("White", "White"),
    ("Black", "Black"),
    ("East Asian", "East Asian"),
    ("Southeast Asian", "Southeast Asian"),
    ("Indian", "South Asian"),
    ("Middle Eastern", "Middle Eastern"),
    ("Latino_Hispanic", "Latino/Hispanic"),
]
LIMITS = {"test": 75, "train": 150}
STARTING_VALUES = {"test": 50, "train": 50}

app = Flask(__name__)


def show_page():
    return render_template("index.html", races=RACES, limits=LIMITS, starting_values=STARTING_VALUES)


def show_about():
    return render_template("about.html")


def read_counts(data, kind):
    counts = {}
    for race, name in RACES:
        counts[race] = {}
        for gender in ["Male", "Female"]:
            value = data.get(kind, {}).get(race, {}).get(gender, 0)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > LIMITS[kind]:
                raise ValueError("Use whole numbers from 0 to " + str(LIMITS[kind]) + " for "
                                 + ("test" if kind == "test" else "training") + " photos.")
            counts[race][gender] = value
    return counts


def start_run():
    data = request.get_json(silent=True) or {}
    try:
        test_counts = read_counts(data, "test")
        training_counts = read_counts(data, "train")
    except ValueError as error:
        return jsonify(error=str(error)), 400
    if sum(sum(genders.values()) for genders in test_counts.values()) == 0:
        return jsonify(error="Add at least one test photo."), 400
    try:
        return jsonify(results=run_experiment(test_counts, training_counts))
    except ValueError as error:
        return jsonify(error=str(error)), 400


app.add_url_rule("/", "home", show_page)
app.add_url_rule("/about", "about", show_about)
app.add_url_rule("/run", "run", start_run, methods=["POST"])

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("Open this in your web browser:  http://localhost:" + str(port))
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=port)
