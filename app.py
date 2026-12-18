import json
import os
import subprocess
import sys
import uuid

from flask import Flask, jsonify, render_template, request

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
STATUS_FILE = "status.json"
SETTINGS_FILE = "run_settings.json"
LOG_FILE = "run_log.txt"

app = Flask(__name__)
running_program = None


def is_running():
    return running_program is not None and running_program.poll() is None


def read_status():
    try:
        with open(STATUS_FILE, "r") as status_file:
            return json.load(status_file)
    except (OSError, ValueError):
        return {}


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
    global running_program
    if is_running() and read_status().get("state") in ("done", "error"):
        try:
            running_program.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
    if is_running():
        return jsonify(error="Someone else is running tests right now. Try again in a minute."), 409
    data = request.get_json(silent=True) or {}
    try:
        test_counts = read_counts(data, "test")
        training_counts = read_counts(data, "train")
    except ValueError as error:
        return jsonify(error=str(error)), 400
    if sum(sum(genders.values()) for genders in test_counts.values()) == 0:
        return jsonify(error="Add at least one test photo."), 400

    run_id = uuid.uuid4().hex
    with open(SETTINGS_FILE, "w") as settings_file:
        json.dump({"run_id": run_id, "test": test_counts, "train": training_counts}, settings_file)
    with open(STATUS_FILE, "w") as status_file:
        json.dump({"run_id": run_id, "state": "running", "step": "Starting", "progress": 0}, status_file)
    log = open(LOG_FILE, "w")
    running_program = subprocess.Popen([sys.executable, "-u", "experiment.py", SETTINGS_FILE], stdout=log,
                                       stderr=subprocess.STDOUT)
    return jsonify(run_id=run_id)


def show_status():
    status = read_status()
    if status.get("state") == "running" and not is_running():
        status["state"] = "error"
        status["error"] = "The test stopped before it finished. Please try again."
    return jsonify(status)


app.add_url_rule("/", "home", show_page)
app.add_url_rule("/about", "about", show_about)
app.add_url_rule("/run", "run", start_run, methods=["POST"])
app.add_url_rule("/status", "status", show_status)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("Open this in your web browser:  http://localhost:" + str(port))
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=port)
