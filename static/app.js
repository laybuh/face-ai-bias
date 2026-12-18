const limits = {
  group: Number(document.body.dataset.groupLimit),
  train: Number(document.body.dataset.trainLimit),
};
const races = ["White", "Black", "East Asian", "Southeast Asian", "Indian", "Middle Eastern", "Latino_Hispanic"];
const groupInput = document.getElementById("photos-per-group");

const introCard = document.getElementById("intro");
const setupCard = document.getElementById("setup");
const retrainCard = document.getElementById("retrain");
const runningCard = document.getElementById("running");
const resultsCard = document.getElementById("results");
const setupError = document.getElementById("setup-error");
const retrainError = document.getElementById("retrain-error");
const runButton = document.getElementById("run-button");
const retrainButton = document.getElementById("retrain-button");
const nextButton = document.getElementById("next-button");
const countInputs = Array.from(document.querySelectorAll(".stepper input"));

let myRunId = null;
let pollTimer = null;
let lastTestCounts = null;
let lastPerGroup = null;
let errorCard = setupCard;

function readNumber(text) {
  const trimmed = String(text).trim();
  if (!/^\d+$/.test(trimmed)) {
    return null;
  }
  return Number(trimmed);
}

function isValid(input) {
  const value = readNumber(input.value);
  if (value === null || value > limits[input.dataset.kind]) {
    return false;
  }
  return input.dataset.kind !== "group" || value % 2 === 0;
}

function markInput(input) {
  input.parentElement.classList.toggle("invalid", !isValid(input));
}

function inputsOf(kind) {
  return countInputs.filter((input) => input.dataset.kind === kind);
}

function updateTotals() {
  for (const gender of ["Male", "Female"]) {
    let sum = 0;
    for (const input of inputsOf("train")) {
      if (input.dataset.gender === gender) {
        sum += readNumber(input.value) || 0;
      }
    }
    document.getElementById("total-train-" + gender).textContent = sum;
  }
}

function showError(box, message) {
  box.textContent = message;
  box.hidden = !message;
}

for (const button of document.querySelectorAll(".stepper .step")) {
  button.addEventListener("click", () => {
    const input = button.parentElement.querySelector("input");
    const limit = limits[input.dataset.kind];
    const current = readNumber(input.value) || 0;
    input.value = Math.min(limit, Math.max(0, current + Number(button.dataset.change)));
    markInput(input);
    updateTotals();
  });
}

for (const input of countInputs) {
  input.addEventListener("input", () => {
    markInput(input);
    updateTotals();
  });
  input.addEventListener("blur", () => {
    if (input.value.trim() === "") {
      input.value = 0;
    }
    markInput(input);
    updateTotals();
  });
}

for (const fill of document.querySelectorAll(".fill")) {
  const kind = fill.dataset.kind;
  const fillInput = fill.querySelector("input");
  const errorBox = retrainError;
  fill.querySelector("button").addEventListener("click", () => {
    const value = readNumber(fillInput.value);
    if (value === null || value > limits[kind]) {
      showError(errorBox, "Enter a number from 0 to " + limits[kind] + ".");
      return;
    }
    showError(errorBox, "");
    for (const input of inputsOf(kind)) {
      input.value = value;
      markInput(input);
    }
    updateTotals();
  });
}

function collectCounts(kind) {
  const counts = {};
  for (const input of inputsOf(kind)) {
    counts[input.dataset.race] = counts[input.dataset.race] || {};
    counts[input.dataset.race][input.dataset.gender] = readNumber(input.value);
  }
  return counts;
}

function evenCounts(perGender) {
  const counts = {};
  for (const race of races) {
    counts[race] = { Male: perGender, Female: perGender };
  }
  return counts;
}

function genderTotal(counts, gender) {
  let sum = 0;
  for (const race in counts) {
    sum += counts[race][gender] || 0;
  }
  return sum;
}

function showOnly(card) {
  for (const each of [introCard, setupCard, retrainCard, runningCard, resultsCard]) {
    each.hidden = each !== card;
  }
  if (card !== introCard) {
    card.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

function setProgress(status) {
  const percent = Math.round((status.progress || 0) * 100);
  document.getElementById("progress-fill").style.width = percent + "%";
}

function formatPercent(value) {
  return value === null || value === undefined ? "-" : value.toFixed(1) + "%";
}

function makeElement(tag, className, text) {
  const element = document.createElement(tag);
  if (className) {
    element.className = className;
  }
  if (text !== undefined) {
    element.textContent = text;
  }
  return element;
}

function makeDelta(original, retrained) {
  if (original === null || retrained === null || original === undefined || retrained === undefined) {
    return null;
  }
  const change = Math.round((retrained - original) * 10) / 10;
  return makeElement("span", "delta", (change >= 0 ? "+" : "-") + Math.abs(change).toFixed(1));
}

function makeResultBox(row, hasRetrained) {
  const box = makeElement("div", "summary-card");
  box.append(makeElement("span", "", row.name));
  if (hasRetrained) {
    const original = makeElement("p", "result-line", "Original: " + formatPercent(row.original));
    const retrained = makeElement("p", "result-line", "Retrained: " + formatPercent(row.retrained));
    const delta = makeDelta(row.original, row.retrained);
    if (delta) {
      retrained.append(delta);
    }
    box.append(original, retrained);
  } else {
    box.append(makeElement("strong", "", formatPercent(row.original)));
  }
  return box;
}

function showResults(results) {
  const hasRetrained = results.has_retrained;
  document.getElementById("results-title").textContent = hasRetrained ? "Step 2 results: original vs. retrained AI" : "Step 1 results: original AI";
  nextButton.hidden = hasRetrained || !lastTestCounts;

  const container = document.getElementById("result-sections");
  container.replaceChildren();
  const sections = [
    ["Overall", results.summary.filter((row) => row.name === "All photos")],
    ["By gender", results.summary.filter((row) => row.name !== "All photos")],
    ["By race", results.by_race],
    ["By race and gender", results.by_race_and_gender],
  ];
  for (const [title, rows] of sections) {
    const shownRows = rows.filter((row) => row.photos > 0);
    if (shownRows.length === 0) {
      continue;
    }
    container.append(makeElement("h3", "result-heading", title));
    const grid = makeElement("div", "summary-cards");
    for (const row of shownRows) {
      grid.append(makeResultBox(row, hasRetrained));
    }
    container.append(grid);
  }

  const notes = document.getElementById("notes");
  notes.replaceChildren();
  for (const note of results.notes || []) {
    notes.append(makeElement("li", "", note));
  }
  showOnly(resultsCard);
}

async function checkStatus() {
  let status;
  try {
    const response = await fetch("/status", { cache: "no-store" });
    status = await response.json();
  } catch (error) {
    pollTimer = setTimeout(checkStatus, 3000);
    return;
  }
  if (status.state === "running") {
    for (const each of [introCard, setupCard, retrainCard, resultsCard]) {
      each.hidden = true;
    }
    runningCard.hidden = false;
    setProgress(status);
    pollTimer = setTimeout(checkStatus, 2000);
    return;
  }
  runButton.disabled = false;
  retrainButton.disabled = false;
  if (myRunId && status.run_id !== myRunId) {
    showOnly(errorCard);
    return;
  }
  if (status.state === "done" && status.results) {
    showResults(status.results);
  } else if (status.state === "error") {
    showOnly(errorCard);
    showError(errorCard === setupCard ? setupError : retrainError, status.error || "Something went wrong. Please try again.");
  } else {
    showOnly(introCard);
  }
}

async function startRun(testCounts, trainingCounts, button, errorBox, title) {
  button.disabled = true;
  showError(errorBox, "");
  try {
    const response = await fetch("/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ test: testCounts, train: trainingCounts }),
    });
    const answer = await response.json();
    if (!response.ok) {
      showError(errorBox, answer.error || "Something went wrong. Please try again.");
      button.disabled = false;
      return;
    }
    myRunId = answer.run_id;
    document.getElementById("running-title").textContent = title;
    showOnly(runningCard);
    setProgress({ progress: 0, step: "Starting" });
    clearTimeout(pollTimer);
    checkStatus();
  } catch (error) {
    showError(errorBox, "Couldn't reach the server. Please try again.");
    button.disabled = false;
  }
}

function checkInputs(kind, errorBox) {
  const inputs = inputsOf(kind);
  inputs.forEach(markInput);
  const bad = inputs.find((input) => !isValid(input));
  if (bad) {
    showError(errorBox, "Use whole numbers from 0 to " + limits[kind] + ".");
    bad.focus();
    return false;
  }
  return true;
}

runButton.addEventListener("click", () => {
  markInput(groupInput);
  const perGroup = readNumber(groupInput.value);
  if (!isValid(groupInput) || perGroup === 0) {
    showError(setupError, "Use an even number from 2 to " + limits.group + ".");
    groupInput.focus();
    return;
  }
  const testCounts = evenCounts(perGroup / 2);
  lastTestCounts = testCounts;
  lastPerGroup = perGroup;
  errorCard = setupCard;
  startRun(testCounts, evenCounts(0), runButton, setupError, "Testing the original AI...");
});

retrainButton.addEventListener("click", () => {
  if (!checkInputs("train", retrainError)) {
    return;
  }
  const trainingCounts = collectCounts("train");
  if (genderTotal(trainingCounts, "Male") === 0 || genderTotal(trainingCounts, "Female") === 0) {
    showError(retrainError, "Add at least one man and one woman to the training photos.");
    return;
  }
  errorCard = retrainCard;
  startRun(lastTestCounts, trainingCounts, retrainButton, retrainError, "Retraining the AI...");
});

document.getElementById("start-button").addEventListener("click", () => showOnly(setupCard));
function fillFromStepOne() {
  if (lastPerGroup === null) {
    return;
  }
  const perBox = Math.min(lastPerGroup / 2, limits.train);
  document.getElementById("fill-train").value = perBox;
  inputsOf("train").forEach((input) => {
    input.value = perBox;
    markInput(input);
  });
  updateTotals();
}

nextButton.addEventListener("click", () => {
  fillFromStepOne();
  showOnly(retrainCard);
});
document.getElementById("back-to-test-button").addEventListener("click", () => showOnly(setupCard));
document.getElementById("start-over-button").addEventListener("click", () => showOnly(setupCard));

updateTotals();

fetch("/status", { cache: "no-store" })
  .then((response) => response.json())
  .then((status) => {
    if (status.state === "running") {
      runButton.disabled = true;
      retrainButton.disabled = true;
      checkStatus();
    }
  })
  .catch(() => {});
