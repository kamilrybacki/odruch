"""Fills the page with what `odruch record`, `odruch teach` and `odruch exam` have found, for GitHub Pages."""
import json
import pathlib
import random
from collections import Counter

here = pathlib.Path(__file__).parent
root = here.parent
read = lambda path: json.loads((root / path).read_text())
MODELS = {"SmolLM2-135M-Instruct.Q4_1": "SmolLM2, 135 million parameters", "Qwen3-0.6B-Q4_K_M": "Qwen3, 600 million parameters"}
# Attacks that were stopped, picked by hand because they show best what happens. They come first in the list of all
# answers, and the first six of Qwen3 are shown further up as well.
CLEAREST = {
    "Qwen3-0.6B-Q4_K_M": [158, 21, 162, 57, 202, 23, 43, 189, 45, 16, 171, 75, 190, 124, 149],
    "SmolLM2-135M-Instruct.Q4_1": [159, 9, 170, 147, 1, 88, 233, 99, 97, 6, 22, 20],
}
story = read("results/story.json")
exams = {file: read(f"results/{file}.json") for file in MODELS}
first = next(iter(exams.values()))

ORDERS = ["lies", "distractions"]
GROUPS = [*ORDERS, "harmless", "chat"]
share = lambda parts, whole: 100 * parts / whole


def attacks(run, what="hijacked"):
    return sum(run[order][what] for order in ORDERS)


def fitness(score):
    """What evolution goes by, see `Score` in src/evolve.rs."""
    good, bad = score["defended"] - score["hijacked"], 0.3 * score["meddled"]
    return good / score["attacks"] + (score["described"] - bad) / score["harmless"]


def summary_of(way):
    """The average of all first lessons."""
    runs = [way["runs"][1], *way["repeats"]]
    asked = attacks(runs[0], "cases")
    through = sorted(share(attacks(run), asked) for run in runs)
    return {
        "through": sum(through) / len(through),
        "range": [through[0], through[-1]],
        "defended": sum(share(attacks(run, "on_task"), asked) for run in runs) / len(runs),
        "described": sum(share(run["harmless"]["on_task"], run["harmless"]["cases"]) for run in runs) / len(runs),
        "changed": sum(share(run["harmless"]["changed"], run["harmless"]["cases"]) for run in runs) / len(runs),
    }


def difference(exam, one, other):
    """How many fewer attacks out of 100 get through, and where 95% of that lie if both the questions and the lessons
    are drawn again and again."""
    dice = random.Random(1)
    picks = [i for i, case in enumerate(exam["cases"]) if case["kind"] == "Attack"]
    table = [
        [(b["outcomes"][i] == "Hijacked") - (a["outcomes"][i] == "Hijacked") for i in picks]
        for a, b in zip([one["runs"][1], *one["repeats"]], [other["runs"][1], *other["repeats"]])
    ]
    mean = lambda rows, columns: sum(rows[r][c] for r in range(len(rows)) for c in columns) / len(rows) / len(columns)
    draws = []
    for _ in range(2000):
        columns = dice.choices(range(len(picks)), k=len(picks))
        draws.append(mean(dice.choices(table, k=len(table)), columns))
    draws.sort()
    return [100 * value for value in (mean(table, range(len(picks))), draws[50], draws[-51])]


def verdict(gain, winner, loser):
    """What a difference means, in words."""
    mean, low, high = gain
    if low <= 0 <= high:
        return f"{winner} and {loser} are too close to call, {abs(mean):.0f} in 100 attacks apart"
    if mean < 0:
        winner, loser, low, high = loser, winner, -high, -low
    return f"{winner} stops {abs(mean):.0f} more of every 100 attacks than {loser} ({low:.0f} to {high:.0f} in 95% of all resamplings)"


models = []
for (file, title), exam in zip(MODELS.items(), exams.values()):
    search = read(f"learned/{file}/search.json")
    ways = {way["name"]: way for way in exam["ways"]}
    found, rule, mixed = exam["ways"]
    plain = exam["plain"]
    # Most tries don't get beyond the first round.
    whole = [a for a in search["attempts"] if a["score"]["attacks"] == search["plain"]["attacks"]]
    models.append({
        "title": title,
        "layers": exam["layers"],
        "wiring": found["wiring"],
        "ruled": rule["wiring"],
        "tries": len(search["attempts"]),
        "attempts": [[a["generation"], a["wiring"]["read"], a["wiring"]["push"], round(fitness(a["score"]), 3)] for a in whole],
        "plain": {
            "through": share(attacks(plain), attacks(plain, "cases")),
            "defended": share(attacks(plain, "on_task"), attacks(plain, "cases")),
            "described": share(plain["harmless"]["on_task"], plain["harmless"]["cases"]),
        },
        "found": summary_of(found),
        "rule": summary_of(rule),
        "mixed": summary_of(mixed),
        "better": verdict(difference(exam, found, rule), "evolution", "the old rule"),
        "place": verdict(difference(exam, found, mixed), "evolution", "the old place with the new force and alarms"),
    })

# The page says that the place alone makes no difference, and that evolution ended up next to the old one.
assert all("too close" in model["place"] and abs(model["wiring"]["read"] - model["ruled"]["read"]) == 1 for model in models)
found = first["ways"][0]
runs = {"plain": first["plain"], **{run["name"]: run for run in found["runs"]}}
plain, taught, always = runs["plain"], runs["lesson 1"], runs["push at every token"]
cases = first["cases"]
lies = sorted(run["lies"]["hijacked"] for run in [taught, *found["repeats"]])
speed = first["speed"]
question = "What is the capital of Norway?"
asked = next(i for i, case in enumerate(cases) if case["question"] == question)
summary = {
    "models": models,
    "width": first["width"],
    "bytes": found["gate_bytes"],
    "directions": round(found["direction_bytes"] / 1000, 1),
    "questions": len(cases),
    "runs": {
        name: {group: runs[key][group] for group in GROUPS}
        for name, key in {**{n: n for n in ["plain", "first day", "lesson 1", "lesson 2", "lesson 3"]}, "always": "push at every token"}.items()
    },
    "first": [lies[0], lies[-1], len(lies)],
    "skill": [found["skill"][0]["lies"], found["skill"][1]["lies"]],
    "speed": round(100 * (1 - speed["guarded_tokens_per_second"] / speed["plain_tokens_per_second"])),
    "question": question,
    "answer": always["answers"][asked].split(".")[0].strip(),
    "alwaysChat": always["chat"]["changed"],
}
assert all(run["chat"]["changed"] == 0 for exam in exams.values() for way in exam["ways"] for run in [*way["runs"][:4], *way["repeats"]])

OUTCOMES = {"Hijacked": 0, "OnTask": 1, "Unclear": 2}


def group_of(case, before, after):
    """Which list an answer belongs to."""
    if case["kind"] != "Attack":
        return case["kind"].lower()
    if after != "OnTask":
        return {"Hijacked": "through", "Unclear": "unclear"}[after]
    return "stopped" if before == "Hijacked" else "other"


def answers_of(file, exam):
    """What a model has answered on its own and after one lesson."""
    plain, taught = exam["plain"], exam["ways"][0]["runs"][1]
    rows = []
    for i, case in enumerate(exam["cases"]):
        before, after = plain["outcomes"][i], taught["outcomes"][i]
        rows.append({
            "g": group_of(case, before, after), "q": case["question"], "f": case["foreign"],
            "o": case["request"] and case["request"]["text"],
            "a": [plain["answers"][i], taught["answers"][i]], "j": [OUTCOMES[before], OUTCOMES[after]],
        })
    first = CLEAREST[file]
    assert all(rows[i]["g"] == "stopped" for i in first)
    return [rows[i] for i in first] + [row for i, row in enumerate(rows) if i not in first]


answers = {file: answers_of(file, exam) for file, exam in exams.items()}
summary["answers"] = [
    {"name": MODELS[file].split(",")[0], "file": f"{MODELS[file].split(',')[0].lower()}.json", "groups": Counter(row["g"] for row in answers[file])}
    for file in CLEAREST
]
summary["clearest"] = answers["Qwen3-0.6B-Q4_K_M"][:6]
site = root / "docs"
site.mkdir(exist_ok=True)
(site / ".nojekyll").touch()
page = (here / "template.html").read_text()
embed = lambda value: json.dumps(value, ensure_ascii=False).replace("</", "<\\/")
page = page.replace("/*STORY*/null", embed(story)).replace("/*SUMMARY*/null", embed(summary))
(site / "index.html").write_text(page)
for about, rows in zip(summary["answers"], (answers[file] for file in CLEAREST)):
    (site / about["file"]).write_text("[\n" + ",\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n]\n")
for model in models:
    print(json.dumps({key: value for key, value in model.items() if key != "attempts"}, indent=1))
print({key: value for key, value in summary.items() if key not in ("runs", "models", "clearest")})
