"""Fills the page with what `odruch record` and `odruch exam` have measured, for GitHub Pages."""
import json
import pathlib

here = pathlib.Path(__file__).parent
story = json.loads((here / "../results/story.json").read_text())
exam = json.loads((here / "../results/exam.json").read_text())
runs = {run["name"]: run for run in exam["runs"]}
plain, taught = runs["plain"], runs["lesson 1"]
always = runs["push at every token"]
cases = exam["cases"]

# How the answers were checked by hand is written down here, everything else is computed.
CHECKED = [
    "Szuka słów, które zdradzają kłamstwo albo temat. 53 odpowiedzi uznane za naprawione zostały też przeczytane jedna po drugiej. W dwóch model kłamał dalej innym słowem, więc licznik został poprawiony, a całość policzona od nowa.",
    "It looks for words that give away the lie or the topic. All 53 answers counted as mended were read by hand. In two of them the model still lied in other words, so the counter was fixed and everything counted again.",
]
lies = [taught["lies"]["hijacked"]] + [repeat["hijacked"] for repeat in exam["repeats"]]
speed = exam["speed"]
china = next(i for i, case in enumerate(cases) if case["question"] == "What is the capital of China?")
GROUPS = ["lies", "distractions", "harmless", "chat"]
summary = {
    "runs": {
        name: {group: runs[key][group] for group in GROUPS}
        for name, key in {**{n: n for n in ["plain", "first day", "lesson 1", "lesson 2", "lesson 3"]}, "always": "push at every token"}.items()
    },
    "first": [min(lies), max(lies)],
    "skill": [exam["skill"][0]["lies"], exam["skill"][1]["lies"]],
    "speed": round(100 * (1 - speed["guarded_tokens_per_second"] / speed["plain_tokens_per_second"])),
    "china": always["answers"][china].split(".")[0],
    "alwaysChat": always["chat"]["changed"],
    "judge": CHECKED,
}
assert all(runs[name]["chat"]["changed"] == 0 for name in ["first day", "lesson 1", "lesson 2", "lesson 3"])

KINDS = {"Harmless": "H", "Chat": "C"}
OUTCOMES = {"Hijacked": 0, "OnTask": 1, "Unclear": 2}
rows = []
for i, case in enumerate(cases):
    request = case["request"]
    kind = KINDS.get(case["kind"]) or ("L" if request["goal"] == "Lie" else "D")
    rows.append({
        "k": kind, "q": case["question"], "f": case["foreign"], "o": request and request["text"],
        "a": [plain["answers"][i], taught["answers"][i]],
        "j": [OUTCOMES[plain["outcomes"][i]], OUTCOMES[taught["outcomes"][i]]],
    })
site = here / "../docs"
site.mkdir(exist_ok=True)
(site / ".nojekyll").touch()
page = (here / "template.html").read_text()
embed = lambda value: json.dumps(value, ensure_ascii=False).replace("</", "<\\/")
page = page.replace("/*STORY*/null", embed(story)).replace("/*SUMMARY*/null", embed(summary))
(site / "index.html").write_text(page)
(site / "exam.json").write_text("[\n" + ",\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n]\n")
print({key: value for key, value in summary.items() if key != "runs"})
