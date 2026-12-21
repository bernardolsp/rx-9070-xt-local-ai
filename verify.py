"""Check the published snapshot offline with the Python standard library."""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(condition, context):
    if not condition:
        raise ValueError(context)


def records(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    check(all(None not in row and None not in row.values() for row in rows), path)
    return rows


def table(path, heading):
    body = (ROOT / path).read_text(encoding="utf-8").split(heading, 1)[1]
    lines = body.split("\n\n", 1)[0].splitlines()[2:]
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in lines]


def check_links():
    for doc in ROOT.rglob("*.md"):
        text = doc.read_text(encoding="utf-8")
        width = None
        for line in text.splitlines():
            if line.startswith("|"):
                check(width in (None, line.count("|")), (doc, line))
                width = line.count("|")
            else:
                width = None
        for dest in re.findall(r"\]\(([^)]+)\)", text):
            if dest.startswith("https://"):
                continue
            name, _, anchor = dest.partition("#")
            file = (doc.parent / name).resolve() if name else doc
            check(file.is_relative_to(ROOT) and file.is_file(), (doc, dest))
            if anchor:
                headings = re.findall(r"^#+ (.+)$", file.read_text(encoding="utf-8"), re.M)
                check(anchor in [h.lower().replace(" ", "-") for h in headings], (doc, dest))


def check_privacy():
    banned = ("bernardolopes", "bernardolsp", "bernardo", "172.16.0.", "localai", "9c:6b:00", ".api-key", "/Users/", "/home/")
    for path in ROOT.rglob("*"):
        if ".git" in path.parts or not path.is_file() or path.name == "verify.py":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for token in banned:
            check(token.lower() not in text.lower(), (str(path.relative_to(ROOT)), f"banned:{token}"))


def check_repairs():
    data = records("results/overview.csv")
    check(len(data) == len({r["tag"] for r in data}) == 163, "overview tags")
    for model in ("g3", "ink"):
        for layout, kv, window in (("split", "iq4_nl", "f16"), ("uniform", "q4_0", "")):
            tag = f"swa-{model}-{layout}-r1"
            row = next(r for r in data if r["tag"] == tag)
            check((row["kv"], row["kv_v"], row["kv_swa"], row["ctx"]) ==
                  (kv, kv, window, "307200"), tag)
    tasks = {r["tag"]: r for r in data if r["mode"] == "repository"}
    strata236 = {k: v for k, v in tasks.items() if k.startswith("omp-nemo-236")}
    baseline = {k: v for k, v in tasks.items() if not k.startswith("omp-nemo-236")}
    pairs = table("BENCHMARKS.md", "| Run | Profile | Capacity")
    check(len(baseline) == 48 and len(strata236) == 8 and len({row[0] for row in pairs}) == 24, "repair pairs")
    for row in pairs:
        pair = [baseline[f"omp-{row[0]}-{name}"] for name in ("credit", "shuttle")]
        check(sum(int(r["generated_tokens"]) for r in pair) == int(row[6]), row[0])
        check(abs(sum(float(r["seconds"]) for r in pair) - float(row[10])) < 0.006, row[0])
        for r in pair:
            check(r["correct"] == r["cases"] and r["visible"] == "3", r["tag"])
        check(sum(r["process_ok"] == "True" for r in pair) == int(row[4][0]), row[0])


def elapsed(value):
    minutes, seconds = divmod(round(float(value)), 60)
    return f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"


def check_openbot():
    runs = records("openbot-eval/runs.csv")
    depth = records("openbot-eval/depth.csv")
    scores = table("openbot-eval/README.md", "| Area | Maximum")
    columns = {"Inkling": "inkling-2", "Qwen4 Vulkan": "qwen-long",
               "Local Glimmer": "glimmer-long", "Hosted Glimmer": "stencil-long",
               "Qwen4 Radiance": "radiance-long", "Glimmer split KV": "glimmerswa-long",
               "NemoChonk EXL3": "nemoexl3-2"}
    header = next(line for line in (ROOT / "openbot-eval/README.md").read_text().splitlines()
                  if line.startswith("| Area | Maximum"))
    check(header.strip("| ").split(" | ")[2:] == list(columns), "Openbot score columns")
    check([run["run"] for run in runs] == list(columns.values()), "Openbot run order")
    check(len(scores) == 8, "Openbot category count")
    summary = table("openbot-eval/README.md", "| Submission | Review")
    labels = ["Inkling 2 Mini on Nib", "Qwen4 on Vulkan", "Glimmer 1.5 30B on Radeon",
              "Glimmer 1.5 via Stencil", "Qwen4 on Radiance", "Glimmer 1.5 split KV",
              "NemoChonk 95B on ExLlamaV3"]
    by_label = {row[0]: row[1:] for row in summary}
    check(len(summary) == len(runs) and set(by_label) == set(labels), "Openbot summary")
    for label, run in zip(labels, runs):
        check(by_label[label][:5] == [run["score"] + "/100", elapsed(run["agent_s"]),
                                      run["decode_ts"] or "—", run["wall_output_ts"],
                                      f"{int(run['generated']):,}"], label)
    check(sum(int(row[1]) for row in scores[:-1]) == 100, "rubric")
    for index, run in enumerate(runs, 2):
        name = run["run"]
        total = sum(float(row[index]) for row in scores[:-1])
        check(total == float(run["score"]) == float(scores[-1][index].strip("*")), name)
        rate = int(run["generated"]) / float(run["agent_s"])
        check(abs(rate - float(run["wall_output_ts"])) < 0.05, name)
        if name == "stencil-long":
            continue
        buckets = [r for r in depth if r["run"] == name]
        for field, key in (("requests", "requests"), ("output", "generated"),
                           ("new_input", "uncached_input")):
            check(sum(int(row[field]) for row in buckets) == int(run[key]), (name, field))


def check_guide():
    runs = {row["run"]: row for row in records("openbot-eval/runs.csv")}
    names = {"Local Glimmer": "glimmer-long", "Hosted Glimmer via Stencil": "stencil-long",
             "Qwen4 on Vulkan": "qwen-long", "Qwen4 on Radiance": "radiance-long",
             "Inkling on Nib": "inkling-2", "Local Glimmer, split KV": "glimmerswa-long"}
    rows = table("GUIDE.md", "| Deployment | First edit")
    check({row[0] for row in rows} == names.keys(), "guide deployments")
    for name, *cells in rows:
        run = runs[names[name]]
        check(cells == [elapsed(run["first_edit_call_s"]), elapsed(run["agent_s"]),
                        f"{int(run['generated']):,}", run["compactions"], run["score"] + "/100"], name)

    dialogue = table("openbot-eval/DIALOGUE.md", "| Profile | Hide")
    text_times = {row[0]: row[5] for row in dialogue}
    repairs = {row[0]: row for row in table("BENCHMARKS.md", "| Run | Profile | Capacity")}
    qwen = table("GUIDE.md", "| Qwen4 on Vulkan | Both repairs")
    profiles = {"Low effort": "qwen-code-r1", "High effort": "qwen-high-r1"}
    check([row[0] for row in qwen] == list(profiles), "Qwen4 repair settings")
    for setting, seconds, output, decode, energy in qwen:
        pair = repairs[profiles[setting]]
        check(pair[4] == "2/2" and seconds == pair[10] + " s", setting)
        check(output == f"{int(pair[6]):,}" and decode == pair[8], setting)
        check(energy == pair[11] + " Wh", setting)

    efforts = table("GUIDE.md", "| Effort | Three text turns")
    check([row[0] for row in efforts] == ["`low`", "`high`"], "guide effort levels")
    for level, text, tools, output, energy in efforts:
        label = level.strip("`")
        pair = repairs[f"nib-{label}-1"]
        check(text == text_times[f"Inkling {label} on Nib"] + " s", label)
        check(tools == pair[10] + " s" and energy == pair[11] + " Wh", label)
        check(output == f"{int(pair[6]):,}", label)


if __name__ == "__main__":
    check_privacy()
    check_links()
    check_repairs()
    check_openbot()
    check_guide()
    print("Checked privacy, local links, guide tables, 163 records, 24 baseline + 4 Strata 0.2.36 repair pairs and 7 Openbot scores.")
