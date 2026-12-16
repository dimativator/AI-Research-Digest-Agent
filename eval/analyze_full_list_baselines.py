"""Score full-list digests and export unjudged weekly papers for blind review."""

import csv
import hashlib
import json
import random
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

RUNS = Path(__file__).resolve().parent / "runs"
ROOT = RUNS / "full-list-64-20261213"
OUT = ROOT / "analysis"


def read(path):
    return json.loads(path.read_text())


def export(name, rows):
    if rows:
        with (OUT / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    weekly = RUNS / "weekly-20261118"
    original = {
        p["paper_id"]: p["label"]
        for p in read(weekly / "analysis/core-label-revision/labeled-sample.json")[
            "papers"
        ]
    }
    human = dict(original)
    for path in RUNS.glob("reviewer-ablation-*/analysis/blind-labels.json"):
        human.update({p["paper_id"]: p["label"] for p in read(path)["papers"]})
    blind = OUT / "blind-sample.json"
    db = OUT / "blind-labels.sqlite3"
    if blind.exists() and db.exists():
        digest = hashlib.sha256(blind.read_bytes()).hexdigest()
        with sqlite3.connect(db) as con:
            human.update(
                con.execute(
                    "select paper_id,label from labels where sample=? and label is not null",
                    (digest,),
                )
            )
    dev = {
        p["paper_id"]: p["label"]
        for p in read(RUNS / "agent3-debate-gpt6-sol-20261117/sample.json")["papers"]
    }
    sample = read(RUNS / "repeated-1000-20261118/sample.json")["papers"]
    repeat_labels = {
        p["paper_id"]: original.get(p["paper_id"], p["label"]) for p in sample
    }
    assumed = {p["paper_id"] for p in sample if p["label_source"] != "human_weekly_122"}
    summary = defaultdict(list)
    records, selections, missing = [], [], set()
    for path in sorted(ROOT.glob("*/*/*/*/outcome.json")):
        task, model, arm, rep = path.parent.relative_to(ROOT).parts
        dataset = "weekly" if task.startswith("week-") else task
        labels = {"weekly": human, "repeat": repeat_labels, "dev": dev}[dataset]
        k = 7 if dataset == "weekly" else 10
        result = read(path)
        ids = result["selected"]
        calls = [
            read(f)
            for f in path.parent.glob("*.json")
            if f.stem == "digest" or f.stem.startswith("batch_")
        ]
        retries = [read(f) for f in path.parent.glob("transport-attempt-*.json")]
        gain = sum(labels.get(i, 0) for i in ids)
        unknown = set(ids) - labels.keys()
        if dataset == "weekly":
            missing.update(unknown)
        row = dict(
            dataset=dataset,
            task=task,
            model=model,
            arm=arm,
            repetition=rep,
            status=result["status"],
            k=k,
            eligible=result["eligible"],
            missing=len(unknown),
            rated_one=sum(labels.get(i) == 1 for i in ids),
            rated_half=sum(labels.get(i) == 0.5 for i in ids),
            rated_zero=sum(labels.get(i) == 0 for i in ids),
            score_min=gain / k if ids else None,
            score_max=(gain + len(unknown)) / k if ids else None,
            assumed_zeros=sum(i in assumed for i in ids) if dataset == "repeat" else 0,
            seconds=result["seconds"] + sum(r["seconds"] for r in retries),
            transport_retries=len(retries),
            calls=len(calls) + len(retries),
            input_tokens=sum(c["usage"]["input_tokens"] for c in calls),
            output_tokens=sum(c["usage"]["output_tokens"] for c in calls),
        )
        records.append(row)
        summary[dataset, model, arm].append(row)
        for rank, i in enumerate(ids, 1):
            selections.append(
                dict(
                    task=task,
                    model=model,
                    arm=arm,
                    repetition=rep,
                    rank=rank,
                    paper_id=i,
                    label=labels.get(i),
                )
            )
    aggregates = []
    for (dataset, model, arm), rows in sorted(summary.items()):
        ok = [r for r in rows if r["status"] == "completed"]
        metric = lambda key: mean(r[key] for r in ok) if ok else None
        aggregates.append(
            dict(
                dataset=dataset,
                model=model,
                arm=arm,
                completed=len(ok),
                attempts=len(rows),
                min_relevance=metric("score_min"),
                max_relevance=metric("score_max"),
                sd=(
                    stdev(r["score_min"] for r in ok)
                    if len(ok) > 1 and not any(r["missing"] for r in ok)
                    else None
                ),
                eligible=metric("eligible"),
                ones=sum(r["rated_one"] for r in ok),
                halves=sum(r["rated_half"] for r in ok),
                zeros=sum(r["rated_zero"] for r in ok),
                unrated=sum(r["missing"] for r in ok),
                calls=metric("calls"),
                seconds=metric("seconds"),
                input_tokens=metric("input_tokens"),
                output_tokens=metric("output_tokens"),
                assumed_zeros=metric("assumed_zeros"),
            )
        )
    paired = []
    by_task = defaultdict(dict)
    for row in selections:
        if row["task"].startswith("week-"):
            key = row["model"], row["task"]
            by_task[key].setdefault(row["arm"], set()).add(row["paper_id"])
    for (model, week), arms in sorted(by_task.items()):
        if len(arms) != 2:
            continue
        direct, filtered = arms["one_call"], arms["batch_filter"]
        added, dropped = filtered - direct, direct - filtered
        difference = sum(human.get(i, 0) for i in added) - sum(
            human.get(i, 0) for i in dropped
        )
        paired.append(
            dict(
                model=model,
                week=week,
                overlap=len(direct & filtered),
                unknown_added=len(added - human.keys()),
                unknown_dropped=len(dropped - human.keys()),
                delta_min=(difference - len(dropped - human.keys())) / 7,
                delta_max=(difference + len(added - human.keys())) / 7,
            )
        )
    export("weekly-pairs.csv", paired)
    export("runs.csv", records)
    export("selections.csv", selections)
    export("summary.csv", aggregates)
    current = read(blind)["papers"] if db.exists() and blind.exists() else []
    additions = missing - {p["paper_id"] for p in current}
    if additions or not blind.exists():
        papers = [
            p
            for path in sorted(weekly.glob("week-*/corpus.json"))
            for p in read(path)
            if p["paper_id"] in additions
        ]
        assert len(papers) == len(additions)
        random.Random(20261213).shuffle(papers)
        target = OUT / "next-blind-sample.json" if db.exists() else blind
        target.write_text(
            json.dumps(
                dict(sample_id="full-list-64", papers=current + papers),
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
