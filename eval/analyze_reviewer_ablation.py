"""Audit paper-level weekly editor outcomes and score blind human judgments."""
import argparse
import csv
import json
import random
from collections import Counter
from statistics import mean
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "runs/weekly-20261118"


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def review_rows(directory):
    state = read(directory / "state.json")["debate"]
    outcome = read(directory / "outcome.json")
    selected = set(outcome["selected"])
    assessments = {
        role: {a["paper_id"]: a for a in review["assessments"]}
        for role, review in state["reviews"].items()
    }
    events = [json.loads(line) for line in (directory / "trace.jsonl").read_text().splitlines()]
    decisions = [e["decision"] for e in events if e["type"] == "action"]
    finish = next(d for d in reversed(decisions) if d["action"] == "finish")
    shortlist = state["initial_context"]["candidates"]
    assert len(shortlist) == len(assessments["precision"]) == len(assessments["coverage"]) == 30
    rows = []
    for c in shortlist:
        pid = c["paper_id"]
        p, q = (assessments[role][pid] for role in ("precision", "coverage"))
        rows.append(dict(week=directory.parent.name, paper_id=pid, title=c["title"],
                         precision=p["recommendation"], coverage=q["recommendation"],
                         precision_reason=p["reason"], coverage_reason=q["reason"],
                         selected=int(pid in selected), inspected=any(
                             d["action"] == "inspect_paper" and d["paper_id"] == pid for d in decisions),
                         reconsidered=any(d["action"] == "ask_reviewer" and d["paper_id"] == pid for d in decisions)))
    reconsiderations = state.get("reconsiderations", {})
    return rows, dict(week=directory.parent.name, initial_reviews=len(state["reviews"]),
                      disputed=sum(r["precision"] != r["coverage"] for r in rows),
                      selected_disputed=sum(r["selected"] for r in rows if r["precision"] != r["coverage"]),
                      selected_outside_initial=7-sum(r["selected"] for r in rows),
                      reviewer_calls=sum(e["type"] == "llm_request" and e["purpose"] in
                                         ("debate_precision", "debate_coverage") for e in events),
                      reconsiderations={role: [v["request"]["paper_id"], v["status"]]
                                        for role, v in reconsiderations.items()},
                      editor_actions=dict(Counter(d["action"] for d in decisions)),
                      finish_reason=finish["reason"])


def audit_reviews(base, output, name):
    rows, weeks = [], []
    for directory in sorted(base.glob("week-*/debate")):
        path = directory / "outcome.json"
        if path.exists() and read(path)["status"] == "completed":
            items, summary = review_rows(directory)
            rows.extend(items)
            weeks.append(summary)
    write_csv(output / f"{name}-assessments.csv", rows)
    (output / f"{name}-editor.json").write_text(json.dumps(weeks, ensure_ascii=False, indent=2))
    counts = Counter((r["precision"], r["coverage"]) for r in rows)
    selections = Counter((r["precision"], r["coverage"]) for r in rows if r["selected"])
    write_csv(output / f"{name}-decisions.csv", [
        dict(precision=p, coverage=q, candidates=n, selected=selections[p,q])
        for (p,q),n in sorted(counts.items())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--labels", type=Path, help="Additional exported blind judgments")
    parser.add_argument("--prior-labels", type=Path, help="Blind judgments from a previous paired study")
    args = parser.parse_args()
    output = args.root / "analysis"
    output.mkdir(exist_ok=True)
    label_file = SOURCE / "analysis/core-label-revision/labeled-sample.json"
    labels = {p["paper_id"]: p["label"] for p in read(label_file)["papers"]}
    labels_path = args.labels or output / "blind-labels.json"
    sources = [args.prior_labels] if args.prior_labels else []
    if args.labels or labels_path.exists():
        sources.append(labels_path)
    for source in sources:
        for paper in read(source)["papers"]:
            value = paper["label"]
            if value is not None:
                assert value in (0, 0.5, 1)
                labels[paper["paper_id"]] = value
    audit_reviews(SOURCE, output, "historical")
    audit_reviews(args.root / "reviewers", output, "fresh")
    pool, changes, scores, resources = {}, [], [], []
    for number in range(1,8):
        week = f"week-{number}"
        selections = {}
        fingerprints = set()
        for arm in ("reviewers", "editor_only"):
            directory = args.root / arm / week / "debate"
            path = directory / "outcome.json"
            if not path.exists() or read(path)["status"] != "completed":
                continue
            outcome = read(path)
            selections[arm] = set(outcome["selected"])
            assert len(selections[arm]) == 7
            fingerprints.add(read(directory / "initial-input.json")["sha256"])
            calls = [json.loads(line) for line in (directory / "calls.jsonl").read_text().splitlines()]
            live = [c for c in calls if not c.get("replayed")]
            usage = [c["usage"] for c in live if c.get("usage")]
            stats = read(directory / "result.json")["stats"]
            resources.append(dict(week=week, arm=arm, actual_model_calls=len(live),
                                  shared_screen_batches=len(calls)-len(live), tool_calls=stats["tool_calls"],
                                  input_tokens=sum(u["input_tokens"] for u in usage),
                                  output_tokens=sum(u["output_tokens"] for u in usage),
                                  seconds=outcome["latency_this_invocation_seconds"]))
        if len(selections) != 2:
            continue
        assert len(fingerprints) == 1
        a, b = selections["reviewers"], selections["editor_only"]
        corpus = {p["paper_id"]:p for p in read(SOURCE / week / "corpus.json")}
        for pid in sorted(a | b):
            p = corpus[pid]
            if pid not in labels:
                pool[pid] = p
            changes.append(dict(week=week, paper_id=pid, title=p["title"], reviewers=pid in a,
                                editor_only=pid in b, human_label=labels.get(pid)))
        known = lambda ids: sum(labels[i] for i in ids if i in labels)
        na, nb = len(a-labels.keys()), len(b-labels.keys())
        diff = known(a-b) - known(b-a)
        scores.append(dict(week=week, overlap=len(a & b), missing_reviewers=na,
                           missing_editor_only=nb, reviewers_min=known(a)/7, reviewers_max=(known(a)+na)/7,
                           editor_only_min=known(b)/7, editor_only_max=(known(b)+nb)/7,
                           delta_min=(diff-len(b-a-labels.keys()))/7,
                           delta_max=(diff+len(a-b-labels.keys()))/7))
    paired_review_rows = []
    by_selection = {(r["week"], r["paper_id"]): r for r in changes}
    fresh_assessments = output / "fresh-assessments.csv"
    completed_pairs = {r["week"] for r in scores}
    if fresh_assessments.exists():
        with fresh_assessments.open() as stream:
            for assessment in csv.DictReader(stream):
                if assessment["week"] not in completed_pairs:
                    continue
                pid = assessment["paper_id"]
                pair = by_selection.get((assessment["week"], pid), {})
                paired_review_rows.append({**assessment,
                                           "editor_only_selected": int(pair.get("editor_only", False)),
                                           "human_label": labels.get(pid)})
    write_csv(output / "paired-editor-decisions.csv", paired_review_rows)
    if scores:
        summary = {
            "completed_pairs": len(scores),
            "common_slots": sum(r["overlap"] for r in scores),
            "slots_per_arm": 7 * len(scores),
            "missing_distinct_labels": len(pool),
            "mean_weekly_scores": {k: mean(r[k] for r in scores) for k in (
                "reviewers_min", "reviewers_max", "editor_only_min", "editor_only_max",
                "delta_min", "delta_max")},
            "resources_per_completed_digest": {
                arm: {k: mean(r[k] for r in resources if r["arm"] == arm and r["week"] in completed_pairs)
                      for k in ("actual_model_calls", "tool_calls", "seconds", "input_tokens", "output_tokens")}
                for arm in ("reviewers", "editor_only")},
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2))
    write_csv(output / "selections.csv", changes)
    write_csv(output / "paired-scores.csv", scores)
    write_csv(output / "resources.csv", resources)
    if labels_path.exists():
        return  # Preserve the frozen sample used to collect these judgments.
    papers = [pool[k] for k in sorted(pool)]
    random.Random(20261210).shuffle(papers)
    (output / "blind-sample.json").write_text(json.dumps(dict(
        schema_version=1, sample_id="reviewer-ablation", label_scale=read(label_file)["label_scale"],
        papers=papers), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
