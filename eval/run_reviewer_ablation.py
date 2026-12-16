"""Run two fresh weekly editors against the same saved M3 screening responses."""
import argparse
import hashlib
import json
import shutil
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path(__file__).resolve().parent / "runs/weekly-20261118"
sys.path.insert(0, str(SOURCE / "source"))
from eval import run_weekly as weekly
from research_digest.agent import debate

ARM = ContextVar("arm")
ARMS = ("reviewers", "editor_only")
BaseDebate = debate.DebateAgent
CONTROL_SCHEMA = deepcopy(debate.EDITOR_SCHEMA)
CONTROL_SCHEMA["properties"]["action"]["enum"].remove("ask_reviewer")
CONTROL_SCHEMA["properties"]["reviewer"]["enum"] = [""]
CONTROL_PROMPT = (
    debate.DECISION_INSTRUCTIONS + debate.exploration.INSTRUCTIONS
    + " You are the editor. Judge personal relevance using explicit profile priorities "
    "and available evidence. You own the next action and when to finish. You may "
    "retrieve evidence or finish. Set reviewer empty for all actions. There is no "
    "additional selection-check call after your finish. The saved candidate order "
    "uses E5 on the BM25 top 200, followed by the remaining BM25 pool."
)


class PairedDebate(BaseDebate):
    def _initial_reviews(self):
        context = self.agent._build_decision_context()
        initial = {k: context[k] for k in ("profile", "candidates", "bounds")}
        directory = self.agent.store.path.parent
        week = directory.parent.name
        historical = json.loads((SOURCE / week / "debate/state.json").read_text())
        encoded = json.dumps(initial, sort_keys=True, ensure_ascii=False)
        assert json.loads(encoded) == historical["debate"]["initial_context"]
        weekly.save(directory / "initial-input.json", {
            "sha256": hashlib.sha256(encoded.encode()).hexdigest(),
            "papers": [c["paper_id"] for c in initial["candidates"]],
        })
        if ARM.get() == "reviewers":
            super()._initial_reviews()

    def _editor_decision(self):
        if ARM.get() == "reviewers":
            return super()._editor_decision()
        decision = self._call(CONTROL_PROMPT, self.agent._build_decision_context(),
                              CONTROL_SCHEMA, "debate_editor")
        self.agent.state["pending"] = decision
        self._event("action", decision=decision)
        return decision


class PairedClient(weekly.RecordedClient):
    def __init__(self, path, variant):
        super().__init__(path, variant)
        week = path.parent.parent.name
        rows = (SOURCE / week / "debate/calls.jsonl").read_text().splitlines()
        self.initial = [json.loads(row) for row in rows[:3]]

    def create(self, **kwargs):
        if self.initial:
            row = self.initial.pop(0)
            assert {**kwargs, "model": "gpt-6-sol"} == row["request"]
            assert kwargs["text"]["format"]["name"] == "screen_papers"
            with self.path.open("a") as out:
                out.write(json.dumps({**row, "replayed": True}) + "\n")
            return SimpleNamespace(output_text=row["response"], usage=SimpleNamespace(**row["usage"]))
        return super().create(**kwargs)


def record_protocol(root, model):
    weekly.save(root / "protocol.json", {
        "source": str(SOURCE.relative_to(SOURCE.parents[2])),
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "codex": subprocess.check_output(["codex", "--version"], text=True).strip(),
        "workers": 3,
        "arms": list(ARMS),
        "shared_screening": "Three archived gpt-6-sol M3 responses per week; all request fields except live model checked.",
        "inputs": "Both arms verified against the archived Debate initial context.",
        "model": model,
        "budgets": "M3 unlimited; all fresh reviewer and editor calls counted.",
        "timing": "Invocation wall time includes local replay, excludes original screening inference.",
        "fixtures": "M3 fixtures shared by both arms, with serialized first-use retrieval.",
        "control_prompt": CONTROL_PROMPT,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6-sol")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    record_protocol(root, args.model)
    shutil.copytree(SOURCE / "fixtures", root / "fixtures")
    fixtures = weekly.SharedFixtures(root / "fixtures")
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    manifest["model"] = args.model
    weekly.RecordedClient = PairedClient
    debate.DebateAgent = PairedDebate
    jobs = []
    for window in manifest["windows"]:
        for arm in ARMS:
            directory = root / arm / window["task"]
            directory.mkdir(parents=True)
            shutil.copyfile(SOURCE / "profile.json", directory.parent / "profile.json")
            for name in ("corpus.json", "rankings.json", "e5-details.json"):
                (directory / name).symlink_to(SOURCE / window["task"] / name)
            jobs.append((window, arm))

    def execute(job):
        window, arm = job
        ARM.set(arm)
        weekly.run_agent(root / arm, manifest, window, "debate", fixtures)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(execute, jobs))


if __name__ == "__main__":
    main()
