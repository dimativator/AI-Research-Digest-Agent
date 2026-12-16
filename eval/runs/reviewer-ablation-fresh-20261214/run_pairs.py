"""Replay the three shared M3 screen batches for the second editor of each fresh pair."""
import hashlib
import json
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parents[1]))
import run_reviewer_ablation as paired
w = paired.weekly
read = lambda p: json.loads(p.read_text())
manifest = read(root / "manifest.json")
base_client = w.RecordedClient
fixtures = w.SharedFixtures(root / "fixtures")
class ReplayClient(base_client):
    def __init__(self, path, variant):
        super().__init__(path, variant)
        self.initial = []
        if paired.ARM.get() == "editor_only":
            ref = root / "reviewers" / path.parent.parent.name / "debate/calls.jsonl"
            self.initial = [json.loads(line) for line in ref.read_text().splitlines()[:3]]
            assert len(self.initial) == 3
    def create(self, **kwargs):
        if not self.initial:
            return super().create(**kwargs)
        row = self.initial.pop(0)
        assert kwargs == row["request"] and kwargs["text"]["format"]["name"] == "screen_papers"
        with self.path.open("a") as out:
            out.write(json.dumps({**row,"replayed":True})+"\n")
        return SimpleNamespace(output_text=row["response"],usage=SimpleNamespace(**row["usage"]))
class FreshDebate(paired.PairedDebate):
    def _initial_reviews(self):
        context = self.agent._build_decision_context()
        initial = {k:context[k] for k in ("profile","candidates","bounds")}
        encoded = json.dumps(initial,sort_keys=True,ensure_ascii=False).encode()
        digest = hashlib.sha256(encoded).hexdigest()
        directory = self.agent.store.path.parent
        w.save(directory / "initial-input.json",dict(sha256=digest,papers=[c["paper_id"] for c in initial["candidates"]]))
        if paired.ARM.get() == "reviewers":
            paired.BaseDebate._initial_reviews(self)
        else:
            assert digest == read(root/"reviewers"/directory.parent.name/"debate/initial-input.json")["sha256"]
w.RecordedClient = ReplayClient
paired.debate.DebateAgent = FreshDebate
for arm in paired.ARMS:
    (root/arm).mkdir(exist_ok=True)
    shutil.copyfile(root/"profile.json",root/arm/"profile.json")
def run(window):
    task=window["task"]
    while not (root/task/"e5.json").exists():
        if "Traceback" in (root/"prepare.log").read_text():
            raise RuntimeError("Corpus preparation failed")
        time.sleep(3)
    for arm in paired.ARMS:
        paired.ARM.set(arm)
        d=root/arm/task
        d.mkdir(exist_ok=True)
        for name in ("corpus.json","rankings.json","e5-details.json"):
            if not (d/name).exists():
                (d/name).symlink_to(Path("../..")/task/name)
        w.run_agent(root/arm,manifest,window,"debate",fixtures)
        outcome=read(d/"debate/outcome.json")
        print(task,arm,outcome["status"],outcome.get("error"),flush=True)
    return task
if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,manifest["windows"]))
    papers={}
    for window in manifest["windows"]:
        task=window["task"]
        corpus={p["paper_id"]:p for p in read(root/task/"corpus.json")}
        for arm in paired.ARMS:
            outcome=read(root/arm/task/"debate/outcome.json")
            assert outcome["status"]=="completed" and len(set(outcome["selected"]))==7
            papers.update({pid:corpus[pid] for pid in outcome["selected"]})
    sample=[papers[k] for k in sorted(papers)]
    random.Random(20261214).shuffle(sample)
    w.save(root/"blind-sample.json",dict(schema_version=1,sample_id="fresh-weeks-20261214",papers=sample,label_scale={"0":"not interesting","0.5":"potentially interesting","1":"interesting"}))
