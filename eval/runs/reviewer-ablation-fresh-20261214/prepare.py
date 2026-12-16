from datetime import date
import json
from pathlib import Path
import sys
import shutil
import time
root = Path(__file__).resolve().parent
archive = root.parent / "weekly-20261118"
sys.path.insert(0, str(archive / "source"))
from eval import run_weekly as w
from research_digest.retrieval import arxiv_source
arxiv_source.REQUEST_INTERVAL_SECONDS = 12.0
profile = w.UserProfile.from_dict(json.loads((archive / "profile.json").read_text()))
windows = w.weekly_windows(date(2026,12,14))[-4:]
for i,win in enumerate(windows,1):
    win["task"] = f"week-{i}"
manifest = dict(windows=windows, model="gpt-6-sol", categories=list(profile.arxiv_categories), digest_size=7)
shutil.copyfile(archive / "profile.json",root / "profile.json")
w.save(root / "manifest.json",manifest)
store = w.PaperStore(root / "metadata.sqlite3")
delay = 300
while True:
    try:
        w.prepare(root,manifest,store,profile)
        break
    except arxiv_source.RetrievalError as exc:
        if "HTTP 429" not in str(exc):
            raise
        print(f"arXiv throttled collection; resuming from cache in {delay}s", flush=True)
        time.sleep(delay)
        delay = min(delay * 2, 3600)
