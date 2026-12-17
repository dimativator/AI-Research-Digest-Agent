# Telemetry for AI-Research-Digest-Agent

I reran your code at commit `0b8b0d0` unchanged, on weeks 2 and 5 for `react`, `react-explore` and `debate`, with `gpt-6-sol` through your own Codex adapter. Before each run, a separate script replaced three of your functions in memory (the weekly run, `DigestAgent.__init__` and `RecordedClient.create`) with versions that call your original code and also record what happened. Every model call, tool call and agent decision became one line in the files below, and all lines of one run share a `trace_id`.

## Files

- `traces_instructor_reruns.jsonl.gz`: the 6 reruns (2 weeks × 3 agents).
- `traces_replays.jsonl.gz`: 2 earlier reruns of week 5, plus 23 replays, where the same saved prompt of one decision (selection check or debate editor) was sent to the model again 3 to 5 times.

## Viewing the traces in Phoenix

The traces are meant to be viewed in Phoenix, an open-source UI for OpenTelemetry traces of LLM apps. Install it with `pip install arize-phoenix`, start it with `phoenix serve` and open http://localhost:6006 in the browser. Phoenix receives spans over OTLP at http://localhost:6006/v1/traces: read each file line by line, turn each line into an OTLP span with the same ids, times and attributes, and post them there, one Phoenix project per file. Every run then appears as one trace: the `run` span carries the week, variant and score, and under it you can step through each model call with its prompt and token counts, each tool call and each decision in the order they happened.

## Example: recording your own model calls

Run this in the same Python process before your weekly evaluation; every model call is then written to `llm_calls.jsonl`.

```python
import json
from eval.run_corpus import RecordedClient

original_create = RecordedClient.create

def create_logged(self, **kwargs):
    response = original_create(self, **kwargs)
    with open("llm_calls.jsonl", "a") as f:
        f.write(json.dumps({
            "model": kwargs.get("model"),
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }) + "\n")
    return response

RecordedClient.create = create_logged
# now start your weekly run (eval/run_weekly.py)
```
