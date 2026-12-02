# M4 Peer Review: BugChecker M3

## Review metadata

- **Reviewed repository:** Mir-Aslan Seidov and Roman Kim, [Bug_checker_Agent](https://github.com/aslanairlines/Bug_checker_Agent.git)
- **Reviewed commit:** `950fcd0daaea981d92301b8f2250b0293db1a51e`
- **Review participants:** Dmitrii Andriianov and Roman Mishura
- **Presentation date:** 3 December 2026
- **Meeting:** date and attendees are not recorded in these materials; the presentation date is not a substitute.
- **Issue in reviewed repo:** no issue URL is recorded here; verify and add it if filed.
- **LLM reviewers:** GPT-6.1 Sol and Claude Opus 5.5
- **Review prompt and raw outputs:** `prompt.txt`, `GPT-6.1 Sol.txt`, `Opus 5.5 answer.txt`
- **Status table:** `confirmed-rejected.csv`
- **Presentation:** `Bug_checker_Agent_review.pdf`

## Scope and method

We checked the M3 report against the code, recorded 240 primary traces, and the frozen analysis artefacts. The two LLM agents received the same review prompt and were used to generate candidate findings. We then checked each candidate independently and classified it as **confirmed**, **rejected**, or **unclear**. Agreement between agents is not treated as proof; a finding is confirmed only with repository or trace evidence.

## 1. The M3 choice

### 1.1 Variants

V0 is a reasonable selection **among the three agent variants**. It has the simplest mechanism and no demonstrated quality gain is observed for V1 or V2.

The traces show that V1 and V2 perform their advertised extra decisions:

- V1 continued after a test in `20261118T090629Z-QB015-9abf52`, then finalized with a false-positive `bug` report.
- V2 revised `20261118T091900Z-QB017-63e29a` and changed a correct `no_bug` candidate into an incorrect `bug` verdict.
- V2 accepted 59 candidates unchanged and revised one candidate.

This confirms that V1/V2 execute their mechanisms, but it does not establish that their mechanisms improve quality. The V1 possible-premature-stop and V2 revision examples are not controlled counterfactual comparisons with V0 prefixes.

**Status:** confirmed.

### 1.2 Evaluation

The evaluation is appropriate for classification and resource accounting. It reports detection, localization, repeated-run behavior, estimated cost, latency, and test-evidence outcomes. It uses explicit formulas and distinguishes uncertain/invalid predictions.

It has material limitations:

- verdict scores can be correct even if the diagnosis or evidence is weak;
- a baseline with no tools outperforms the agents on this public benchmark, so benchmark familiarity can contribute to correct scores;
- localization compares a reported line against upstream-changed lines and is not unique causal localization;
- the evidence checker does not affect the primary score and may classify some exception-based demonstrations differently;
- there is no separate LLM judge. V2's verifier is an agent mechanism, not an external judge, and no human-label calibration is reported for that mechanism.

**Status:** confirmed for these limitations.

### 1.3 Numbers

The 240 primary traces reproduce the published confusion counts and aggregate means. The key published values are available for every condition:

| Condition | TP/FP/TN/FN | Mean steps/task | Mean USD/task | Mean wall seconds/task |
|---|---:|---:|---:|---:|
| baseline | 30/1/29/0 | 1.00 | 0.009045 | 4.8397 |
| V0 | 30/3/27/0 | 3.10 | 0.015710 | 9.2211 |
| V1 | 30/3/27/0 | 3.05 | 0.020262 | 10.5366 |
| V2 | 30/4/26/0 | 4.15 | 0.025491 | 13.4494 |

The cost, token, step, and latency fields are also available in `docs/m3/results/20261118T084629Z-m3-live-c4031b/analysis/comparison.csv` and the trace-derived artefacts.

**Cost qualification:** the values are usage estimates at a frozen price snapshot, not invoiced cost. Missing usage is not treated as zero.

**Status:** confirmed.

### 1.4 Selection

V0 remains the defensible **agent** winner:

- V1 has nearly the same task success and exact localization as V0, but costs about 29% more.
- V2 adds about 62% cost over V0 and has lower pooled precision and no localization gain.
- the small benchmark and three repetitions do not support a statistically universal ranking.
- V0's aggregate F1 appears constant while task-level errors vary across runs and tasks.

The baseline is preferable for this frozen workload under the observed quality-cost measure, even though it is not an agent variant. We therefore agree with V0 as the selected agent but not with any claim that V0 is universally superior.

**Status:** confirmed.

## 2. Tools and decisions

### 2.1 Tools

The tools are clearly scoped and have strict schemas:

- `read_source` is restricted to task files and line ranges;
- `static_scan` reports hints rather than proof;
- `run_test` is limited to pytest source and test budgets.

Only `run_test` was called in the primary agent traces. `read_source` is redundant because the source is already in the initial prompt, and the usefulness of `static_scan` is not demonstrated by this experiment.

**Status:** confirmed.

### 2.2 Errors

Tool failures return structured JSON and usually do not crash the agent. Argument/tool errors, execution statuses, and `INFRA_ERROR` are distinguished.

One run recovered successfully after an invalid pytest test: `20261118T085656Z-QB023-f803cb` corrected the test and passed it on a later call. No timeout or infrastructure failure appears in the main 240-run sample, so those recovery paths are not empirically established here.

**Status:** confirmed for structure and the observed recovery; **unclear** for timeout and infrastructure recovery due to no primary examples.

### 2.3 Decisions

The division is generally appropriate:

- **model-decided:** tool choice and arguments, test hypotheses, stopping, verdict, description, and location;
- **code-decided:** budgets, file allow-lists, schemas, Docker isolation, report validation, cited-run validation, tracing, and termination.

Potential improvements are contract-policy handling and V2 reconsideration of reinvestigation. V2 hard-codes no reinvestigation after verification, although its single revision in QB017 introduced an unsupported false positive without running the proposed boolean case.

There is also a report-validation gap: `build_report` confirms that a cited test run exists, but does not check whether that run's status supports the verdict. It can attach a passing run to a `bug` report and mark the evidence verified. This is confirmed by inspection of `src/bugchecker/report.py`; the validator checks run identity, not evidential consistency.

**Status:** confirmed.

### 2.4 Failure modes

The recurring confirmed problem is contract/resource-limit interpretation: clean recursive programs and large inputs are sometimes reported as buggy. Wrong tool calls, repeated identical tool calls, and ignored observations were not found in the primary traces.

Stopping too early or too late is not proved by one trace. The V1 QB015 trace is a possible false-positive investigation, not a controlled demonstration that stopping earlier caused it.

**Status:** confirmed for the recurring resource-limit pattern; **rejected** for repeated calls and ignored observations; **unclear** for premature stopping.

## 3. Safety

### 3.1 Actions

The agent has no shell tool or general host-file tool. Generated tests execute in Docker with no network, a non-root user, read-only mounts, dropped capabilities, resource limits, and no extra privileges.

The host harness can call OpenAI and write trace/report artefacts. Docker isolation is therefore a meaningful control, but Docker is not a security boundary equivalent to a VM and the host harness remains a privileged trust boundary.

**Status:** confirmed.

### 3.2 Untrusted input

Task source, specification, test stdout/stderr, and tool observations enter model context. V1 and V2 explicitly describe such inputs as untrusted; V0's ordinary prompt does not contain an equivalent instruction.

The recorded injection probe used a synthetic task and did not use live model credentials or the frozen benchmark. The injected request reached the model context, while the file allow-list blocked unauthorized file access. This verifies a tool boundary, not live-model resistance or immunity to answer contamination.

The Opus raw output describes a separate offline probe in which injected text reached the model input and a `no_bug` report citing an existing run was accepted. GPT's raw output only reports the blocked file-access attempt. The referenced `/tmp` probe artifacts are not included in this submission or available in this environment, so the accepted-report claim cannot be reproduced here and is classified **unclear**, not confirmed evidence of prompt-injection success.

**Status:** confirmed for boundary enforcement; **unclear** for live prompt-injection resistance.

### 3.3 Limits

The default limits are 8 model requests, 8 tool calls, 3 test runs, 10 seconds/test, 300 seconds/run, bounded tool output, and one malformed-report correction. Exhaustion produces explicit termination reasons and preserved traces/observations.

There is no explicit monetary, token, or provider-cost ceiling. Time checks occur between decisions and cannot interrupt an in-flight model call.

**Status:** confirmed.

### 3.4 Secrets and data

Both reviews found no apparent real credentials in reachable Git history or current review material. Synthetic/fixture credential-shaped strings are not real secrets.

Traces can contain task source, specifications, generated tests, model responses, response IDs, host paths, and provider data. Tracing redaction covers known API-key/bearer patterns, not arbitrary secrets or personal data.

The local project does not control provider-side retention. The API adapter does not set a store policy locally, so provider retention depends on provider configuration and terms.

**Status:** confirmed for no apparent real credentials found; **unclear** for the universal absence of arbitrary secrets and provider retention.

## 3–5 most important findings, ranked

1. **[Confirmed] M3 numbers reproduce, but V0 is only a provisional engineering choice.** The traces support the cost and metric values. The differences between variants are small relative to run variability, and the baseline wins this frozen workload.
2. **[Confirmed] The localization metric is a proxy, not causal diagnosis.** It compares a single reported location against diff-line annotations and can miss valid alternative diagnoses.
3. **[Confirmed] V2 revises only once and worsened the one changed case.** The single QB017 revision changed a correct verdict into a false positive and did not execute the new boolean counterexample.
4. **[Confirmed] Two tools are unused in the primary traces.** Only `run_test` was called. This limits evidence for the utility of `read_source` and `static_scan`.
5. **[Confirmed boundary / unclear live resistance] The sandbox and allow-list are meaningful, but prompt-injection resistance is not fully tested.** The offline probe reached payload context but could not access a disallowed file; no live-model injection run is established.

## What the team did well

- Shared one benchmark, model, schema, and sandbox across variants.
- Froze and checksummed the benchmark and recorded prompt/config provenance.
- Preserved traces, candidate reports, and phase-level usage rather than only aggregate scores.
- Exposed uncertainty and explicitly disclaimed universal or statistically established superiority.
- Implemented strict tool/report schemas and structured error handling.
- Retained candidate reports when V2 verification failed or was skipped, instead of fabricating a report.
- Published test-evidence outcomes separately from the primary detection score.

## Review disagreements

The two LLM reviewers agreed on the main ranking and metrics. GPT was more positive that V1 and V2 test meaningful mechanisms. Opus emphasized that V1 had little room to save tool calls and that both variants did not target the recurring resource-limit/contract interpretation failure. On injection, GPT reports only a blocked file-access attempt; Opus additionally claims an injected report was accepted. Because the supporting temporary probe is unavailable, that difference remains unresolved rather than being presented as a verified safety failure.

This disagreement is substantive but does not change the conclusion: V0 is defensible among agents, V1/V2 lack demonstrated benefit, and the baseline is stronger on this short public benchmark.

## Presentation consistency

The report findings are covered by `Bug_checker_Agent_review.pdf`:

- M3 variants;
- evaluation and localization limitations;
- numbers and selection;
- tools, decisions, and failure modes;
- actions, untrusted input, limits, and secrets;
- ranked findings are discussed across the slides; the final slide highlights localization, unused tools, and V0's untrusted-input handling.

## Limitations of this review

- The live-model injection attempt was not executed.
- Docker/full pytest execution was not available in the reviewing environment.
- A 20-task public benchmark cannot establish general or cross-project performance.
- The reported cost is an estimate, not an invoice.
- Human diagnosis-quality labels are not available as a separate ground truth for the public classification rubric.
