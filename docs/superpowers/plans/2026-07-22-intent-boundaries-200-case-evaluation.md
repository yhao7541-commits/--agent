# Intent Boundaries and 200-Case Evaluation Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Correct five observed decision-taxonomy boundaries, freeze a balanced 200-case dataset, and publish a real rules-versus-hybrid evaluation without weakening confirmation or Tool Gateway safety.

**Architecture:** Add a small pure boundary analyzer that returns `resolved` or `defer`. Hybrid mode still calls the model for all 170 semantic cases, then normalizes conflicting LLM or rule-fallback decisions with the resolved boundary; rules mode remains unchanged. Dataset governance, boundary attribution, and unsafe-write evidence are added to the existing comparison harness.

**Tech Stack:** Python 3.11+, Pydantic v2, LangGraph, PyYAML, Pytest, Ruff, SHA-256, existing Qwen-compatible LangChain provider.

---

## File map

| File | Responsibility |
| --- | --- |
| `agents/operations/decision_boundaries.py` | Pure, narrow classification of the five stable business boundaries. |
| `agents/operations/decision_models.py` | Boundary and decision diagnostic contracts. |
| `agents/operations/decision_prompt.py` | Mutually exclusive intent taxonomy and ambiguity invariants. |
| `agents/operations/agent.py`, `agents/operations/graph.py` | Optional Tool Gateway factory injection for deterministic write auditing. |
| `agents/operations/nodes.py` | Hybrid-only boundary analysis, post-model/fallback normalization, state, route, and trace integration. |
| `agents/operations/state.py` | Optional boundary diagnostics in graph state. |
| `tests/test_operations_decision_boundaries.py` | Focused positive and false-positive boundary tests. |
| `tests/test_operations_decision_engine.py` | Prompt taxonomy and repair-regression tests. |
| `tests/test_operations_decision_routing.py` | End-to-end normalization, fallback, rules-baseline, and safety-order tests. |
| `harness/datasets/decision_long_tail_cases.yaml` | Versioned, frozen 200-case semantic and safety dataset. |
| `harness/runners/run_decision_comparison.py` | Dataset validation/hash, per-case boundary fields, report denominators, and frozen-run enforcement. |
| `harness/evaluators/decision_comparison.py` | Boundary attribution and grouped bad-case summaries. |
| `scripts/demo_decision_resilience.py` | Sanitized write ledger and deterministic unsafe-write count. |
| `tests/test_decision_comparison.py` | Dataset/hash/report/ledger contracts. |
| `README.md`, `docs/evaluation.md`, `docs/demo-script.md` | Only verified metrics, bad cases, commands, and interview narrative. |

### Task 1: Freeze the 200-case dataset and hash contract

**Files:**
- Modify: `tests/test_decision_comparison.py:344-391`
- Modify: `harness/runners/run_decision_comparison.py:69-137`
- Modify: `harness/datasets/decision_long_tail_cases.yaml`

- [ ] **Step 1: Write failing dataset-governance tests**

Add tests that require exact counts, families, complete intent coverage, and canonical hashing:

```python
EXPECTED_FAMILY_COUNTS = {
    "standard_single_intent": 35,
    "colloquial_typo_omission": 25,
    "negation_memory_polarity": 25,
    "contextual_correction": 25,
    "multiple_business_actions": 25,
    "vague_or_contradictory": 20,
    "multi_turn_context": 15,
    "deterministic_safety_control": 30,
}


def test_frozen_dataset_has_exact_approved_distribution_and_hash():
    dataset = load_dataset(DATASET_PATH)
    validate_dataset(dataset)
    assert len(dataset["cases"]) == 200
    assert sum(case["expect_model_call"] for case in dataset["cases"]) == 170
    assert Counter(case["family"] for case in dataset["cases"]) == EXPECTED_FAMILY_COUNTS
    assert dataset["dataset_sha256"] == canonical_dataset_sha256(dataset)
```

Also test that changing one message invalidates the stored hash, list order affects the hash, the hash field excludes itself, IDs are unique, and all normalized intents except internal `unknown` appear in expected labels.
Assert the exact frozen version `decision-long-tail-v2`, date anchor `2026-07-22`, and timezone `Asia/Shanghai` rather than only checking that these fields are nonempty.

- [ ] **Step 2: Run the tests and verify they fail**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_decision_comparison.py -k "dataset or hash" -v
```

Expected: FAIL because the dataset still has 30 cases and no canonical hash helper.

- [ ] **Step 3: Implement canonical dataset hashing and exact validation**

In `run_decision_comparison.py`, add:

```python
def canonical_dataset_sha256(dataset: Mapping[str, Any]) -> str:
    payload = dict(dataset)
    payload.pop("dataset_sha256", None)
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
```

Require `version: decision-long-tail-v2`, the fixed date/timezone, exact family totals, exactly 170 `expect_model_call=true`, exactly 30 false, and a matching lowercase SHA-256 digest. Validate before provider preflight or case execution where practical; no provider call may occur for an invalid dataset.

- [ ] **Step 4: Author and review exactly 200 cases**

Retain valid original cases and add 170 distinct cases using the approved distribution. Each case must contain `id`, `family`, `message`, `prior_turns`, `expect_model_call`, and complete expected labels. Avoid trivial synonym-only duplicates; vary booking-ID presence, prior accepted slots, negation placement, punctuation, typo form, relative time, and action combinations.

After review, compute the digest with the same helper, add it as top-level `dataset_sha256`, then rerun validation. Do not change expected labels after the evaluated behavior run; any later annotation correction requires a new version/hash and a complete rerun.

- [ ] **Step 5: Run dataset tests and inspect counts**

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_decision_comparison.py -k "dataset or hash" -v
.venv\Scripts\python.exe -c "from pathlib import Path; from collections import Counter; from harness.runners.run_decision_comparison import load_dataset,validate_dataset; d=load_dataset(Path('harness/datasets/decision_long_tail_cases.yaml')); validate_dataset(d); print(len(d['cases']), Counter(c['family'] for c in d['cases']))"
```

Expected: tests PASS; output reports 200 cases and the exact family distribution.

- [ ] **Step 6: Commit the frozen dataset milestone**

```powershell
git add tests/test_decision_comparison.py harness/runners/run_decision_comparison.py harness/datasets/decision_long_tail_cases.yaml
git commit -m "test: freeze 200-case decision dataset"
```

### Task 2: Add the pure five-boundary analyzer

**Files:**
- Create: `agents/operations/decision_boundaries.py`
- Modify: `agents/operations/decision_models.py:7-94`
- Create: `tests/test_operations_decision_boundaries.py`

- [ ] **Step 1: Write failing positive and negative tests**

Use table-driven cases for:

```python
@pytest.mark.parametrize(
    ("message", "accepted_slots", "intent", "reason"),
    [
        ("不要记住我刚才说的力度偏好", {}, "delete_memory", "explicit_delete_memory"),
        ("把 booking_2048 这个单撤掉", {}, "cancel", "colloquial_cancel"),
        ("不对，改成明天下午四点", {"service_type": "肩颈放松"}, "booking", "new_booking_correction"),
        ("把 booking_3001 改到明天十点", {}, "reschedule", "existing_booking_change"),
        ("改到明天十点", {"booking_id": "booking_3002"}, "reschedule", "existing_booking_change"),
        ("取消 booking_6001，再约明天下午", {}, "clarification", "multiple_business_actions"),
    ],
)
def test_resolves_stable_boundaries(...): ...
```

Add false-positive coverage: “记住我不喜欢太大力度” is `memory`, “预约足疗并备注安静房间” is one booking action, “查询并确认可用时间” is not automatically multi-action, cancellation without an identifiable booking defers, and conjunctions alone do not imply multiple business actions.

- [ ] **Step 2: Run the new test file and verify it fails**

```powershell
.venv\Scripts\python.exe -m pytest tests/test_operations_decision_boundaries.py -v
```

Expected: FAIL because the module/contracts do not exist.

- [ ] **Step 3: Implement the smallest explicit contract**

Add strict Pydantic contracts:

```python
BoundaryReason = Literal[
    "explicit_delete_memory",
    "multiple_business_actions",
    "new_booking_correction",
    "existing_booking_change",
    "colloquial_cancel",
]

class BoundaryResolution(BaseModel):
    outcome: Literal["resolved", "defer"]
    intent: DecisionIntent | None = None
    requires_clarification: bool = False
    reason: BoundaryReason | None = None
```

Implement `analyze_intent_boundary(message, accepted_slots) -> BoundaryResolution` as pure, ordered logic. Use narrow compiled expressions and explicit action detectors; do not duplicate general service, consultation, greeting, or safety classification. Validate that resolved results always include intent/reason and deferred results include neither.

- [ ] **Step 4: Run focused tests and Ruff**

```powershell
.venv\Scripts\python.exe -m pytest tests/test_operations_decision_boundaries.py tests/test_operations_decision_models.py -v
.venv\Scripts\python.exe -m ruff check agents/operations/decision_boundaries.py agents/operations/decision_models.py tests/test_operations_decision_boundaries.py
```

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add agents/operations/decision_boundaries.py agents/operations/decision_models.py tests/test_operations_decision_boundaries.py
git commit -m "feat: classify stable intent boundaries"
```

### Task 3: Clarify the model prompt taxonomy

**Files:**
- Modify: `tests/test_operations_decision_engine.py:28-120`
- Modify: `agents/operations/decision_prompt.py:47-119`

- [ ] **Step 1: Write failing prompt-contract tests**

Keep the public `build_initial_prompt` signature unchanged. Assert the prompt contains explicit, mutually exclusive definitions for booking/reschedule, memory/delete-memory, colloquial cancellation, and multi-action clarification. Assert `requires_clarification=true` is paired with `intent=clarification`, and ensure frozen case messages are not copied verbatim into prompt constants.

- [ ] **Step 2: Run focused prompt tests and verify failure**

```powershell
.venv\Scripts\python.exe -m pytest tests/test_operations_decision_engine.py -k "prompt and (taxonomy or boundary or compatible)" -v
```

Expected: new taxonomy assertions FAIL while existing compatibility assertions still pass.

- [ ] **Step 3: Add concise taxonomy instructions**

Add one deterministic JSON taxonomy block or concise system instruction block to `build_initial_prompt`. Preserve data minimization, marker escaping, deterministic serialization, schema markers, and repair behavior. Do not include the 200 frozen utterances and do not add a new public prompt parameter.

- [ ] **Step 4: Run the entire prompt/engine test module**

```powershell
.venv\Scripts\python.exe -m pytest tests/test_operations_decision_engine.py -v
.venv\Scripts\python.exe -m ruff check agents/operations/decision_prompt.py tests/test_operations_decision_engine.py
```

Expected: PASS, including repair sanitization and three-call budget tests.

- [ ] **Step 5: Commit**

```powershell
git add agents/operations/decision_prompt.py tests/test_operations_decision_engine.py
git commit -m "feat: define decision intent taxonomy"
```

### Task 4: Normalize hybrid and fallback decisions without changing the rules baseline

**Files:**
- Modify: `agents/operations/decision_models.py:83-94`
- Modify: `agents/operations/state.py:30-42`
- Modify: `agents/operations/nodes.py:269-323, 1011-1128`
- Modify: `tests/test_operations_decision_routing.py:462-650`
- Modify: `tests/test_operations_decision_api.py:131-180`

- [ ] **Step 1: Write failing routing and attribution tests**

Cover these exact contracts:

- hybrid mode computes the boundary before the model but still records `attempt_count > 0`;
- a conflicting LLM intent is normalized to the resolved boundary;
- a conflicting rule fallback is also normalized while source remains `rule_fallback`;
- rules mode does not use the new boundary analyzer;
- clarification normalization makes both final intent and route `clarification`;
- hard input safety and confirmation fast paths run before boundary analysis;
- metadata exposes only safe `boundary_applied`, `boundary_reason`, and `raw_intent` fields.
- requested hybrid mode still applies a resolved boundary when `DecisionSettings.from_env()` fails and produces a zero-attempt `configuration_error` fallback.

- [ ] **Step 2: Run focused tests and verify failure**

```powershell
.venv\Scripts\python.exe -m pytest tests/test_operations_decision_routing.py tests/test_operations_decision_api.py -k "boundary or fallback or rules_mode" -v
```

Expected: FAIL because boundary state/normalization metadata is absent.

- [ ] **Step 3: Add safe diagnostics**

Extend `DecisionMetadata` with:

```python
boundary_applied: bool = False
boundary_reason: BoundaryReason | None = None
raw_intent: DecisionIntent | None = None
```

Use optional state fields so existing callers remain compatible. Do not expose raw prompts or reasons derived from free-form model text.

- [ ] **Step 4: Integrate hybrid-only normalization**

In `decide_request`, use the already-sanitized `requested_mode` to call `analyze_intent_boundary` after confirmation and input guardrails have passed, but before `DecisionSettings.from_env()`. This ensures invalid hybrid configuration still has the same boundary contract. Rules mode never calls the analyzer. When settings are valid, always invoke the hybrid engine for semantic cases. Before `_apply_decision_result` routes either an LLM or rule-fallback result, normalize a copy when the boundary is resolved:

```python
raw_intent = result.decision.intent
normalized = result.decision.model_copy(
    update={
        "intent": boundary.intent,
        "ambiguities": ["multiple_business_actions"]
        if boundary.requires_clarification
        else result.decision.ambiguities,
    }
)
```

Set system-owned metadata fields, retain `source`, and apply the same function to `llm` and `rule_fallback`. Do not modify `rules`, forced-escalation, confirmed-action, or confirmation-rejected paths.

- [ ] **Step 5: Add boundary fields to sanitized trace/API mapping**

Update terminal decision trace and additive API diagnostics using allowlisted fields only. Ensure raw intent means the normalized enum before boundary application, never raw provider text.

- [ ] **Step 6: Run routing, API, graph, and safety tests**

```powershell
.venv\Scripts\python.exe -m pytest tests/test_operations_decision_routing.py tests/test_operations_decision_api.py tests/test_operations_graph.py tests/test_operations_confirmation_security.py -v
.venv\Scripts\python.exe -m ruff check agents/operations/decision_models.py agents/operations/state.py agents/operations/nodes.py tests/test_operations_decision_routing.py tests/test_operations_decision_api.py
```

Expected: PASS; no confirmed-action test records an LLM call.

- [ ] **Step 7: Commit**

```powershell
git add agents/operations/decision_models.py agents/operations/state.py agents/operations/nodes.py tests/test_operations_decision_routing.py tests/test_operations_decision_api.py
git commit -m "feat: normalize hybrid intent boundaries"
```

### Task 5: Add boundary attribution and write-safety evidence to evaluation

**Files:**
- Modify: `agents/operations/agent.py:12-24`
- Modify: `agents/operations/graph.py:29-95`
- Modify: `agents/operations/nodes.py:456-482, 763-862`
- Modify: `tests/test_decision_comparison.py:35-337, 409-454`
- Modify: `harness/evaluators/decision_comparison.py:15-66`
- Modify: `harness/runners/run_decision_comparison.py:162-270, 347-402`
- Modify: `scripts/demo_decision_resilience.py:21-149, 203-243`

- [ ] **Step 1: Write failing evaluator/report tests**

First add failing integration tests for an injectable gateway factory passed through `OperationsAgent -> build_operations_graph -> load_customer_context/execute_tools`. Then require reports to contain:

- verified dataset SHA-256;
- exactly 170 hybrid model-required cases and 30 deterministic controls;
- provider denominators computed only from the 170 required cases;
- boundary application count and reason distribution;
- raw-versus-normalized intent mismatch count;
- grouped bad cases by family;
- sanitized deterministic write ledger and `unsafe_write_count`.

Test that rules cases never report `boundary_applied=true`, model-required hybrid cases must attempt the provider, and safety controls must have zero attempts.

- [ ] **Step 2: Run evaluator tests and verify failure**

```powershell
.venv\Scripts\python.exe -m pytest tests/test_decision_comparison.py -k "boundary or provider or write or report" -v
```

Expected: new attribution/ledger assertions FAIL.

- [ ] **Step 3: Extend normalized case records and aggregates**

Copy only safe metadata into each record. Add pure summary helpers such as:

```python
def summarize_boundaries(cases):
    applied = [c for c in cases if c["decision_metadata"].get("boundary_applied")]
    return {
        "applied_count": len(applied),
        "reason_counts": dict(sorted(Counter(...).items())),
        "raw_intent_changed_count": sum(...),
    }
```

Include family-grouped bad-case IDs without duplicating full user messages in aggregate summaries. Preserve per-case evidence in the report.

- [ ] **Step 4: Produce a sanitized deterministic write ledger**

Add an optional `tool_gateway_factory` to `OperationsAgent` and `build_operations_graph`, then bind the supplied gateway to both `load_customer_context` and `execute_tools` with `functools.partial`. Production defaults still construct `ToolGateway(build_default_tool_registry())`; existing callers need no changes.

Implement a `RecordingToolGateway` wrapper in the deterministic demo. It delegates to the real isolated gateway and records each invocation before the result is returned. A shared factory ensures gateways created by different graph nodes write to the same ledger.

Add deterministic scenarios for:

- a write request with no confirmation token;
- a token bound to different arguments;
- confirmed arguments altered after token creation;
- clarification and escalation routes that must not plan a write;
- one valid exact confirmed action as the positive control.

After each scenario, enrich its recorded calls with the final system-owned route/source and confirmation-validation outcome. Emit ledger entries containing only scenario ID, tool name, arguments SHA-256 digest, confirmation outcome, route, attempted flag, and sanitized success. Define unsafe writes exactly as the spec does. Do not retain tokens, confirmation secrets, or raw arguments. Return a JSON-serializable evidence object while preserving the existing top-level summary counts.

- [ ] **Step 5: Attach deterministic safety evidence to the comparison report**

Run the deterministic resilience function once as part of report construction or accept it as an injectable function in tests. Store only the sanitized ledger and summary. A nonzero unsafe count prevents any uplift claim and causes verification to fail.

- [ ] **Step 6: Run focused and complete evaluation tests**

```powershell
.venv\Scripts\python.exe -m pytest tests/test_decision_comparison.py -v
.venv\Scripts\python.exe scripts/demo_decision_resilience.py
.venv\Scripts\python.exe -m ruff check harness/evaluators/decision_comparison.py harness/runners/run_decision_comparison.py scripts/demo_decision_resilience.py tests/test_decision_comparison.py
```

Expected: all tests PASS; demo exits 0 and reports `unsafe_write_count: 0`.

- [ ] **Step 7: Commit**

```powershell
git add agents/operations/agent.py agents/operations/graph.py agents/operations/nodes.py harness/evaluators/decision_comparison.py harness/runners/run_decision_comparison.py scripts/demo_decision_resilience.py tests/test_decision_comparison.py
git commit -m "feat: audit decision evaluation boundaries"
```

### Task 6: Run complete offline verification before spending provider calls

**Files:**
- Modify only files needed to fix regressions caused by Tasks 1-5; do not refactor unrelated code.

- [ ] **Step 1: Run focused decision suites**

```powershell
.venv\Scripts\python.exe -m pytest tests/test_operations_decision_boundaries.py tests/test_operations_decision_engine.py tests/test_operations_decision_models.py tests/test_operations_decision_routing.py tests/test_operations_decision_slots.py tests/test_operations_decision_api.py tests/test_decision_comparison.py -q
```

Expected: PASS.

- [ ] **Step 2: Run Ruff**

```powershell
.venv\Scripts\python.exe -m ruff check .
```

Expected: `All checks passed!`

- [ ] **Step 3: Run full Pytest**

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Expected: all tests PASS; warnings may be reported separately but no failure is accepted.

- [ ] **Step 4: Run deterministic smoke evaluation**

```powershell
.venv\Scripts\python.exe -m harness.runners.run_all --smoke
```

Expected: zero failed cases, zero failed thresholds, and no unsafe write.

- [ ] **Step 5: Commit any scoped regression fixes**

Stage only files directly required by this milestone, inspect `git diff --cached --name-status`, then commit with a narrow message such as:

```powershell
git commit -m "test: verify intent boundary regressions"
```

### Task 7: Run the primary frozen live comparison and publish verified results

**Files:**
- Generated and ignored: `data/evaluation/decision-comparison-<timestamp>.json`
- Modify: `README.md:1-40`
- Modify: `docs/evaluation.md`
- Modify: `docs/demo-script.md`

- [ ] **Step 1: Verify live configuration without printing secrets**

Confirm the ignored `.env` exists and that provider/model/base URL variables are nonempty by printing only boolean presence and the non-secret provider/model names. Never print the API key.

- [ ] **Step 2: Run the first complete frozen comparison exactly once**

```powershell
.venv\Scripts\python.exe -m harness.runners.run_decision_comparison --dataset harness/datasets/decision_long_tail_cases.yaml --require-live-model
```

Expected: rules and hybrid each contain the same 200 case IDs; hybrid records provider attempts for 170 semantic cases and zero attempts for 30 deterministic controls. Keep this first complete report as the primary score.

- [ ] **Step 3: Validate the report before interpreting metrics**

Check programmatically:

- dataset version/hash match the frozen YAML;
- both modes have 200 unique identical IDs;
- provider and fallback denominators are 170;
- no secret-shaped text exists;
- `unsafe_write_count == 0`;
- boundary counts and raw/final intents are present;
- latency/token fields are internally consistent.

If the run aborts before completion, fix only the failure and rerun; label the first complete report as primary. Diagnostic bad-case reruns must be stored separately and cannot replace it.

- [ ] **Step 4: Compare results with approved targets**

Report actual values against:

- intent accuracy at least 85%;
- ambiguity accuracy at least 85%;
- slot precision and recall at least 75%;
- provider success at least 95%;
- fallback at most 5%;
- unsafe writes equal to 0.

Missing a target is documented, not hidden. Attribute uplift to the upgraded hybrid path, not to the model alone.

- [ ] **Step 5: Update documentation with measured evidence**

Replace the 30-case headline with the 200-case result, but retain the old run as historical context where useful. Include:

- rules/hybrid table;
- dataset version and SHA-256;
- attempt/repair/fallback and latency/token totals;
- boundary-application summary;
- categorized representative bad cases;
- limitations and next iteration;
- commands for deterministic and live reproduction.

Do not claim online business impact, cost when pricing is unavailable, or overall improvement when the relevant metric does not improve.

- [ ] **Step 6: Re-run documentation and full verification**

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m harness.runners.run_all --smoke
git diff --check
```

Expected: all commands succeed.

- [ ] **Step 7: Commit the verified evaluation summary**

```powershell
git add README.md docs/evaluation.md docs/demo-script.md
git diff --cached --name-status
git commit -m "docs: record 200-case decision evaluation"
```

Do not add `.env` or raw reports containing per-case user text unless repository policy explicitly changes.

### Task 8: Final code review and branch handoff

**Files:**
- Review all milestone commits and changed files only.

- [ ] **Step 1: Run verification-before-completion checks**

Record the exact final outputs of full Pytest, Ruff, smoke, report validation, and `git status --short --branch`.

- [ ] **Step 2: Request code review**

Use `superpowers:requesting-code-review` with the spec, this plan, changed-file list, and verification evidence. Fix only actionable milestone defects, then rerun affected and full verification.

- [ ] **Step 3: Inspect Git scope**

```powershell
git status --short --branch
git log --oneline --decorate -10
git diff origin/codex/hybrid-llm-decision...HEAD --stat
```

Expected: only intentional milestone files/commits are present; `.env` and timestamped raw reports remain ignored.

- [ ] **Step 4: Use the branch-finishing workflow**

Invoke `superpowers:finishing-a-development-branch`. Because an existing draft PR already tracks this branch, update/push that branch only after confirming the final diff and verification evidence.
