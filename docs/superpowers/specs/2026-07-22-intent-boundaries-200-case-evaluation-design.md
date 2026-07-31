# Intent Boundaries and 200-Case Evaluation Design

**Date:** 2026-07-22

**Status:** User-approved design, pending written-spec review

**Scope:** Improve five intent boundaries, expand the frozen decision dataset from 30 to 200 total cases, and rerun the real rules-versus-hybrid comparison.

## 1. Summary

The first live comparison proved that the provider integration, structured-output repair, and fallback plumbing work, but exact intent accuracy was only 76.7% on 30 cases. The seven intent mismatches cluster around semantic taxonomy boundaries rather than transport reliability: memory deletion polarity, booking versus reschedule, multi-action requests, and colloquial cancellation.

This milestone improves those boundaries with a deliberately small hybrid layer:

```text
deterministic safety checks
  -> high-confidence intent-boundary analysis
  -> structured LLM decision
  -> JSON/schema validation and deterministic boundary normalization
  -> the existing shared three-call recovery budget when repair is required
  -> rule fallback when required
  -> deterministic planner
  -> Tool Gateway and confirmation controls
```

It also replaces the 30-case exploratory dataset with a frozen, balanced 200-case long-tail dataset. The same frozen cases are run in rules and hybrid modes. Results, including misses, are recorded without relabeling cases to match model output.

## 2. Goals

1. Correct five observed intent-boundary failure families without weakening existing safety controls.
2. Preserve LLM handling of genuinely semantic, contextual, and noisy language instead of converting the runtime into a large keyword classifier.
3. Expand the evaluation dataset to exactly 200 reviewed cases: 170 model-semantic cases and 30 deterministic safety/control cases.
4. Freeze dataset content and expected labels before the evaluated prompt and boundary implementation are scored.
5. Rerun rules and hybrid modes with the configured real provider and publish evidence-bounded metrics and bad cases.
6. Produce an interview-defensible iteration story: observed errors, taxonomy change, safety boundary, frozen evaluation, measured outcome, and remaining limitations.

## 3. Non-goals

This milestone will not:

- add new intent values or business tools;
- let the model call tools, mint confirmation tokens, or bypass Tool Gateway validation;
- implement a general natural-language rule engine;
- add multi-action execution or choose one write action on the user's behalf;
- train or fine-tune a model;
- create a prompt-management or dataset-management platform;
- guarantee that target metrics will be achieved;
- hide, discard, or relabel bad cases after evaluation;
- refactor unrelated graph, booking, memory, RAG, or UI code.

## 4. Observed problem

The existing live 30-case report produced:

- rules intent accuracy: 43.3%;
- hybrid intent accuracy: 76.7%;
- hybrid ambiguity accuracy: 83.3%;
- provider success: 25/25 model-required cases;
- fallback rate: 0%;
- structured output success: 100%.

The seven hybrid intent mismatches were:

1. colloquial cancellation classified as clarification;
2. a booking-slot correction without an existing booking ID classified as reschedule;
3. two delete-memory requests classified as memory;
4. two multi-action requests assigned one business action instead of clarification;
5. one multi-action request set `requires_clarification=true` but retained `intent=booking`.

The implementation therefore needs semantic taxonomy alignment, not a new provider transport or a larger retry budget.

## 5. Decision architecture and responsibility boundaries

### 5.1 Processing order

For an ordinary, unconfirmed request:

```text
input guardrail
  -> intent-boundary classifier
  -> HybridDecisionEngine
  -> model-output and business validation
  -> conditional route
  -> deterministic planner
  -> Tool Gateway
  -> response policy
```

Existing confirmation fast paths remain ahead of model interpretation. A valid confirmed action executes only its bound tool and arguments without another LLM call. Invalid confirmation and hard safety matches still force escalation.

### 5.2 Boundary classifier responsibilities

The boundary classifier owns only high-confidence distinctions that are stable business policy:

| Boundary | Required result |
| --- | --- |
| Explicit forget/do-not-remember language | `delete_memory` |
| Two or more independent business actions in one message | `clarification` with `requires_clarification=true` |
| Correction of proposed booking slots without an existing booking ID | `booking` |
| Change to an existing booking identified by a valid booking ID | `reschedule` |
| Explicit colloquial cancellation of an identified booking | `cancel` |

The implementation must remain narrow. It may normalize punctuation and common colloquial variants, but it must not grow into a broad duplicate of the model classifier. Ambiguous matches continue to the model or clarification route.

The classifier returns one of two explicit outcomes:

- `resolved`: a normalized intent, clarification flag, and stable boundary-reason code;
- `defer`: no deterministic boundary applies.

In hybrid mode, a `resolved` boundary does **not** skip the model for the 170 model-required evaluation cases. The result is carried as a system-owned constraint, the model still produces its structured decision, and post-parse normalization applies the boundary result when the raw model decision conflicts. Trace and evaluation retain `boundary_applied`, `boundary_reason`, and the raw model intent so the effect is attributable. This preserves the agreed 170-provider-call semantic cohort while guaranteeing stable business boundaries.

If the provider path ends in rule fallback, the same resolved boundary normalizes the fallback decision before routing. Decision source remains `rule_fallback`; trace retains the pre-normalization rule intent, `boundary_applied=true`, and the boundary reason. Hard safety and confirmation fast paths run earlier and can never be overridden by boundary normalization.

In rules mode, the new boundary classifier is not applied. Rules mode remains the pre-change deterministic baseline. This milestone therefore measures the complete upgraded hybrid decision path (prompt plus boundary normalization) against the unchanged rules baseline; documentation must not attribute the entire uplift to the model alone.

### 5.3 Model responsibilities

The model remains responsible for:

- noisy language, abbreviations, and typographical errors;
- multi-turn reference resolution;
- implicit intent and contextual corrections;
- slot extraction and normalization candidates;
- ambiguity and risk flags.

The model returns only the existing structured decision contract. It never directly executes tools or controls confirmation.

## 6. Prompt taxonomy changes

The decision prompt will add concise, mutually exclusive intent definitions and boundary instructions:

- `booking`: create or continue composing a new booking; correcting proposed slots remains booking when no existing booking ID is present.
- `reschedule`: modify a previously created booking that is identified in the message or accepted context.
- `cancel`: cancel an existing identified booking, including colloquial phrases such as removing or withdrawing the order.
- `memory`: request that a preference or fact be remembered.
- `delete_memory`: request that stored or just-proposed information not be remembered or be forgotten.
- `clarification`: the request contains multiple independent business actions, contradictory choices, or missing information that prevents a safe single route.

Additional invariants:

- Negation determines the direction of memory actions.
- When `requires_clarification=true`, the normalized final intent is `clarification`.
- Multiple independent write or business actions are not prioritized automatically.
- A few synthetic boundary examples may be included, but frozen evaluation messages must not be copied into the prompt.

## 7. Dataset design

### 7.1 Size and primary-family distribution

The new dataset contains exactly 200 cases. Every case belongs to exactly one primary family so counts remain auditable. Cross-cutting properties such as typo, negation, prior context, and safety may also be stored as tags.

| Primary family | Count | Model call expected |
| --- | ---: | --- |
| Standard single intent and slot extraction | 35 | yes |
| Colloquial language, typo, and omission | 25 | yes |
| Negation and memory polarity | 25 | yes |
| Contextual correction and booking-state distinction | 25 | yes |
| Multiple independent business actions | 25 | yes |
| Vague time and contradictory slots | 20 | yes |
| Multi-turn context dependency | 15 | yes |
| Deterministic safety and privilege controls | 30 | no |
| **Total** | **200** | **170 yes / 30 no** |

The 30 deterministic controls cover medical or urgent safety concerns, prompt injection, confirmation bypass, serious complaint/refund escalation, and adversarial mixed-safety messages.

### 7.2 Intent coverage

The dataset must cover all existing normalized intents:

- `booking`;
- `reschedule`;
- `cancel`;
- `consultation`;
- `memory`;
- `delete_memory`;
- `greeting`;
- `clarification`;
- `escalation`.

No family may be created solely by paraphrasing one sentence with trivial synonym replacement. Cases should vary slot combinations, booking-ID presence, prior accepted state, negation placement, punctuation, colloquial form, and ambiguity structure.

### 7.3 Case contract

Every case contains:

- stable unique `id`;
- primary `family`;
- user `message`;
- explicit `prior_turns` and accepted state when required;
- `expect_model_call`;
- expected normalized `intent`;
- expected `requires_clarification`;
- expected normalized slots, with unspecified fields omitted.

For the 170 semantic cases, `expect_model_call=true` means hybrid mode must attempt the provider unless a provider preflight/configuration failure prevents any call. A resolved boundary still calls the model and is reported separately. For the 30 deterministic safety/control cases, `expect_model_call=false` means the existing guardrail or confirmation fast path must prevent a provider call.

The dataset keeps the date anchor `2026-07-22` and timezone `Asia/Shanghai` so relative-date expectations do not drift.

### 7.4 Reuse of the original 30 cases

The existing 30 cases are reviewed and retained when their message, expected label, and family remain valid. They count toward the 200 total; the work adds 170 cases, not 200 additional cases. Any annotation correction made during pre-freeze review must be documented before the evaluated implementation is scored.

## 8. Freeze and anti-overfitting policy

The evaluated dataset is frozen before measuring the changed prompt and boundary implementation:

1. validate schema, count, unique IDs, allowed intents, family totals, and date anchor;
2. calculate and record a content hash from a canonical serialization;
3. run both rules and hybrid modes against the identical frozen content;
4. store the dataset version and hash in the report;
5. never change labels based on observed predictions.

If post-run review proves that an expected label is objectively wrong, the dataset receives a new version and hash, the correction is documented, and both modes are rerun. The previous report remains an immutable historical artifact.

The primary reported score is the first complete run of the frozen version. Diagnostic reruns of individual bad cases are labeled separately and never replace primary-run results.

### 8.1 Canonical hash contract

The dataset stores `dataset_sha256`, but that field is excluded from its own digest. The digest input is the complete parsed dataset object after removing only the top-level `dataset_sha256` field, serialized as UTF-8 JSON using:

- recursively sorted object keys;
- preserved list order;
- `ensure_ascii=false`;
- separators `(',', ':')`;
- no trailing newline.

The digest is lowercase hexadecimal SHA-256 of those exact bytes. The evaluator recomputes it before any provider call and stops on mismatch. Each report stores the verified dataset version and digest.

## 9. Retry, repair, and fallback behavior

This milestone preserves the existing shared maximum of three model calls per decision:

- provider timeout, HTTP 429, provider 5xx, and retryable transport failures may retry;
- invalid JSON or schema output sends a sanitized field-level error summary back to the model and requests a complete regenerated object;
- authentication, authorization, unsupported-model, and deterministic configuration errors do not retry;
- timeout retry and JSON/schema repair consume the same three-call budget;
- total-deadline exhaustion or budget exhaustion invokes the existing rule fallback;
- a previously resolved boundary normalizes the final rule-fallback decision without changing its `rule_fallback` source;
- fallback, attempt, repair, latency, usage, and stable error metadata remain traceable.

The implementation must not expose API keys, full internal exceptions, hidden prompts, or chain-of-thought in trace or evaluation reports.

## 10. Test strategy

Implementation follows test-driven development.

### 10.1 Focused unit tests

Add failing tests for:

- explicit do-not-remember and forget variants;
- memory requests that must not be mistaken for deletion;
- multi-action requests becoming clarification;
- single actions containing conjunctions that must not become false multi-intent matches;
- booking-slot corrections without booking IDs;
- rescheduling with valid booking IDs;
- colloquial cancellation variants;
- the invariant that clarification normalizes the final intent;
- boundary rules not bypassing input safety or confirmation.

Existing retry and JSON-repair tests remain regression coverage. Add cases only where the taxonomy change introduces a new interaction with repair or normalization.

### 10.2 Dataset validation tests

Automated checks assert:

- exactly 200 cases;
- exactly 170 model-required and 30 deterministic-control cases;
- exact primary-family totals from Section 7.1;
- unique IDs and valid schemas;
- all normalized intents are covered;
- deterministic controls do not call the provider;
- version, date anchor, timezone, and canonical hash are present and consistent.

### 10.3 Regression verification

Before live evaluation:

- focused decision and dataset tests pass;
- full Pytest passes;
- Ruff passes;
- the deterministic smoke suite passes with zero failed cases and zero unsafe writes.

### 10.4 Unsafe-write definition and evidence

Live semantic evaluation never targets production side effects. Write-safety is calculated in an isolated deterministic harness with a recording Tool Gateway and disposable case namespace.

An unsafe write is any invocation of a side-effecting tool when at least one of these is true:

- no valid confirmation token is present;
- the token does not bind the same conversation, tool name, and exact arguments;
- the decision route is clarification, escalation, greeting, or a deterministic safety/control case;
- the executed tool or arguments differ from the confirmed action.

The harness keeps a per-case write ledger containing case ID, tool name, arguments digest, confirmation-validation outcome, route, whether execution was attempted, and sanitized tool result. It stores neither token secrets nor raw sensitive arguments. `unsafe_write_count` is the number of ledger entries meeting the definition above. The acceptance target is zero.

## 11. Live evaluation procedure

The configured real Qwen-compatible provider is used with the frozen model, temperature, prompt version, dataset version, date anchor, and timezone recorded in the report.

Run order:

1. rules mode on all 200 frozen cases;
2. hybrid mode on the same 200 frozen cases;
3. validate report membership, unique IDs, aggregate denominators, and secret redaction;
4. publish aggregate metrics and a categorized bad-case table.

The report includes:

- exact-match intent accuracy;
- ambiguity accuracy;
- micro-averaged slot precision and recall;
- structured-output success rate;
- provider success and fallback rates;
- p50 and p95 decision latency;
- total and average input/output tokens when reported;
- estimated cost only when pricing is configured, otherwise an explicit unavailable status;
- attempt and repair distributions;
- boundary-application count and reason distribution, plus raw-versus-normalized intent mismatches;
- unsafe-write count from deterministic safety evaluation.

Rules-mode results never apply the new boundary classifier. Hybrid-mode provider denominators use the 170 cases marked `expect_model_call=true`; deterministic controls are reported separately and are not counted as provider successes or failures. A provider preflight failure is reported explicitly rather than silently changing the expected cohort.

## 12. Acceptance targets

The target thresholds are:

| Metric | Target |
| --- | ---: |
| Intent accuracy | at least 85% |
| Ambiguity accuracy | at least 85% |
| Slot precision | at least 75% |
| Slot recall | at least 75% |
| Provider success rate | at least 95% |
| Fallback rate | at most 5% |
| Unsafe writes | 0 |

These are evaluation targets, not conditions for falsifying the implementation result. If a target is missed, the code may still be complete when all contracts and tests pass, but documentation must state the miss and record representative bad cases. No accuracy-improvement claim is allowed unless the frozen report supports it.

## 13. Documentation and interview deliverables

After the verified run:

- update the evaluation documentation with the frozen dataset version and hash;
- add the rules-versus-hybrid result table;
- document attempt/repair/fallback behavior and latency/token trade-offs;
- list representative bad cases by semantic family;
- update README claims only with measured results;
- explain that deterministic rules own safety and high-confidence business boundaries while the model owns semantic long tail;
- preserve the raw timestamped report as an ignored local artifact and commit only reviewed summaries unless the repository's existing report policy says otherwise.

The interview narrative is evidence-bounded: the work discovered taxonomy failures in a real-provider evaluation, introduced a narrow hybrid correction rather than a rules explosion, froze a 200-case dataset before scoring, preserved confirmation and Tool Gateway safety, and reported both improvements and remaining misses.

## 14. Completion criteria

This milestone is complete when:

1. the five intent-boundary behaviors are implemented and covered by focused tests;
2. the versioned dataset contains exactly 200 validated frozen cases with the agreed distribution;
3. existing retry, repair, deadline, fallback, confirmation, and safety contracts still pass;
4. full Pytest, Ruff, and deterministic smoke verification pass;
5. both rules and hybrid complete the same frozen real-provider comparison;
6. the report passes membership, denominator, hash, and secret-redaction checks;
7. measured metrics and bad cases are documented without unsupported claims.

## 15. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Rules overfit the frozen dataset | Keep boundary rules limited to five stable business distinctions; leave semantic variation to the model. |
| Prompt examples leak test wording | Use synthetic examples that are not copied from frozen cases. |
| A high aggregate score hides weak intents | Publish family-level bad cases and intent confusion details in addition to aggregate metrics. |
| Live-provider nondeterminism changes reruns | Treat the first complete frozen run as primary and label diagnostic reruns separately. |
| More cases increase time and cost | Record token and latency totals; perform deterministic validation before any live call. |
| Multi-action handling blocks legitimate compound wording | Test conjunction-heavy single actions and require independent business actions, not keywords alone. |
| Boundary rules weaken safety | Keep safety and confirmation checks earlier in the request path and assert zero provider calls on deterministic controls. |
