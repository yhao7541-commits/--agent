# Single Agent Tool Orchestration Migration Plan

> Current decision: old split Agent implementation is removed from the active codebase. The project baseline is single Operations Agent orchestration with governed tool execution.

## Goal

Use one public runtime facade:

```text
FastAPI
  -> OperationsAgent
  -> LangGraph state machine
  -> Tool Gateway
  -> booking / knowledge / memory / escalation tools
  -> Services / DB / RAG / MemoryStore / Trace
```

## Assumptions

- The source of truth is `/api/operations/chat`.
- Legacy Web/chat URLs may remain as compatibility surfaces, but internally they must call `OperationsAgent.run_turn()`.
- Booking, consultation, memory, and escalation are tool/service capabilities, not separate stateful specialist agents.
- Write tools must keep schema validation, confirmation interception, confirmation token validation, and trace recording.
- Documentation and GitHub skill files must describe single-agent orchestration, not split-agent collaboration.

## Implementation Steps

1. Add `agents/operations/agent.py`.
   - Export `OperationsAgent`.
   - Delegate `run_turn()` to the LangGraph runner.
   - Verify: `python -m pytest tests/test_single_agent_migration.py::test_operations_api_uses_operations_agent_facade -q`.

2. Route operations API through the facade.
   - `api/operations.py` imports `OperationsAgent`.
   - `/api/operations/chat` calls `operations_agent.run_turn(request.model_dump())`.
   - Request and response models stay unchanged.

3. Migrate compatibility APIs.
   - Appointment compatibility endpoint wraps the request as booking state and returns the confirmation flow.
   - Consultation compatibility endpoint wraps the question and returns the Operations response.
   - Task classification compatibility endpoint returns intent, confidence, missing slots, tool plan, and trace id.
   - Web chat streaming compatibility endpoint yields the Operations reply.
   - User behavior API uses deterministic service aggregation, not a stateful Agent.

4. Remove obsolete implementation and tests.
   - Delete old specialist Agent modules and packages.
   - Delete old unit tests that assert specialist Agent behavior.
   - Remove generated cache directories under those deleted packages.
   - Verify: `python -m pytest tests/test_single_agent_migration.py::test_legacy_agent_modules_are_removed -q`.

5. Update docs and GitHub-facing project skills.
   - README project framing and tree.
   - `docs/architecture.md`.
   - `PROJECT_LEARNING_NOTES.md`.
   - `.github/skills/interview-prep/SKILL.md`.
   - `.github/skills/resume-writer/SKILL.md`.
   - Verify: `python -m pytest tests/test_single_agent_migration.py::test_main_docs_describe_single_agent_tool_orchestration -q`.

6. Run verification.
   - Focused migration: `python -m pytest tests/test_single_agent_migration.py -q`.
   - Operations path: `python -m pytest tests/test_operations_api.py tests/test_operations_graph.py tests/test_tool_gateway.py -q`.
   - Broader suite if focused checks pass: `python -m pytest -q`.
   - Lint if dependencies are available: `python -m ruff check .`.

## Completion Criteria

- No active API imports deleted specialist Agent classes.
- `agents` exports only the Operations runtime surface.
- Main documentation and project skills say “单一 Operations Agent” and “Tool Gateway”.
- Old specialist modules and old specialist tests are absent.
- Focused migration and operations tests pass.
