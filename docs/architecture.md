# How TraceGate works

TraceGate separates capturing a failure from deciding what to disclose.
The `llmdebug` package records an exception, frames, source and local values.
You can inspect that snapshot directly. In a repair experiment, the harness
in `evals/` also decides which evidence reaches the backend.

## How an adaptive attempt works

![TraceGate selects failure evidence and budget, a backend proposes a patch, and the harness tests the result.](assets/disclosure.svg)

1. **Capture.** The harness runs the case and collects the failing test output
   and, when enabled, a structured snapshot. The traceback is available before
   any additional helper call.
2. **Choose evidence.** An optional informativeness check can skip the helper
   when the traceback is sufficient. The gated condition uses rules. With
   online control active, the helper policy selects a feasible action using
   failure signals, budget and previous outcomes. An optional decision model
   can advise on feasible actions.
3. **Apply the action.** Some actions construct a small view directly, such
   as a frame with local values. Others let a helper request more evidence.
   The harness filters requests against the selected action. Logs distinguish
   what was selected from what was executed and supplied.
4. **Propose and verify.** The budget policy controls whether to raise an
   attempt limit. The repair backend receives the permitted context and
   proposes the patch. The harness applies it and reruns the tests.
5. **Record feedback.** Results record the outcome and cost. The policy
   event logs capture decisions and rewards for online learning and analysis.

[Follow a recorded attempt](worked-example.md) or inspect the
[backend routing](eval_baseline_callgraph.md) and
[policy design](adaptive_online_policy_design.md). The
[study protocol](study-protocol.md) specifies which options were active
for the published experiments.

## Package interfaces

The CLI, pytest and Jupyter plugins, web middleware, decorators, context
managers and MCP server share the capture and presentation code. An
optional root cause analysis (RCA) workflow records hypotheses and
verification steps. It can be used independently of the evaluation harness.

## Package layers

Dependencies run from the interfaces into the application and its storage
code. The core stays independent of the command line, plugins and MCP tools.
For individual files, see the [module map](#module-map).

| Layer | Responsibility | Example |
| --- | --- | --- |
| Interfaces | Translate a test failure or user request into a core operation | The pytest plugin passes an exception to capture. |
| Application and core | Build the snapshot, filter views and evaluate RCA transitions | `capture.py` collects frames and `serialize.py` converts values. |
| Storage and codecs | Persist snapshots and RCA history in the selected format | `output.py` coordinates encoding, file rotation and the SQLite index. |

## Capture pipeline

The capture path builds a versioned session before saving it. When you
read that session, the CLI or MCP server can request a smaller view.

| Stage | Module | What happens |
|---|---|---|
| **Capture** | `capture.py` | Walks the traceback, collects N frames, source context, locals, environment, git status, async context |
| **Serialize** | `serialize.py` | Safe-repr of every local, array shape/stats extraction, PII redaction via compiled regex patterns |
| **Session** | `_debug_session.py` | Assembles the schema-versioned snapshot dict, error categorisation, hypothesis suggestions |
| **Output** | `output.py` | Writes the snapshot file, maintains `latest.json` symlink, enforces `max_snapshots` rotation, indexes metadata into SQLite |
| **Read** | `detail_filter.py` | Selects a `crash`, `full` or `context` view of the saved session |

## RCA workflow

An agent or a person can submit actions through the [MCP tools](mcp-reference.md)
or the [Python API](rca-api-reference.md). A typical investigation follows
three steps.

1. Bind evidence from the captured failure and state a falsifiable hypothesis.
2. Plan a change, apply it and record what the verification showed.
3. Resolve the issue if the checks pass. If they fail, reconsider the
   evidence or revise the plan.

The [action matrix](rca-api-reference.md#action-matrix) lists the available
next actions from each state, including how to reopen a resolved issue
or recover from a stall.

### Gate Modes

Gates evaluate whether an action should be allowed given the current state and
evidence quality. Three modes control strictness:

| Mode | Behaviour |
|---|---|
| **off** | No checks; all transitions allowed |
| **soft** (default) | Warnings emitted but action proceeds |
| **strict** | Missing prerequisites block the action |

Stall detection kicks in after a configurable number of consecutive repair
attempts that bring no new evidence, hypothesis, plan or passing verification
(default: 3), moving the session to `stalled` with coaching hints.

## Module Map

| Module | Layer | Responsibility |
|---|---|---|
| `__init__.py` | Interface | Public API: `@debug_snapshot`, `snapshot_section`, `install_hooks` |
| `cli.py` | Interface | Click-based CLI: `llmdebug quickstart`, `show`, `diff`, and `list` |
| `mcp_server.py` | Interface | MCP server exposing tools to IDE agents (stdio transport) |
| `mcp_rca.py` | Interface | MCP tools for RCA state transitions |
| `mcp_git_context.py` | Interface | MCP tool for enhanced git context |
| `mcp_contract.py` / `mcp_types.py` | Interface | MCP response formatting and type contracts |
| `pytest_plugin.py` | Interface | Automatic snapshot capture on test failures |
| `jupyter_plugin.py` | Interface | IPython/Jupyter exception-hook integration |
| `middleware.py` | Interface | ASGI and WSGI middleware for web frameworks |
| `capture.py` | Core | Central capture pipeline: stack walking, frame collection |
| `serialize.py` | Core | Safe serialization, array stats, PII redaction |
| `config.py` | Core | `SnapshotConfig` dataclass and type aliases |
| `detail_filter.py` | Core | Read-time disclosure filter (crash / full / context) |
| `error_categories.py` | Core | Automatic error classification and fix suggestions |
| `hypotheses.py` | Core | Hypothesis generation from error patterns |
| `redaction_policy.py` | Core | Profile-based redaction resolution (dev / ci / prod) |
| `hooks.py` | Core | `sys.excepthook` installation and PII pattern registry |
| `git_context.py` | Core | Git commit, branch, dirty-file collection |
| `coverage_context.py` | Core | pytest-cov coverage data enrichment |
| `async_context.py` | Core | asyncio task info capture |
| `log_capture.py` | Core | Recent log-record ring buffer |
| `rca_engine.py` | Core | Pure RCA domain logic—builds attempt records, no I/O |
| `rca_transitions.py` | Core | State transition matrix, action validation, coaching hints |
| `gates.py` | Core | Gate evaluation: off / soft / strict enforcement |
| `rca_identity.py` | Core | Failure signature and session-ID derivation |
| `snapshot_types.py` / `snapshot_diff.py` | Core | Snapshot type definitions and structured diff |
| `_debug_session.py` | Core | Schema-versioned snapshot assembly |
| `_snapshot_loader.py` | Core | Snapshot file discovery and loading |
| `_presentation.py` / `_formatting.py` | Core | Human-readable frame and snapshot formatting |
| `output.py` | Application | Snapshot repository coordinator: file I/O, rotation, latest-pointer and index updates |
| `state_db.py` | Infrastructure | SQLite database (WAL mode) for snapshot + RCA metadata |
| `rca_store.py` | Infrastructure | SQLite-backed RCA record CRUD |
| `rca_backend.py` | Infrastructure | Backend adapter (SQLite primary, JSONL fallback) |
| `_json.py` / `compact_keys.py` | Infrastructure | JSON encoding, compact-key mapping |
| `toon_encoder.py` | Infrastructure | TOON (text-optimised object notation) format encoder |

## Key design decisions

- **One capture, several views.** A versioned JSON session stores the
  failure. At read time `detail_filter.py` can return a crash frame, more
  frames or captured context. These [detail levels](cli-reference.md#detail-levels)
  control the output of the inspection tools. The repair harness separately
  chooses what evidence to include in a model request.
- **Bounded output and configurable redaction.** The serializer limits the
  number of items and characters it records. It can call an object's `repr()`
  before truncation. A custom representation may be expensive or contain
  private data. The [redaction profiles](configuration.md#redaction-profiles)
  describe which fields are filtered. Check the source snippets and local
  values before sharing a snapshot.
- **Shared storage.** SQLite stores snapshot metadata and RCA records.
  `state_db.py` requests write-ahead logging and retries when the database
  is busy. Multiple workers can still contend for a write. File locks
  coordinate updates to the snapshot directory.

## Dependency Rules

```
Interfaces  ──►  Application / Core  ──►  Infrastructure
     │                    │                    │
  cli.py              capture.py           state_db.py
  mcp_server          output.py            rca_store.py
  pytest_plugin       rca_engine.py        rca_backend.py
  middleware          serialize.py         _json.py
```

1. **Interface adapters import inward—never the reverse.** `capture.py`,
   `output.py`, and storage modules must not import `cli.py`, `mcp_server.py`,
   the pytest/Jupyter plugins, middleware, or their adapter helpers.

2. **Application modules may coordinate core and infrastructure code.**
   `capture.py` → `serialize.py` and `capture.py` → `output.py` → `state_db.py`
   are deliberate flows. `output.py` is therefore an application repository
   coordinator, not a dependency-free persistence primitive.

3. **Domain logic stays isolated where it is explicitly modelled.** RCA state
   transitions and gate evaluation remain separate from persistence adapters;
   entrypoints should not accumulate reusable decision logic.

4. **Optional dependencies are guarded.** `click`, `rich`, `mcp`, and
   `ipython` are imported behind try/except blocks so the core library
   stays dependency-light.

The interface edge is enforced by
`tests/test_architecture_boundaries.py`, including imports nested inside
functions. `deptry` serves a different purpose: it checks declared external
package dependencies and does not enforce internal package layering.
