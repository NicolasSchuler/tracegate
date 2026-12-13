# Inspect your first snapshot

A traceback tells you where execution stopped. A snapshot can also show the
values that reached that line. In this example you can explain a failure
without rerunning the program or sending data to a model.

## Start from source

Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
Use the current source for the `quickstart` command, full research harness
and notebook. The [published package](https://pypi.org/project/llmdebug/)
can lag behind the checkout.

```bash
git clone https://github.com/NicolasSchuler/tracegate.git
cd tracegate
uv run --locked --no-dev --extra cli llmdebug quickstart --dir .llmdebug/example
```

The first run installs dependencies. After that, this example works offline.
It captures a deliberate `ZeroDivisionError` in an isolated directory and
shows the line that failed.

```python
return total_latency_ms / completed_requests
```

Find the two local values. The code has accumulated 120 milliseconds of
latency, but zero requests have completed. You now know why the division
failed. Deciding what “average latency” should mean before the first
completion is a separate application decision.

## Read the snapshot

```bash
uv run --locked --no-dev --extra cli llmdebug show --dir .llmdebug/example
uv run --locked --no-dev --extra cli llmdebug list --dir .llmdebug/example
```

Open `.llmdebug/example/latest.json`. The top-level session records the
capture name, time and version. The `snapshot` object contains the exception
and prioritized frames. Here is an excerpt with unrelated fields omitted.

```json
{
  "schema_version": "2.1",
  "kind": "llmdebug.debug_session",
  "session": {"name": "quickstart_example"},
  "snapshot": {
    "exception": {"type": "ZeroDivisionError", "message": "division by zero"},
    "frames": [{
      "function": "_calculate_average_latency",
      "code": "return total_latency_ms / completed_requests",
      "locals": {"total_latency_ms": 120, "completed_requests": 0}
    }]
  }
}
```

Start at the default `crash` detail. Use `--detail full` for more frames or
`--detail context` for captured reproduction and environment information.
The example disables environment and Git enrichment. The [CLI reference](cli-reference.md)
also covers frame selection, diffs and exports.

## Capture a failure in your project

For an existing project, install the package in the same environment as
the code or tests you are debugging. For example, in an activated virtual
environment, `uv pip install 'llmdebug[cli]'` installs the published CLI and
pytest plugin. To use the checkout, run `uv pip install -e '.[cli]'` from
its root with the intended virtual environment active.

With pytest plugin discovery enabled, run your failing test and then
`llmdebug show` in the same directory. The default capture location is
`.llmdebug/latest.json`. If a snapshot is missing, see [troubleshooting](troubleshooting.md).

Outside pytest, decorate a function or wrap the smallest block you need
to inspect. The original exception still propagates.

```python
from llmdebug import SnapshotConfig, debug_snapshot, snapshot_section

config = SnapshotConfig(out_dir=".llmdebug", redaction_profile="ci")


@debug_snapshot(config=config)
def average_latency(total_ms, completed):
    return total_ms / completed


with snapshot_section("load input", config=config):
    total_ms, completed = 120, 0

average_latency(total_ms, completed)
```

On your next failure, compare the snapshots with `llmdebug diff`. For
Jupyter, hooks, middleware or configuration, see [capture entry points](configuration.md#capture-entry-points).

**Before sharing a snapshot**, inspect the source, paths, local values and
metadata. [Redaction profiles](configuration.md#redaction-profiles) reduce
exposure, but sensitive values may remain. Send only the fields needed to
investigate the failure.

## Connect an MCP client

The Model Context Protocol (MCP) server gives an editor or agent access to
local snapshots. From the TraceGate checkout, install the command-line and
MCP extras together.

```bash
uv sync --locked --no-dev --extra cli --extra mcp
```

Configure your client to start the server over standard input and output.
For clients using an `mcpServers` object, replace both absolute paths below.
The first points to the installed program. The second points to the project
whose snapshots the client should access.

```json
{
  "mcpServers": {
    "llmdebug": {
      "command": "/absolute/path/to/tracegate/.venv/bin/llmdebug-mcp",
      "env": {"LLMDEBUG_MCP_ROOT": "/absolute/path/to/project"}
    }
  }
}
```

Use `llmdebug_diagnose` first. If you are using the example above, point
the root at the checkout and pass `out_dir=".llmdebug/example"`. Otherwise
the server looks in `.llmdebug` under its root. Output paths outside that
root are rejected.

Use `llmdebug_frame` to inspect one frame and `llmdebug_diff` to compare
two failures. The [MCP reference](mcp-reference.md) describes the remaining
tools, response fields and errors. The [evidence-first workflow](evidence_first_protocol.md)
shows how to test a debugging hypothesis against a captured failure.
