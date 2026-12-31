# Reference

Exhaustive CLI, on-disk layout, job type configuration, receipt schema, and
failure phases. The [README](../README.md) explains why the system is shaped
this way; this file is the manual.

## Cancelling Jobs

The operator console offers confirmed cancellation when job controls are enabled
(`operator --job-control`, also usable with `--admission-control`). The dialog
names the job, its owner and route. Pending and deferred jobs are removed without
starting. For a running job, acceptance means **cancelling**, not stopped: the
worker sends SIGTERM to its own recorded process group and keeps the execution
mutex until that group is quiescent. Cleanup has no new timer. A separately
confirmed **Force stop** sends SIGKILL and can lose unsaved work. Existing worker
cleanup of surviving descendants after the command leader exits still applies.
An unresolved process group remains in `running/` with `ownership_unknown`;
neither a cancellation request nor a signal is proof that the GPU is free.

Cancellation preserves saved outputs, other jobs and the current queue pause.
It affects managed jobs, not external leases. A running worker must advertise
`job-cancellation.v1`; older workers are explicitly refused rather than silently
pretending that a request worked. The browser binds confirmation to the displayed
request digest, status and start timestamp, so a stale dialog cannot cancel a
later dispatch attempt. Requests have idempotent action receipts under
`operator-actions/`, with the accepted request and signal progress retained beside
the job and the final cancellation included in `receipt.json`.

Job authors need no adapter for basic process termination. For graceful Python
cleanup, install the optional hook once and call its safe point between units:

```python
from gpu_queue.cancellation import cancellation

with cancellation() as stop:
    try:
        for batch in batches:
            stop.checkpoint()
            process(batch)
    finally:
        save_partial_results()
        close_resources()
```

`stop.requested` supports custom control flow; `stop.wait()` supports an idle
event wait. Managed SIGTERM sets the event; `checkpoint()` raises `Cancelled`
(a `SystemExit(130)`), running normal `finally` cleanup. The context restores the
previous handler afterward. Outside a managed worker it leaves signal handling
unchanged. Install the context from Python's main thread before starting work;
thread workers can share the returned token. Keep cleanup inside the context.

Other runtimes use their normal SIGTERM handler and `finally`/exit cleanup.
The worker exports `GPU_GREENROOM_CANCEL_REQUEST`, the absolute path to the
durable JSON request, for tools that check a file at a safe point. The file is a
request to stop, not permission to launch a continuation or release the lock.
For example, a Node runner can set an `AbortController` from
`process.on('SIGTERM', () => controller.abort())`, then use its signal at async
boundaries and close resources in `finally`. A new checkpoint continuation should
not be submitted on cancellation; this is distinct from yielding to queued work.
The existing checkpoint helper and worker enforce this at handoff and recovery:
an exact unstarted successor is cancelled with its parent while checkpoint bytes
are preserved. The worker also closes handoffs from older producer helpers before
releasing execution authority. Conflicting handoff identity is held for recovery,
not treated as permission to execute another unit. Performance deferral recovery
likewise resolves an accepted cancellation before reoffering the measurement.

CLI control uses `cancel JOB` for queued work, `cancel --running JOB` for graceful
running cancellation and `cancel --force JOB` for explicit force stop. The HTTP
control is `POST /api/job-cancel` with the existing operator authentication and
`job_id`, `request_digest`, `expected_status`, `expected_started_at`, `request_id`
and boolean `force`. It offers no arbitrary PID or command surface.

## Performance-Sensitive Runs

Use `--performance-window "reason for measurement"` on `submit` or
`submit-command` for jobs that need operator coordination before timing.
Command.v2 and command.v3 manifests accept the same nonblank
`performance_window` field. Ordinary jobs do not prompt.

Operator confirmation asks for Chrome, live rendering, and other competing
GPU activity to stop before measuring. Greenroom does not close, suspend, or
signal unrelated applications.

### Parked Confirmation (Dispatch Policy v6)

Dispatch policy `gpu-greenroom.dispatch-policy.v6` keeps unanswered
performance jobs pending without taking an execution slot. Enable it through
`dispatch-policy --config` with an otherwise unchanged policy only after the
worker, console, and external-admission/checkpoint clients support v6. Workers
must advertise `performance-admission.v1`; a pre-v6 reader refuses the policy
rather than treating an unanswered offer as runnable.

**Upgrade all dispatch participants together, even from earlier v6 builds.**
The v6 schema and capability describe stored requests, not scheduling
compatibility. A previous worker or lease client can bypass an accepted
Start. Inventory every worker, console, direct and queued lease client,
including embedded callers. Stop old claimers and keep them stopped. At an
idle boundary with no outstanding Start, execution or lease, hold the
execution lock and pause new starts. Switch the worker, console and all
claim entry points to the same revision. Verify the actual running sources,
retire old processes, and check the installed client against an accepted
measurement in a separate queue before reopening admission. Preserve queue
data and policy; retain the prior installation for coordinated rollback.
For the startup handoff use a pause with contention class
`dispatch-maintenance`: it excludes direct lease acquisition by upgraded
clients even after the execution lock is released for worker recovery.
Verify the recovered services before resuming that exact pause. Ordinary
pauses still permit direct leases. Panic blocks direct leases, including
after escalation of an ordinary or maintenance pause. It can keep the
same epoch. Inspect the stop in the monitor and explicitly release it
there, or use single-queue `resume --expected-pause` with the complete
observed `pause_state` JSON object. An epoch alone (including aggregate
resume) cannot release a panic.
Do not enable this arrangement with unaccounted or mixed-version callers.

The native dialog and authenticated console show one question, bound to
the same job, request digest and attempt. The worker offers it when the
measurement can go next. Other eligible work can proceed until you answer.
If another job takes the slot while you decide, the native prompt withdraws
that offer. The measurement keeps its place and can ask again later.
Closing Chrome is advice, not a process check.

Each popup describes only its own job. The monitor shows the worker's
last observed measurement window above the queue, even if a filter hides
the running job. Check the observation time after answering in another
window. An unverified reading is not an all-clear.

**Start measurement** reserves the next available dispatch only if execution
is free at confirmation. An intervening claim leaves the measurement queued
without accepting Start. Once accepted, later submissions cannot take that
slot. Until pickup, the console distinguishes an accepted Start from
execution. The worker must claim the pending request within one fresh
operator observation (15 seconds). If pickup stalls, the monitor or the
returning worker withdraws that permission and reports the missed start.
The monitor gives precedence to any active measurement over a previous
missed pickup. The job keeps its place.
Once a worker can offer it again,
use the console for a fresh Start; there is no automatic second popup.
This is not a timeout on work already claimed.

The worker rechecks the command and its inputs before execution. Prepare a
saved plan again if its validated paths no longer cover the actual script.
A pause that blocks the job or a policy change withdraws an unused Start;
the worker will need a new confirmation. Confirmation is not evidence of
GPU quietness.

A registered runtime identity check is the first controlled command after
Start, not a background check while you decide. The monitor distinguishes
that check from measurement. The startup clock runs from the accepted Start
through worker preflight and any runtime check. After two minutes without
measurement, Greenroom records an advisory for the owner, even without a
runtime hint.
The normal escalation to the operator applies. Cancel covers both steps;
an accepted cancellation prevents a subsequent measurement launch.
A configured timeout applies
to the check and to the measurement separately; neither has an implicit
deadline. Failure of the check prevents measurement. External lease tickets
are for polling clients, and cannot request worker measurements.

**Remind me later** retains the question's place without reserving execution.
Later measurements wait behind the reminder, including Quick submissions.
Explicit queue placement still applies.
**Dismiss** closes just the native prompt. The request stays in the console
without repeating that notice. You can still start it, set a reminder, or use
**Cancel run** in the console. Cancelled requests can be restored as new
queue entries.
Decisions and superseded offers are stored with the job, separately from the
execution receipt. While production uses an earlier policy, behavior is as
described below.

### Legacy In-Slot Confirmation (Dispatch Policy v1-v5)

At dispatch, the macOS native dialog defaults to Cancel run; only Start
measurement launches the underlying command. Missing console, unsupported
host, or dialog failure refuses launch unless the exact attempt was answered
through the console.

The prompt includes **Remind me later** and an editable **Remind me in
(minutes)** field, initially **5**. Choosing that action puts this same job in
`deferred/` after confirmation-process quiescence, releases the execution lock,
and lets other queued work proceed. Positive fractional minutes are supported;
invalid input reopens the prompt with a correction message. At the chosen time
the job regains ordinary dispatch eligibility under the current queue policy.
It does not interrupt running work or bypass pause, leases, or its service class,
and a fresh Start measurement confirmation is still required. The delay and
request digest are receipted in `performance-deferrals/`; deferral survives a
worker restart and is not a failed or cancelled run. Older workers cannot
dispatch a job while it remains in `deferred/`.

Until the operator chooses an action, the job holds its assigned execution slot
without a response timeout. Cancel releases it after normal process-group quiescence.
The caller's command timeout starts after confirmation, not during the prompt.
Existing queue pause, leases, ordering, Stop and worker shutdown remain in force.
Workers need `performance-window.v1`; an older worker leaves the request pending
rather than silently running without confirmation.

`performance-window.json` in the native job directory records confirmation,
operator wait, workload PID, workload command wall time, and terminal failure
phase. The main receipt embeds this record, the actual wrapper argv and the
underlying `workload_argv`. The console distinguishes waiting for confirmation
from measuring. Confirmation is operator acknowledgement, not a GPU-quietness
measurement: `quietness_proved` remains false. Workload-specific environmental
telemetry still determines whether a performance comparison is informative.

When the worker finishes cleanup and releases the execution mutex, a one-way
native notice names the job and whether it finished, failed, was interrupted,
or was cancelled. It does not wait for dismissal and does not hold the queue
for another acknowledgement. It describes this job's performance window, not
global GPU availability. Unknown process ownership produces a cleanup warning,
never an end-of-window notice. Stale recovery uses the same distinction.

`performance-completion-notice.json` records the per-job notice attempt;
`performance-ownership-warning.json` records an unresolved-cleanup warning.
Each is claimed once before the native call, preventing duplicate submission
by concurrent recovery. A warning can later be followed by a distinct terminal
notice when recovery confirms the processes have stopped. `submitted` means
the native API accepted the notice, not that a human saw it. `failed` records
an API failure; `submission-unknown` preserves an interrupted attempt without
silently retrying it. Notification failure does not change or rerun the job.

## CLI

```bash
# Jobs
gpu-greenroom submit <job-type> <input-path> [output-dir] [-p key=value ...] [--cwd DIR]
gpu-greenroom list [-s pending|deferred|running|done|failed|cancelled]
gpu-greenroom status <job-id>
gpu-greenroom cancel <job-id>          # pending or deferred jobs

# Exact-argv jobs (no job type, no substitution)
gpu-greenroom submit-command --agent-id NAME --repo-root DIR --cwd DIR --route-identity LABEL \
  [--env K=V ...] [--output-dir DIR] [--timeout SECONDS] -- <argv...>
gpu-greenroom submit-command --manifest /path/to/gpu-greenroom.command.json

# Worker
gpu-greenroom worker [--poll SECONDS]  # runs jobs sequentially, reloads job_types.json every poll
gpu-greenroom pause --owner NAME --epoch ID     # finishes the current job, then waits
gpu-greenroom panic [--owner NAME] [--reason TEXT] [--kill-unmanaged-webgpu] # pause immediately + SIGKILL running child group
gpu-greenroom resume --owner NAME --epoch ID [--expected-pause JSON]  # use the observed pause record for panic
gpu-greenroom recover                  # move running jobs whose worker PID is gone to failed/
gpu-greenroom doctor --json            # executable discovery, imports, queue writes, dispatch availability
gpu-greenroom telemetry [--since-hours HOURS] [--json] # retained queue observations, not measured scheduling savings

# Lineage
gpu-greenroom lineage <job-id | sha256 | path> [--json]

# Retention
gpu-greenroom gc --dry-run [--grace-hours 72] [--authority TEXT] [--no-size] [--json]
gpu-greenroom gc --apply --epoch ID --owner NAME
gpu-greenroom retain NAME --owner NAME --reason TEXT [--until ISO-DATETIME]
gpu-greenroom retain --list
gpu-greenroom retain NAME --unpin

# Operator console
gpu-greenroom operator --port 8765                       # one-shot; prints a token URL
gpu-greenroom operator --local-operator --admission-control --identity-label Agent --port 8766

# Several queues as one contention class
gpu-greenroom queues register NAME --queue-dir DIR --contention-class CLASS
gpu-greenroom queues status
gpu-greenroom queues pause  --contention-class CLASS --owner NAME --epoch ID
gpu-greenroom queues resume --contention-class CLASS --owner NAME --epoch ID

# Cooperative external leases
gpu-greenroom lease claim \
  --owner render-holder \
  --agent-id render-holder \
  --repo-root /path/to/repo \
  --pid "$PID" \
  --process-group "$PGID" \
  --effective-route "chrome --enable-unsafe-webgpu app.html" \
  --backend metal \
  --device mps:0 \
  --profile interactive-render \
  --supports-checkpoints \
  --ttl-seconds 300
gpu-greenroom lease renew <lease-id> [--interruptible|--not-interruptible] [--ttl-seconds N]
gpu-greenroom lease status
gpu-greenroom lease release <lease-id> --released-by render-holder --reason "capture checkpoint complete"
gpu-greenroom lease recover <lease-id> \
  --expected-start-identity '<process_start_identity from lease status>' \
  --recovered-by operator --reason "recorded process tree exited"

# Bump requests (asking a lease holder for a handoff window)
gpu-greenroom bump request \
  --bump-id resident-cold-load \
  --requester resident-loader \
  --agent-id resident-loader \
  --repo-root /path/to/repo \
  --intended-route "python load_model.py --device mps" \
  --workload-class cold-model-load \
  --memory-pressure 3.3GB \
  --estimated-occupancy 90s \
  --full-quiescence-required \
  --reason "prepare resident model before capture" \
  --callback-address "file:///tmp/resident-callback"
gpu-greenroom bump list [--status pending|grant_pending_checkpoint|granted|declined|closed]
gpu-greenroom bump grant <bump-id> --granted-by render-holder --checkpoint capture-42 [--quiescence-confirmed]
gpu-greenroom bump decline <bump-id> --declined-by render-holder --reason "training cannot checkpoint"
gpu-greenroom bump wait <bump-id> [--timeout SECONDS]

# After a grant, the requester claims its own lease bound to the bump:
gpu-greenroom lease claim ... --handoff-bump-id resident-cold-load
```

The telemetry JSON schema is `gpu-greenroom.telemetry.v2`. Wait and execution
distributions come from retained job timestamps. Bypass evidence distinguishes
claim-time snapshots from historical interval reconstruction. Execution time of
bypassed jobs is not measured time saved, and unexplained wait remains
`unattributed`; it is not assigned to a pause or lease without supporting
evidence. Short completed normal jobs are candidates for investigation, not
proof of Quick eligibility. JSON retains all candidate routes; the text view
labels its top-route display explicitly. Cooperative capability is a producer
declaration, separate from a committed checkpoint handoff or observed GPU release.

Every command accepts `--queue-dir DIR`; the default is `GPU_GREENROOM_DIR`
or `~/.local/state/gpu-greenroom`.

## Queue directory layout

```
~/.local/state/gpu-greenroom/
  gpu.lock              # the execution mutex: flock(LOCK_EX | LOCK_NB)
  coordination.lock     # short-lived lock for JSON state transitions; never execution authority
  paused                # present while the queue is paused
  job_types.json        # optional job type configs, hot-reloaded every poll
  outputs/              # durable output dirs for jobs submitted without an explicit output_dir
  leases/
    current.json        # the current external lease (active, handoff, released, or ownership_unknown)
    history/            # prior lease identities, keyed by SHA-256 of lease ID
    receipts/           # claim, renew, release, handoff, and ownership-unknown receipts
  bumps/
    <bump-id>.json      # inbound bump request state
    receipts/           # request, grant, and decline receipts
  events/               # filesystem-watch wake events for `bump wait`
  pending/<job-id>/     # request.json, status.json
  running/<job-id>/     # at most one; adds stdout.log, stderr.log
  done/<job-id>/        # adds receipt.json
  failed/<job-id>/      # same, with failure_phase set
  cancelled/<job-id>/
```

A job's state is the directory it lives in. Transitions are `rename(2)`
moves, so a crash mid-transition leaves the job in exactly one place. A job
whose process group cannot be confirmed quiesced stays in `running/` with
`finished_at: null`, a `*_quiescence_unresolved` failure phase, the warning
`ownership_unknown:process_group_live`, and a receipt whose `status` is
`ownership_unknown`; `recover` and operator action are the only exits.

## Job type configuration

`job_types.json` maps a job type name to either a bare command list or a
rich config:

| Field | Required | Description |
|---|---|---|
| `cmd` | yes | Command as a list of strings. `{input_path}`, `{output_dir}`, and any param key are substituted. Substitution is single-pass: a param value containing `{input_path}` stays literal. |
| `cwd` | no | Working directory for the subprocess. Overridable per job with `submit --cwd`. |
| `env` | no | Variables merged over the worker's environment. |
| `defaults` | no | Default param values. User params override defaults; `input_path` and `output_dir` always win. |
| `timeout` | no | Seconds. Absent or `null` means no timeout. |
| `source_attestation` | no | `"git-clean-input"`: before launch, hash the input file and record its repository root, commit, and dirty state; refuse to run if the tree is dirty; re-check after the run and fail the job if the input or commit changed underneath it. |
| `runtime_identity_cmd` | no | Command list run before the job. Its stdout, stderr, exit code, and the hash of its executable are recorded in the receipt. Non-zero exit fails the job in the `runtime_identity` phase. Use it to prove which interpreter, backend, or device the job actually ran on. |
| `output_class` | no | Retention class for this job type's outputs: `final`, `witness`, or `intermediate`. Absent means unclassified, which `gc` reports and never collects. |
| `artifact_manifest` | no | Glob patterns relative to `output_dir`. After a successful run, every match is hashed into the receipt. A pattern that matches nothing fails the job. |

Params the template does not consume are recorded in the receipt as
`ignored_params` instead of being silently dropped.

`source_attestation`, `runtime_identity_cmd`, and `artifact_manifest` apply
only to job types declared here. Structured command jobs (`submit-command`)
carry an exact argv and get none of the three; their receipts record those
fields as `null`.

Example:

```json
{
  "trellis2mlx": {
    "cmd": [
      "/path/to/trellis2mlx/.venv/bin/python", "-u", "generate.py",
      "--image", "{input_path}",
      "--output", "{output_dir}/output.glb",
      "--seed", "{seed}",
      "--resolution", "{resolution}"
    ],
    "cwd": "/path/to/trellis2mlx",
    "env": {"PYTHONPATH": ".", "ATTN_BACKEND": "sdpa"},
    "defaults": {"seed": "42", "resolution": "512"},
    "runtime_identity_cmd": ["/path/to/trellis2mlx/.venv/bin/python", "-c", "import mlx.core as mx; print(mx.default_device())"],
    "artifact_manifest": ["*.glb"]
  },
  "echo": ["echo", "{input_path}"]
}
```

See [`job_types.example.json`](../job_types.example.json) for more.

## Receipt schema

Every job that started, or was stopped by timeout, shutdown, or an
operator, gets a `receipt.json`. An unknown job type fails at `dispatch`
with a status record and no receipt. `status` is `done`, `failed`, or
`ownership_unknown` (the job is still in `running/`):

```json
{
  "job_id": "ab8647e17eb0",
  "job_type": "sf3d",
  "status": "done",
  "input_path": "/inputs/skull.png",
  "output_dir": "/outputs/skull/sf3d",
  "repo_root": null,
  "requested_route": null,
  "effective_route": "/path/to/sf3d/.venv/bin/python -u run_greenroom.py --image /inputs/skull.png --output-dir /outputs/skull/sf3d --texture-resolution 1024 --dtype float16",
  "effective_argv": ["/path/to/sf3d/.venv/bin/python", "-u", "run_greenroom.py", "--image", "/inputs/skull.png", "--output-dir", "/outputs/skull/sf3d", "--texture-resolution", "1024", "--dtype", "float16"],
  "effective_cwd": "/path/to/sf3d",
  "effective_env": {"PYTHONPATH": ".", "PYTORCH_ENABLE_MPS_FALLBACK": "1"},
  "environment_inheritance": "worker-plus-overlay",
  "effective_defaults": {"texture_resolution": "1024", "dtype": "float16"},
  "effective_timeout": null,
  "worker_pid": 89531,
  "child_pid": 90112,
  "child_process_group": 90112,
  "child_start_identity": "Tue Sep 23 05:02:11 2026",
  "ignored_params": null,
  "started_at": 1787117889.52,
  "finished_at": 1787117921.06,
  "exit_code": 0,
  "failure_phase": null,
  "error_message": null,
  "warnings": null,
  "request_path": "/queue/done/ab8647e17eb0/request.json",
  "stdout_path": "/queue/done/ab8647e17eb0/stdout.log",
  "stderr_path": "/queue/done/ab8647e17eb0/stderr.log",
  "worker": {"pid": 89531, "capabilities": ["structured-command.v1"], "commit": "9c23d12…", "source_root": "/path/to/gpu-greenroom", "git_dirty": false},
  "input_artifact": {"path": "/inputs/skull.png", "sha256": "…", "size_bytes": 412331},
  "source_attestation": {"mode": "git-clean-input", "root": "/inputs", "commit": "…", "clean_before": true, "clean_after": true, "…": "…"},
  "runtime_identity": {"command": ["…"], "exit_code": 0, "stdout": "Device(gpu, 0)\n", "stderr": "", "executable": {"path": "…", "sha256": "…", "size_bytes": 0}},
  "artifact_manifest": [{"path": "mesh.glb", "sha256": "…", "size_bytes": 8812031}]
}
```

`repo_root` and `requested_route` are set for structured command jobs.
`worker` records the claiming worker's PID, capabilities, and source
checkout (path, commit, dirty state). `input_artifact`,
`source_attestation`, `runtime_identity`, and `artifact_manifest` are
`null` unless the job type asked for them.

Successful jobs also get a `metadata.json` written into `output_dir`
(name, job type, params, output file list, duration) so asset browsers can
display results without reading the queue.

## Failure phases

| Phase | Meaning |
|---|---|
| `dispatch` | Unknown job type, or a structured command with an empty argv; status record only, no receipt |
| `source_preflight` | Input attestation failed: missing input, dirty tree, or unsupported mode |
| `runtime_identity` | The identity probe failed or exited non-zero |
| `launch` | Subprocess failed to start |
| `execution` | Subprocess exited non-zero |
| `metal_gpu_timeout` | Subprocess failed with a Metal command-buffer timeout (`kIOGPUCommandBufferCallbackErrorTimeout`); the worker automatically pauses the queue (`owner: "gpu-greenroom:watchdog"`, `contention_class: "metal_gpu_timeout"`) so no subsequent job is dispatched onto a wedged GPU driver |
| `timeout` | Subprocess exceeded the configured timeout and its process group was quiesced |
| `worker_shutdown` | The worker was asked to stop; the owned process group was quiesced |
| `source_postflight` | Input or its commit changed during execution |
| `metadata` | Could not write `metadata.json` |
| `artifact_manifest` | A manifest pattern matched nothing or a non-file |
| `stale_recovery` | Worker died without cleanup; moved to `failed/` by `recover` (preserving `last_observed_alive_at` from `heartbeat.json` and `correlated_windowserver_restart` when macOS `WindowServer` restarted between job launch and recovery) |
| `completion_quiescence_unresolved` | Leader exited but the process group could not be confirmed dead; job stays in `running/`, receipt status `ownership_unknown` |
| `timeout_quiescence_unresolved` | Timed out and the process group could not be quiesced; same handling |
| `worker_shutdown_quiescence_unresolved` | Worker stopped and the process group could not be quiesced; same handling |
| `launch_quiescence_unresolved` | Launch failed and a process group is still live; same handling |

## Lease and bump states

Lease `lifecycle_state`:

| State | Meaning |
|---|---|
| `active` | An external process owns the GPU. Worker dispatch is blocked. |
| `handoff` | A bump was granted; the requester may claim a new lease bound to that bump. Worker dispatch stays blocked. |
| `released` | The holder released. Worker dispatch resumes. |
| `ownership_unknown` | TTL expired, the PID died, or its recorded start/group identity is missing or changed. Ordinary release and renewal cannot clear it. Worker dispatch stays blocked until explicit recovery. |

New direct and queued claims require a live `--pid`; Greenroom records its
observed process-start identity, and checks `--process-group` against the host
when supplied. Lease IDs must not be recycled. A healthy holder may release
after positively settling its GPU work while its application remains alive.
This is cooperative settlement, not a GPU-memory measurement. Renewal preserves
lifecycle state; it cannot manufacture `released` or `handoff`. A holder may
report `ownership_unknown`, but cannot renew it back to active.

`lease recover` takes the existing execution flock and the exact recorded start
identity. It succeeds only when both the recorded PID and recorded process
group are gone, writes a separate recovery receipt before permitting dispatch,
and preserves an already-granted handoff. It never signals or kills a process.
Legacy leases without a start identity, leases without a recorded process group,
and still-live unknown holders stay blocked: they require an explicit
operator-led reconciliation, not ordinary release or an invented replacement
identity. Previously released records remain historical releases; this update
does not infer that their old workloads are currently running.

Bump `status`:

| State | Meaning |
|---|---|
| `pending` | Waiting for the holder to answer |
| `grant_pending_checkpoint` | Granted, but the holder has not reached its checkpoint; `lease release` completes it |
| `granted` | Handoff window is open; `bump wait` returns |
| `declined` | Holder declined with a reason |
| `closed` | Administratively closed |

## Structured command jobs

`submit-command` admits a repository-local accelerator command without
adding a global job type. It accepts flags or a caller-owned
`gpu-greenroom.command.v1` JSON manifest:

```json
{
  "schema": "gpu-greenroom.command.v1",
  "agent_id": "example-agent",
  "repo_root": "/path/to/repo",
  "cwd": "/path/to/repo",
  "env": {"BACKEND": "mlx"},
  "output_dir": "/durable/results/grid32",
  "route_identity": "assays/grid32-bounded",
  "argv": ["/path/to/repo/.venv/bin/python", "-u", "scripts/grid32.py"],
  "timeout": null
}
```

`agent_id` is the exact owning identity declared by the caller. It is
optional for compatibility with historical requests, which the console
labels `not recorded`; it is never inferred from a route, worktree, or
environment. A manifest and `--agent-id` cannot be combined. `argv` runs
with `shell=False`; nothing is reparsed and no template substitution is
applied. `timeout: null` means no Greenroom-authored timeout. The
environment is the worker environment plus the recorded overlay.
Native UI isolation is worker-owned: a request cannot enable or disable
it. The original request preserves submitted values; the receipt records
any corrected overlay in `effective_env` and active suppression in
`injected_env`.

Submission returns JSON with the job id, queue directory, request path,
output directory, and requested route. Receipts preserve requested route,
exact effective argv, repo root, cwd, environment overlay, timeout,
stdout/stderr paths, exit code, failure phase, the claiming worker's PID,
source checkout, commit and dirty state, and effective capabilities. A
launch failure still leaves request, status, logs, and a receipt.
Manifest validation failures are written under `submission-failures/` and
returned as structured stderr.

Structured requests require the `structured-command.v1` worker
capability. A worker compares request requirements with its effective
capabilities while holding `gpu.lock` and before moving the FIFO head to
`running`. An incapable worker leaves the request untouched and does not
skip to younger compatible work. Workers support every capability their
code implements unless `GPU_GREENROOM_WORKER_CAPABILITIES` supplies a
comma-separated deployment override.

## Interactive-smoke requests

Interactive smoke requests are independent of GPU job state. The requesting
agent creates a stable UUID record with an explicit owner and monitor URL;
Greenroom owns the request and any operator response. No owner is inferred
from a route or working directory. The record is stored at
`smoke-requests/<request-id>.json` beneath the effective queue directory.

Create a request from a `gpu-greenroom.interactive-smoke.v1` JSON file, then
read it later by its same ID:

```bash
gpu-greenroom smoke-request submit /path/to/smoke-request.json
gpu-greenroom smoke-request get 9c0a03f6-b2d8-43f4-b7b7-5e848e733661
gpu-greenroom smoke-request list
```

The request file has an explicit source and availability declaration:

```json
{
  "schema": "gpu-greenroom.interactive-smoke.v1",
  "id": "9c0a03f6-b2d8-43f4-b7b7-5e848e733661",
  "kind": "interactive-smoke",
  "source": {"agent_id": "example-agent", "repo_root": "/path/to/repo"},
  "title": "Inspect the local render",
  "prompt": "Open the URL and report the visible mismatch.",
  "url": "http://127.0.0.1:8766/",
  "availability": "prepared",
  "availability_note": "The monitor is already running."
}
```

The authenticated loopback operator API lists requests at
`GET /api/smoke-requests`, returns one at `GET /api/smoke-requests/<id>`,
and records a non-empty operator response at
`POST /api/smoke-requests/<id>/response` with `{"text":"..."}`. The
request moves from `operator-needed` to `responded`; a repeated identical
response is idempotent, while a conflicting second response is rejected.
The response record binds its text to the request but labels the actor as an
`unverified-caller`; the shared bearer credential and this endpoint do not
authenticate a human identity. A stored response therefore does not by itself
prove that Noah or another named operator supplied it.
These narrow endpoints are available in admission-control mode and do not
admit or execute GPU jobs. A read-only console still rejects writes.

The optional `target` identifies the application to exercise, rather than a
coordination page. Browser targets use `{"kind":"browser","url":"http://127.0.0.1:9901/app"}`.
Terminal targets use `{"kind":"terminal"}`; once the linked job is running,
the producer publishes its observed pane and owning process through the local
CLI. Neither HTTP creation nor Focus accepts a command or a caller-selected
pane. Requests without a typed target retain a plainly labeled context link.

```bash
gpu-greenroom smoke-request configure REQUEST_ID /path/to/destination.json
gpu-greenroom smoke-request session REQUEST_ID /path/to/session.json
```

Configuration accepts `target` and `purpose` (`operator` or `diagnostic`),
preserving the original request and its digest. A session file contains
`pane_id`, `pid`, `phase` (`loading`, `operator-needed`, or `interactive`), and
`label`. Publication verifies the running job's owner, pane TTY and kernel
process-start identity. Producers republish on application phase changes.
The phase remains a producer declaration; terminal identity verification
establishes navigation, not operator participation. Focus rechecks the live
identity and uses the configured shared terminal activation command.
Set `GPU_GREENROOM_TERMINAL_NAVIGATOR` to its absolute executable path. The
command implements `focus-pane --pane-id N --expected-tty /dev/ttysNNN --json`,
returning the activated `pane_id`. This is local configuration, not an HTTP
command selection. Missing navigation fails explicitly.
The view carries a destination identity digest in addition to the immutable
request digest. Focus compares both, so a stale button cannot open a newly
published pane or process; phase-only updates keep the destination identity.
Switching to a browser target discards the previous terminal session.
Unavailable or changed identities refuse focus.

The active view excludes diagnostic, answered, failed and cancelled requests.
History retains them, including native failure phase, error and exit code.
Queued jobs are not described as interactive or as waiting for the operator.

## Registered queues and execution-start pause

The queue registry stores only one-time adapter identity: name, queue
directory, contention class, and adapter kind. Its path comes from
`--registry` or `GPU_GREENROOM_REGISTRY`, default
`~/.local/state/gpu-greenroom/queues.json`.

`queues status` reads pending, running, and paused state from each native
queue; it copies nothing into the registry. `queues pause` preflights every
selected queue and then creates each queue's native `paused` marker.
Submission stays open, running jobs finish normally, and workers cannot
move pending work to running until `queues resume` removes the markers.
Control actions write receipts under `queue-control-receipts/`. The marker
records owner, epoch, requested and effective times, queue identity, and
contention class. Resume requires the exact epoch, so a stale controller
cannot remove a newer pause.

The per-queue lock remains the only execution mutex. Aggregate control
authorizes no execution and adds no check to ordinary dispatch; the
existing coordination lock linearizes marker creation against the final
pending-to-running transition and releases before the workload runs.

## Operator console

`gpu-greenroom operator` serves a small web console on loopback. In
one-shot mode it prints a URL carrying a bearer token. With
`--local-operator` it runs at a stable URL and seats the current process
credential when the page loads, so a launchd-supervised console survives
restarts. `--admission-control` enables receipted pause and resume from the
page; `--identity-label` sets the word used for the owner column. Every
control action carries a request id and lands as a receipt under
`operator-actions/`, and an action interrupted between marker mutation and
completion is never replayed as successful.

## Retention and garbage collection

`gc` manages only direct children of the queue's own `outputs/`. Caller-owned
output directories elsewhere are recorded in receipts and never touched.
Records whose `output_dir` is relative are ignored rather than resolved
against the working directory.

**Class and owner.** An entry's class is the longest-TTL class among the
jobs that wrote into it (`output_class` on the job type, or `output_class`
in a structured command manifest or `--output-class`). If any job that wrote
into it carries no class, the entry is `unclassified` (`class_source`
`mixed` when others were classified). Owner is the job's `agent_id`. Age is
the newest job's `finished_at`; when no job record carries a numeric
`finished_at`, the top-level directory's mtime is used instead.

**TTL.** `intermediate` 30 days, `witness` 60 days, `final` 180 days. An
entry is a candidate when it is past its TTL, not pinned, and not mentioned
anywhere in a pending or running job's records. "Mentioned" means the
entry's name appears in any string value (`output_dir`, `input_path`,
`command_cwd`, `params`, `command_argv`, anything else) or in the job type
configuration that job would run under (`cmd`, `cwd`, `env`, `defaults`),
compared case-insensitively, or an absolute path in one of them resolves
into the entry; the check over-protects on purpose. References that never
spell the name (shell variables, globs, paths inside a config file the job
reads) are not seen. An entry mentioned by a registered job type that has
no queued job is reported as `job_type_refs` and held with reason `referenced_by_registered_type`: a registered job type names that directory in its config, so it is a default input or fixture, and deleting it would break the type whether or not it has run lately. The summary carries `registered_type_referenced_count` and `referenced_hold_bytes`; a stale reference is released by editing the referencing type, not by the collector. Terminal job records are read through the shared reader (`gpu_queue.records`): a record file that exists but does not parse is counted per row as `records_unreadable` and in the totals as `unreadable_terminal_records`, and the entry's age then comes from whatever did parse, or from its mtime. If any pending or running job's `request.json` is missing or
unparsable, or its `status.json` is present but unparsable, nothing can be
proven unreferenced: every row reports `active_unknown`, the candidate
list names the unreadable records, and nothing is a candidate until they
are readable.

**Graduation.** `unclassified` entries are listed with their size and not
collected in the cycle that first reports them. Every dry-run is copied to
`gc-history/<epoch>.json`; once a cycle whose own `apply_not_before` has
passed lists a name with class `unclassified` and no declared source (even
if that row was held for another reason at the time), later scans classify it `intermediate`
with `class_source` `graduated` and `reason` `graduated` when past the TTL.
An entry where some job declared a class and another did not
(`class_source` `mixed`) never graduates; it stays unclassified until the
declaration is resolved.

**Pins.** `retain <name> --owner --reason [--until]` writes
`retention/pins.json` under a file lock; a pinned entry is never a candidate
until its `until` passes or it is unpinned. Pins are the only retention
authority. An unreadable or unknown-schema pins file, or a pin entry that
is not an object, fails closed: every row reports `pins_unreadable`, nothing
is a candidate, `retain` refuses to overwrite it, and `apply` refuses. A
pin whose `until` cannot be read (neither a timestamp nor an ISO date) holds
forever rather than lapsing.

**Two phases.** `gc --dry-run` writes `gc-candidates.json` with an `epoch`,
`status` `open`, totals, every row with a `snapshot` (newest job finish,
directory mtime, job ids), and `apply_not_before` (now plus the grace
window; 72 hours, the approved window, and never less). It also writes one notice per
owner under `gc-notices/<epoch>/` naming that owner's candidates, the
deadline, and how to pin. It warns, without acting, when `outputs/` exceeds
`--warn-over-gib` (150) or free space is under `--free-floor-gib` (100).
These warnings run only in `gc --dry-run` for now; the worker-side warning
the policy describes is pending with the queue-semantics owner.

`gc --apply --epoch <epoch> --owner <who>` refuses when the epoch does not
match the current list, when that epoch was already applied, when the grace
window has not elapsed, when the list is malformed or its own deadline is
shorter than the approved window, when pins are unreadable, or when any
listed path resolves outside `outputs/`. Otherwise it walks the list and
holds any row whose entry is missing, whose job set or newest finish
changed, whose directory mtime is newer than the list, that was pinned
since, that a pending or running job now mentions, that a registered job
type now names in its config (`referenced_by_registered_type`), or whose
reference state cannot be read (`active_unknown`). For the
rest it writes `gc-receipts/<epoch>/<name>.json` (class, source, reason,
owner, size, age, job ids, snapshot, and any `artifact_manifest` and
`input_artifact` digests from those jobs' receipts), removes the directory,
then stamps `deleted_at`. A removal that fails partway leaves the receipt
marked `partial` with the error and is recorded as a `delete_failed` hold.
The run always writes `gc-receipts/<epoch>/_summary.json` and marks the
history copy `applied`; it marks the current candidate list `applied` only
if it still belongs to that epoch, so a dry-run written meanwhile is not
clobbered, and the same epoch cannot be applied twice.

## Lineage

`lineage` resolves its subject as a job id, a 64-hex sha256 digest, or a
path. A path matches a recorded artifact exactly, or a recorded output
directory by containment; a path that names an existing file is also
hashed and matched by content. When more than one job matches, the most
recently finished is primary and the result says `subject_ambiguous` with
every candidate.

Records come from `done/`, `failed/`, `cancelled/`, `running/`, and
`pending/` job dirs and from `gc-receipts/*/*.json`. Each job record
carries one `input_path` (inputs passed through argv or params are not
seen), an input digest only when the job type configured
`source_attestation`, and artifact digests only when it configured
`artifact_manifest`. The worker's `commit` and `source_root` come from the
receipt's `worker` object.

For each input, candidate producers are every job whose recorded artifact
path equals the input (`artifact-path`), whose recorded output directory
contains it (`output-dir`, longest match), or whose recorded artifact
digest equals the input's recorded digest (`sha256`). A candidate is
rejected when it has not finished (a pending or running job is not
credited until it finishes, and one still running when the consumer started
is never credited), when the queue cancelled it before it started, when a
gc receipt confirms its bytes were deleted at or before the consumer
started, when it finished after the consumer started, or when the input's
recorded digest contradicts the producer's recorded digest for that path.
Failed jobs stay eligible and are shown with their status. A job known only
from a gc receipt is indexed by the receipt's directory, which may be a
parent of its true output directory; its containment edges carry
`output-dir` like any other. Records are read through one shared reader
(`gpu_queue.records`), so lineage and the collector agree on their shape:
a job listed by several gc receipts (the collector re-lists every job of a
directory each time it collects it) takes its earliest confirmed
`deleted_at` and that epoch, and a later partial or unconfirmed receipt
never downgrades it; a record file that exists but does not parse marks
the job `record_unreadable` and it is never credited as a producer (bytes
that are not text count as torn); a job id found in two state directories
(a torn move) is read from the copy with the most record files, counting
torn files as present, then the one furthest along (done over failed over
cancelled over running over pending), and reported as `duplicate_records`;
an empty husk never wins and a torn file in the winning copy is still
reported.
When the worker moved a job into a directory that already existed, the
record sits one level down (`done/<id>/<id>/`); it is read from there and
the node is marked `nested_record`.
Without a confirmed deletion, a partial receipt outranks an unconfirmed
one and the epoch shown is the first partial receipt in time; with only
unconfirmed receipts it is the first written. Receipt files that do not
parse are named in the graph's `limits`.
Among accepted candidates the strongest basis wins (`artifact-path` over
`output-dir` over `sha256` alone), then the most recent; when more than one
is accepted the input and its edges are marked `ambiguous` and all are
shown. Relative recorded paths are shown and never matched.

A gc receipt marks its jobs `deletion` `confirmed`, `partial`, or
`unconfirmed`; `deleted` is true only when confirmed. Since the per-job
manifest change, gc receipts carry `artifact_manifest_by_job` and
`input_artifacts_by_job`, and those maps are authoritative: a job missing
from them produced nothing recorded. Older receipts shared by several jobs
attribute artifacts and inputs to the directory (`attribution`
`gc-receipt-shared`), which never enters the digest index; asking lineage
for such a digest says which receipt holds it. A job reconstructed from a
gc receipt alone contributes its digests but not artifact paths, since the
receipt records the directory, not the job's own output_dir. A job whose
record is gone entirely is
reconstructed from the gc receipt alone (`record_source` `gc-receipt`).

Output: `gpu-greenroom.lineage.v1` JSON (`subject`, `subject_matched_by`,
`subject_ambiguous`, `subject_candidates`, `nodes` with `relation` and
`depth`, `edges` with `via`, `basis`, and `ambiguous`, and `limits`), or a
text tree that prints each input with its digest or "no digest recorded",
its producer and basis, rejected candidates with reasons, and deletion
state.

## Reviewing a new job type

A route is the command that actually works on this machine, not the
upstream default that happens to launch. Before trusting a new job type,
record:

- **Known-good local runner checked:** which wrapper, README, or prior receipt
  proved this command works here.
- **Effective env/device/backend preserved:** the exact env or args for
  device, dtype, backend, and fallback knobs.
- **First receipt proves backend/device:** the stdout or `runtime_identity`
  snippet showing the effective route before a heavy run is accepted.
- **Heavy run accepted before proof:** `no` by default.

A started subprocess is not evidence until its receipt proves the route.
TRELLIS.2 on Apple Silicon is the standing example: the Mac route needs
`ATTN_BACKEND=sdpa` and `SPARSE_ATTN_BACKEND=sdpa`; a job that launches with
upstream `flash_attn` identity is a route failure, not a model failure.


## Queued external lease admission

Interactive clients can use `gpu-greenroom lease queued-claim` with the same identity flags as `lease claim` and an explicit `--lease-id`. Each call submits or reuses one `external-lease-admission` job in the ordinary execution queue. It returns JSON with `status: waiting`, the canonical `jobId`, its current one-based `position`, `ahead` job IDs, `heldBy`, and `paused`. Polling does not change submission time or queue order. Existing capability-aware workers leave this client-owned ticket at the head; the requesting client exchanges it for a lease under the execution and coordination locks when its turn arrives. The ordinary dispatch policy and pause apply. No worker upgrade is needed to leave the ticket pending; the submitting CLI needs these commands.

A successful claim returns `status: held`, `leaseId`, and `ttlSeconds`. It writes an admission-only done receipt, with `inference_completed: false`; the external lease is the subsequent execution authority. Renew and release that lease through the existing protocol. Repeating an old request can observe its active lease or terminal state, but never enqueue fresh work under the same ID. Expiry or a dead holder still means unknown ownership rather than a free GPU.

`gpu-greenroom lease withdraw-queued --lease-id <id>` removes the pending entry and records cancellation so a delayed claim cannot revive it. It can also release a just-granted reservation **only when the caller confirms its external work has not started**. Once execution starts, use normal lease release after confirming settlement. A disconnected client must withdraw its ticket; a pending ticket is not silently expired. If that client is lost, its pending job remains visible and can be cancelled through the normal queue controls. These operations never kill the external page or its server.

## External blockers and operator settlement

The monitor and `doctor --json` distinguish service health, the queue's start gate, and recorded execution blockers. An unpaused queue may still be blocked by an external lease. Their additive `execution_admission` object identifies external ownership, queue pause, running work and dispatch-policy errors; the execution flock remains authoritative. Unreadable lease state is reported as unknown, not free. Expired ownership is still blocking, including when its recorded server has exited: a browser GPU workload can outlive its web server.

The local operator console displays a blocking lease's owner, route, exact identity, renewal age and recovery limitations. For stale or ownership-unknown leases, **Review recovery** opens an explicit confirmation that the external GPU workload, including browser work, has stopped. This is operator-attested settlement, not automated quiescence detection. It sends no process signal. Normal process-tree recovery through `lease recover` retains its existing guards; missing legacy groups are not fabricated or inferred from a dead server.

The authenticated local-operator-only `POST /api/lease/recover` accepts exactly `lease_id`, `expected_record_sha256`, `expected_start_identity`, `request_id`, `quiescence_confirmed: true`, and `reason`. The request binds the displayed record bytes and recorded start identity, which may be null in a legacy record. Recovery holds the execution and coordination locks, rejects unresolved managed running records and changed lease identity, preserves a granted handoff, and retains the exact original bytes in `operator-lease-recoveries/<request_id>.json`. The prepared/completed journal supports retry of the same action after an interrupted write without releasing a replacement holder; conflicting request reuse is rejected. Completed retries return their original receipt, not a claim that the GPU is still free. Read-only monitors and non-local-operator servers cannot use this endpoint.

External integrations must bind and renew the actual GPU workload's lifetime, rather than treating a coordinator PID as proof that an independently launched consumer is stopped. Managed commands that own their browser process tree can use the existing worker lifecycle instead of an independent page lease. Operator settlement is a recovery path, not a substitute for that lifecycle integration.
