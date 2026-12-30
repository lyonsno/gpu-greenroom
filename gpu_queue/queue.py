"""Filesystem-backed GPU job queue with flock serialization."""

from __future__ import annotations

from . import admission, dispatch, performance_admission, performance_window

import ctypes
import fcntl
import hashlib
import json
import math
import os
import re
import select
import shlex
import shutil
import signal
import subprocess
import sys
import time
import tempfile
import uuid
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from .models import BumpRequest, BumpStatus, ExternalLease, JobRequest, JobState, JobStatus, LeaseStatus


STRUCTURED_COMMAND_CAPABILITY = "structured-command.v1"
DEFAULT_WORKER_CAPABILITIES = frozenset({STRUCTURED_COMMAND_CAPABILITY})
PAUSE_STATE_SCHEMA = "gpu-greenroom.pause-state.v1"
PAUSE_ACK_SCHEMA = "gpu-greenroom.pause-acknowledgement.v1"
TERMINATION_RECEIPT_SCHEMA = "gpu-greenroom.running-job-termination.v1"
PANIC_RECEIPT_SCHEMA = "gpu-greenroom.panic-receipt.v1"
HEARTBEAT_SCHEMA = "gpu-greenroom.job-heartbeat.v1"
NOW_PLAYING_SCHEMA = "gpu-greenroom.now-playing.v1"
DEFAULT_MIN_FREE_BYTES = 1024 * 1024 * 1024  # 1 GiB minimum free disk floor
METAL_GPU_TIMEOUT_PATTERNS = (
    "kIOGPUCommandBufferCallbackErrorTimeout",
    "Caused GPU Timeout Error",
    "[METAL] Command buffer execution failed",
    "MTLCommandBufferErrorTimeout",
    "IMP: GPU timeout",
)


class _DarwinProcBsdInfo(ctypes.Structure):
    _fields_ = [
        ("pbi_flags", ctypes.c_uint32),
        ("pbi_status", ctypes.c_uint32),
        ("pbi_xstatus", ctypes.c_uint32),
        ("pbi_pid", ctypes.c_uint32),
        ("pbi_ppid", ctypes.c_uint32),
        ("pbi_uid", ctypes.c_uint32),
        ("pbi_gid", ctypes.c_uint32),
        ("pbi_ruid", ctypes.c_uint32),
        ("pbi_rgid", ctypes.c_uint32),
        ("pbi_svuid", ctypes.c_uint32),
        ("pbi_svgid", ctypes.c_uint32),
        ("rfu_1", ctypes.c_uint32),
        ("pbi_comm", ctypes.c_char * 16),
        ("pbi_name", ctypes.c_char * 32),
        ("pbi_nfiles", ctypes.c_uint32),
        ("pbi_pgid", ctypes.c_uint32),
        ("pbi_pjobc", ctypes.c_uint32),
        ("e_tdev", ctypes.c_uint32),
        ("e_tpgid", ctypes.c_uint32),
        ("pbi_nice", ctypes.c_int32),
        ("pbi_start_tvsec", ctypes.c_uint64),
        ("pbi_start_tvusec", ctypes.c_uint64),
    ]


class PauseStateError(RuntimeError):
    """Pause state cannot be changed under the requested epoch."""

    def __init__(self, message: str, *, expected_epoch: str | None, observed_epoch: str | None):
        super().__init__(message)
        self.expected_epoch = expected_epoch
        self.observed_epoch = observed_epoch


def _safe_substitute(template: str, mapping: dict) -> str:
    """Replace placeholders in one pass so values containing braces stay literal."""

    def replacer(match):
        key = match.group(1)
        if key in mapping:
            return str(mapping[key])
        return match.group(0)

    return re.sub(r"\{(\w+)\}", replacer, template)


def effective_worker_capabilities() -> frozenset[str]:
    configured = os.environ.get("GPU_GREENROOM_WORKER_CAPABILITIES")
    if configured is None:
        return DEFAULT_WORKER_CAPABILITIES | {dispatch.CAPABILITY,dispatch.OVERRIDE_CAPABILITY,'structured-command.v2','checkpoint-continuation.v1',admission.CAPABILITY,performance_window.CAPABILITY,'job-cancellation.v1',dispatch.HISTORY_CAPABILITY,'runtime-hint.v1','operator-job-controls.v1','producer-owned-checkpoints.v1','prepared-checkpoint-continuation.v1','performance-admission.v1'}
    return frozenset(
        capability.strip()
        for capability in configured.split(",")
        if capability.strip()
    )


@lru_cache(maxsize=1)
def _worker_source_identity() -> dict:
    source_root = Path(__file__).resolve().parent.parent
    identity = {
        "source_root": str(source_root),
        "commit": None,
        "git_dirty": None,
    }
    try:
        identity["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=source_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        identity["git_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=source_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    return identity


def worker_identity() -> dict:
    return {
        **_worker_source_identity(),
        "pid": os.getpid(),
        "capabilities": sorted(effective_worker_capabilities()),
    }


def required_worker_capabilities(request: JobRequest) -> frozenset[str]:
    required = set(request.required_worker_capabilities)
    if request.command_argv is not None:
        required.add(STRUCTURED_COMMAND_CAPABILITY)
    if request.performance_window is not None:
        required.add(performance_window.CAPABILITY)
    return frozenset(required)


class _PanicPreflightAbortError(RuntimeError):
    """Raised when a job in preflight is aborted before workload spawn by operator panic."""


class GPUQueue:
    """Filesystem-backed job queue.

    Directory layout:
        queue_dir/
            pending/     - submitted jobs awaiting execution
            running/     - at most one job being executed
            done/        - completed jobs
            failed/      - failed jobs
            cancelled/   - cancelled jobs
    """

    VOLATILE_PREFIXES = ("/tmp", "/private/tmp", "/var/tmp")
    _cached_windowserver: tuple[int, str] | None = None

    def __init__(self, queue_dir: str | Path, *, min_free_bytes: int | None = None):
        self.queue_dir = Path(queue_dir)
        self._worker_shutdown_requested = False
        self._owned_child: subprocess.Popen | None = None
        self._owned_process_group: int | None = None
        self._heartbeat_interval_seconds: float = 2.0
        self.min_free_bytes: int = (
            DEFAULT_MIN_FREE_BYTES if min_free_bytes is None else int(min_free_bytes)
        )
        for sub in ("pending", "deferred", "running", "done", "failed", "cancelled", "outputs"):
            (self.queue_dir / sub).mkdir(parents=True, exist_ok=True)
        for sub in (
            "leases",
            "leases/receipts",
            "bumps",
            "bumps/receipts",
            "events",
            "control-receipts",
        ):
            (self.queue_dir / sub).mkdir(parents=True, exist_ok=True)

    @property
    def lock_path(self) -> Path:
        return self.queue_dir / "gpu.lock"

    @property
    def coordination_lock_path(self) -> Path:
        return self.queue_dir / "coordination.lock"

    @property
    def pause_path(self) -> Path:
        return self.queue_dir / "paused"

    @property
    def current_lease_path(self) -> Path:
        return self.queue_dir / "leases" / "current.json"

    @property
    def lease_receipts_dir(self) -> Path:
        return self.queue_dir / "leases" / "receipts"

    @property
    def bumps_dir(self) -> Path:
        return self.queue_dir / "bumps"

    @property
    def bump_receipts_dir(self) -> Path:
        return self.queue_dir / "bumps" / "receipts"

    @property
    def events_dir(self) -> Path:
        return self.queue_dir / "events"

    @property
    def control_receipts_dir(self) -> Path:
        return self.queue_dir / "control-receipts"

    @property
    def now_playing_path(self) -> Path:
        return self.queue_dir / "now-playing.json"

    @contextmanager
    def _coordination_lock(self):
        lock_fd = open(self.coordination_lock_path, "w")
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            lock_fd.close()

    def _write_text_atomic(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        tmp.write_text(text)
        os.replace(tmp, path)

    def _write_json_atomic(self, path: Path, payload: dict) -> None:
        self._write_text_atomic(path, json.dumps(payload, indent=2))

    def _write_lease_locked(self, lease: ExternalLease) -> None:
        previous = self._read_lease_locked()
        if previous is not None and previous.lease_id != lease.lease_id:
            history_path = self._lease_history_path(previous.lease_id)
            self._write_text_atomic(history_path, previous.to_json())
            self._sync_file_and_parent(history_path)
            # Persist the new history-directory entry before replacing current.
            self._sync_file_and_parent(self.current_lease_path)
        self._write_text_atomic(self.current_lease_path, lease.to_json())
        self._sync_file_and_parent(self.current_lease_path)

    def _lease_history_path(self, lease_id: str) -> Path:
        digest = hashlib.sha256(lease_id.encode()).hexdigest()
        return self.queue_dir / "leases" / "history" / f"{digest}.json"

    def _read_lease_history_locked(self, lease_id: str) -> ExternalLease | None:
        path = self._lease_history_path(lease_id)
        if not path.exists():
            return None
        lease = ExternalLease.from_json(path.read_text())
        if lease.lease_id != lease_id:
            raise ValueError("historical lease identity does not match its key")
        return lease

    @staticmethod
    def _sync_file_and_parent(path: Path) -> None:
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def _read_lease_locked(self) -> ExternalLease | None:
        if not self.current_lease_path.exists():
            return None
        return ExternalLease.from_json(self.current_lease_path.read_text())

    def _bump_path(self, bump_id: str) -> Path:
        return self.bumps_dir / f"{bump_id}.json"

    def _write_bump_locked(self, bump: BumpRequest) -> None:
        self._write_text_atomic(self._bump_path(bump.bump_id), bump.to_json())

    def _read_bump_locked(self, bump_id: str) -> BumpRequest | None:
        path = self._bump_path(bump_id)
        if not path.exists():
            return None
        return BumpRequest.from_json(path.read_text())

    def _emit_event_locked(self, kind: str, object_id: str, payload: dict) -> None:
        event = {
            "kind": kind,
            "object_id": object_id,
            "emitted_at": time.time(),
            "payload": payload,
        }
        name = f"{time.time_ns()}-{kind}-{object_id}.json"
        self._write_json_atomic(self.events_dir / name, event)

    def _write_receipt_locked(self, directory: Path, name: str, payload: dict) -> None:
        payload = {
            **payload,
            "receipt_written_at": time.time(),
        }
        self._write_json_atomic(directory / name, payload)
        if directory in (self.lease_receipts_dir, self.bump_receipts_dir):
            self._sync_file_and_parent(directory / name)

    def _pid_alive(self, pid: int | None) -> bool | None:
        if pid is None:
            return None
        try:
            os.kill(pid, 0)
            return True
        except PermissionError:
            return True
        except ProcessLookupError:
            return False

    @staticmethod
    def _process_start_identity(pid: int) -> str:
        if sys.platform == "darwin":
            info = _DarwinProcBsdInfo()
            libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
            copied = libproc.proc_pidinfo(
                pid,
                3,  # PROC_PIDTBSDINFO
                0,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if copied != ctypes.sizeof(info):
                return ""
            return (
                f"darwin-proc-bsdinfo-v1:{pid}:"
                f"{info.pbi_start_tvsec}:{info.pbi_start_tvusec}"
            )
        stat_path = Path(f"/proc/{pid}/stat")
        try:
            fields = stat_path.read_text().split()
        except OSError:
            return ""
        if len(fields) < 22:
            return ""
        return f"linux-proc-stat-v1:{pid}:{fields[21]}"

    @staticmethod
    def _process_group_alive(process_group: int | None) -> bool | None:
        if process_group is None:
            return None
        try:
            os.killpg(process_group, 0)
            return True
        except PermissionError:
            return True
        except ProcessLookupError:
            return False

    def _windowserver_start_identity(self) -> str | None:
        if sys.platform != "darwin":
            return None
        cached = type(self)._cached_windowserver
        if cached is not None:
            cached_pid, cached_ident = cached
            if self._pid_alive(cached_pid) is True:
                return cached_ident
            type(self)._cached_windowserver = None
        try:
            res = subprocess.run(
                ["pgrep", "-x", "WindowServer"],
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
            if not lines:
                return None
            ws_pid = int(lines[0])
            ident = self._process_start_identity(ws_pid)
            if not ident:
                ps_res = subprocess.run(
                    ["ps", "-o", "lstart=", "-p", str(ws_pid)],
                    capture_output=True,
                    text=True,
                    timeout=1.0,
                    check=False,
                )
                lstart = ps_res.stdout.strip()
                if lstart:
                    ident = f"darwin-windowserver-ps-v1:{ws_pid}:{lstart}"
            if ident:
                type(self)._cached_windowserver = (ws_pid, ident)
                return ident
            return None
        except (OSError, subprocess.SubprocessError, ValueError):
            return None

    def _write_job_heartbeat(
        self,
        job_dir: Path,
        state: JobState,
        *,
        ws_at_launch: str | None = None,
    ) -> None:
        now = time.time()
        state.last_observed_alive_at = now
        payload = {
            "schema": HEARTBEAT_SCHEMA,
            "job_id": state.job_id,
            "started_at": state.started_at,
            "last_observed_alive_at": now,
            "windowserver_start_identity_at_launch": ws_at_launch,
            "windowserver_start_identity_last": ws_at_launch,
        }
        try:
            self._write_json_atomic(job_dir / "heartbeat.json", payload)
        except OSError:
            pass

    def _update_job_heartbeat(self, job_dir: Path, state: JobState) -> None:
        hb_path = job_dir / "heartbeat.json"
        now = time.time()
        state.last_observed_alive_at = now
        try:
            existing = json.loads(hb_path.read_text()) if hb_path.exists() else {}
        except (OSError, ValueError):
            existing = {}
        ws_launch = existing.get("windowserver_start_identity_at_launch")
        ws_current = self._windowserver_start_identity()
        payload = {
            "schema": HEARTBEAT_SCHEMA,
            "job_id": state.job_id,
            "started_at": state.started_at,
            "last_observed_alive_at": now,
            "windowserver_start_identity_at_launch": ws_launch,
            "windowserver_start_identity_last": ws_current
            or existing.get("windowserver_start_identity_last", ws_launch),
        }
        try:
            self._write_json_atomic(hb_path, payload)
        except OSError:
            pass

    def _write_now_playing(self, payload: dict) -> None:
        try:
            self._write_json_atomic(
                self.now_playing_path,
                {"schema": NOW_PLAYING_SCHEMA, **payload, "updated_at": time.time()},
            )
        except OSError:
            pass

    def _clear_now_playing_if_matching(
        self,
        job_id: str,
        *,
        last_status: str,
        last_failure_phase: str | None = None,
        finished_at: float | None = None,
    ) -> None:
        try:
            if not self.now_playing_path.is_file():
                return
            current = json.loads(self.now_playing_path.read_text())
        except (OSError, ValueError):
            return
        if not isinstance(current, dict) or not current.get("active"):
            return
        if current.get("job_id") not in (None, job_id):
            return
        self._write_now_playing(
            {
                "active": False,
                "ownership_unresolved": False,
                "last_job_id": job_id,
                "last_status": last_status,
                "last_failure_phase": last_failure_phase,
                "finished_at": finished_at if finished_at is not None else time.time(),
            }
        )

    @staticmethod
    def _read_control_termination(job_dir: Path) -> dict | None:
        path = job_dir / "control-termination.json"
        try:
            if not path.is_file():
                return None
            record = json.loads(path.read_text())
            return record if isinstance(record, dict) else None
        except (OSError, ValueError):
            return None

    @staticmethod
    def _detect_metal_gpu_timeout(
        stderr_path: Path, stdout_path: Path | None = None
    ) -> str | None:
        paths = [stderr_path]
        if stdout_path is not None:
            paths.append(stdout_path)
        needles = tuple(pattern.encode('utf-8') for pattern in METAL_GPU_TIMEOUT_PATTERNS)
        overlap = max(map(len, needles)) - 1
        for path in paths:
            try:
                if not path.is_file():
                    continue
                with path.open("rb") as stream:
                    carry = b''
                    while chunk := stream.read(65536):
                        window = carry + chunk
                        for needle in needles:
                            position = window.find(needle)
                            if position >= 0:
                                # Bound only the diagnostic excerpt, never the scan horizon.
                                return window[max(0, position - 80):position + len(needle) + 80].decode(
                                    'utf-8', errors='replace'
                                ).strip()
                        carry = window[-overlap:]
            except OSError:
                continue
        return None

    @classmethod
    def _quiesce_owned_child(
        cls,
        proc: subprocess.Popen | None,
        process_group: int | None = None,
    ) -> bool:
        if process_group is None and proc is not None:
            try:
                process_group = os.getpgid(proc.pid)
            except ProcessLookupError:
                process_group = None
        if process_group is None:
            if proc is not None and proc.poll() is None:
                proc.wait()
            return True
        if cls._process_group_alive(process_group) is False:
            if proc is not None and proc.poll() is None:
                proc.wait()
            return True
        try:
            os.killpg(process_group, signal.SIGTERM)
        except PermissionError:
            return False
        except ProcessLookupError:
            if proc is not None and proc.poll() is None:
                proc.wait()
            return True

        term_deadline = time.monotonic() + 5
        while time.monotonic() < term_deadline:
            if proc is not None:
                proc.poll()
            if cls._process_group_alive(process_group) is False:
                if proc is not None and proc.poll() is None:
                    proc.wait()
                return True
            time.sleep(0.05)

        try:
            os.killpg(process_group, signal.SIGKILL)
        except (PermissionError, ProcessLookupError):
            if proc is not None:
                proc.poll()
            if cls._process_group_alive(process_group):
                return False
            if proc is not None and proc.poll() is None:
                proc.wait()
            return True
        kill_deadline = time.monotonic() + 5
        while time.monotonic() < kill_deadline:
            if proc is not None:
                proc.poll()
            if cls._process_group_alive(process_group) is False:
                if proc is not None and proc.poll() is None:
                    proc.wait()
                return True
            time.sleep(0.05)

        if proc is not None and proc.poll() is None:
            try:
                proc.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                pass
        return cls._process_group_alive(process_group) is False

    def request_worker_shutdown(self) -> None:
        """Stop admission and ask the currently owned child group to quiesce."""
        self._worker_shutdown_requested = True
        proc = self._owned_child
        if proc is None or proc.poll() is not None:
            return
        try:
            process_group = self._owned_process_group or os.getpgid(proc.pid)
            os.killpg(process_group, signal.SIGTERM)
        except ProcessLookupError:
            return
        # Interrupt proc.wait(); run_one owns the bounded TERM/KILL cleanup and
        # durable failure transition before it releases the execution lock.
        raise KeyboardInterrupt

    @property
    def worker_shutdown_requested(self) -> bool:
        return self._worker_shutdown_requested

    def terminate_running(
        self,
        job_id: str,
        *,
        requested_by: str,
        reason: str,
        signal_number: int = signal.SIGTERM,
        action: str = "terminate_running",
        wait_for_quiescence: bool = False,
        quiesce_timeout_seconds: float = 1.5,
    ) -> dict:
        """Pause dispatch and signal one exactly identified running child group."""
        if signal_number not in (signal.SIGTERM, signal.SIGKILL):
            raise ValueError("running job control accepts only SIGTERM or SIGKILL")
        if not requested_by.strip() or not reason.strip():
            raise ValueError("requested_by and reason are required")

        pause_ack = self.pause(
            owner=requested_by,
            contention_class=(
                "panic" if action == "panic" else "operator-running-job-termination"
            ),
        )
        with self._coordination_lock():
            job_dir = self.queue_dir / "running" / job_id
            status_path = job_dir / "status.json"
            if not status_path.is_file():
                raise RuntimeError(f"running job {job_id} not found")
            state = JobState.from_json(status_path.read_text())
            if state.status != JobStatus.RUNNING:
                raise RuntimeError(f"job {job_id} is not running")
            if not all((
                state.child_pid,
                state.child_process_group,
                state.child_start_identity,
            )):
                raise RuntimeError(
                    f"running job {job_id} has no exact child identity; refusing to signal worker"
                )

            observed_start = self._process_start_identity(state.child_pid)
            if observed_start != state.child_start_identity:
                raise RuntimeError(
                    f"running job {job_id} child identity changed or vanished"
                )
            try:
                observed_group = os.getpgid(state.child_pid)
            except ProcessLookupError as exc:
                raise RuntimeError(
                    f"running job {job_id} child vanished before signal"
                ) from exc
            if observed_group != state.child_process_group:
                raise RuntimeError(
                    f"running job {job_id} process group changed; refusing signal"
                )

            receipt_path = self.control_receipts_dir / (
                f"{time.time_ns()}-{job_id}-signal-{signal_number}.json"
            )
            now_ts = time.time()
            receipt = {
                "schema": TERMINATION_RECEIPT_SCHEMA,
                "action": action,
                "status": "signal_pending",
                "job_id": job_id,
                "requested_by": requested_by,
                "reason": reason,
                "signal": signal_number,
                "child_pid": state.child_pid,
                "child_process_group": state.child_process_group,
                "child_start_identity": state.child_start_identity,
                "effective_route": state.effective_route,
                "pause_epoch": pause_ack.get("epoch"),
                "requested_at": now_ts,
                "receipt_path": str(receipt_path),
            }
            self._write_json_atomic(
                job_dir / "control-termination.json",
                {
                    "schema": TERMINATION_RECEIPT_SCHEMA,
                    "action": action,
                    "job_id": job_id,
                    "requested_by": requested_by,
                    "reason": reason,
                    "signal": signal_number,
                    "requested_at": now_ts,
                    "receipt_path": str(receipt_path),
                },
            )
            self._write_json_atomic(receipt_path, receipt)
            try:
                os.killpg(state.child_process_group, signal_number)
            except OSError as exc:
                receipt["status"] = "signal_failed"
                receipt["error"] = str(exc)
                self._write_json_atomic(receipt_path, receipt)
                raise
            receipt["status"] = "signal_delivered"
            receipt["delivered_at"] = time.time()
            self._write_json_atomic(receipt_path, receipt)
            target_pgid = state.child_process_group

        if wait_for_quiescence:
            deadline = time.monotonic() + max(0.05, quiesce_timeout_seconds)
            quiesced = False
            while time.monotonic() < deadline:
                if self._process_group_alive(target_pgid) is False:
                    quiesced = True
                    break
                time.sleep(0.02)
            if not quiesced:
                quiesced = self._process_group_alive(target_pgid) is False
            receipt["quiesced"] = quiesced
            receipt["quiesced_at"] = time.time() if quiesced else None
            self._write_json_atomic(receipt_path, receipt)
        return receipt

    def panic(
        self,
        *,
        owner: str = "operator-panic",
        reason: str = "Emergency GPU panic stop",
        kill_unmanaged_webgpu: bool = False,
    ) -> dict:
        """One-command emergency stop: atomically pause the queue and SIGKILL any running child group."""
        if not owner.strip() or not reason.strip():
            raise ValueError("owner and reason are required for panic")
        with self._coordination_lock():
            pause_ack = self._pause_locked(
                owner=owner,
                contention_class="panic",
                escalate=True,
            )
            retired = self._retire_paused_starts_locked()
            running_dir = self.queue_dir / "running"
            running_job_names: list[str] = []
            if running_dir.is_dir():
                for job_dir in sorted(running_dir.iterdir()):
                    if not job_dir.is_dir():
                        continue
                    running_job_names.append(job_dir.name)
                    try:
                        self._write_json_atomic(
                            job_dir / "control-termination.json",
                            {
                                "schema": TERMINATION_RECEIPT_SCHEMA,
                                "action": "panic",
                                "job_id": job_dir.name,
                                "requested_by": owner,
                                "reason": reason,
                                "signal": int(signal.SIGKILL),
                                "requested_at": time.time(),
                            },
                        )
                    except OSError:
                        pass

        terminated_jobs: list[dict] = []
        skipped_jobs: list[dict] = []
        for job_name in running_job_names:
            try:
                term_receipt = self.terminate_running(
                    job_name,
                    requested_by=owner,
                    reason=reason,
                    signal_number=signal.SIGKILL,
                    action="panic",
                    wait_for_quiescence=True,
                )
                terminated_jobs.append(term_receipt)
            except Exception as exc:
                skipped_jobs.append(
                    {
                        "job_id": job_name,
                        "status": "preflight_abort_marked",
                        "reason": str(exc),
                    }
                )

        killed_unmanaged_webgpu: list[dict] = []
        if kill_unmanaged_webgpu:
            try:
                res = subprocess.run(
                    ["ps", "-ax", "-o", "pid=,pgid=,command="],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                seen_pgids: set[int] = set()
                for line in res.stdout.splitlines():
                    parts = line.strip().split(None, 2)
                    if len(parts) < 3:
                        continue
                    pid_s, pgid_s, cmd_s = parts
                    if (
                        "--enable-unsafe-webgpu" in cmd_s
                        and ("--headless" in cmd_s or "chrome-headless-shell" in cmd_s)
                    ):
                        try:
                            pgid = int(pgid_s)
                            pid = int(pid_s)
                        except ValueError:
                            continue
                        if pgid <= 1 or pgid == os.getpgid(0) or pgid in seen_pgids:
                            continue
                        seen_pgids.add(pgid)
                        try:
                            os.killpg(pgid, signal.SIGKILL)
                            killed_unmanaged_webgpu.append(
                                {"pid": pid, "process_group": pgid, "status": "sigkill_sent"}
                            )
                        except OSError as exc:
                            killed_unmanaged_webgpu.append(
                                {"pid": pid, "process_group": pgid, "status": "failed", "error": str(exc)}
                            )
            except (OSError, subprocess.SubprocessError):
                pass

        receipt_path = self.control_receipts_dir / f"{time.time_ns()}-panic.json"
        report = {
            "schema": PANIC_RECEIPT_SCHEMA,
            "action": "panic",
            "owner": pause_ack.get("owner") or owner,
            "reason": reason,
            "paused": True,
            "pause_epoch": pause_ack.get("epoch"),
            "pause_acknowledgement": pause_ack,
            "terminated_jobs": terminated_jobs,
            "skipped_jobs": skipped_jobs,
            "killed_unmanaged_webgpu": killed_unmanaged_webgpu,
            "effective_queue_dir": str(self.queue_dir.resolve()),
            "receipt_path": str(receipt_path),
            "triggered_at": time.time(),
        }
        self._write_json_atomic(receipt_path, report)
        self._notify_withdrawn_starts(retired)
        return report

    def request_cancel(self, **kwargs) -> dict:
        from .cancellation import request
        return request(self, **kwargs)

    def operator_job_action(self, **kwargs):
        from .job_controls import perform
        return perform(self, **kwargs)

    def _mark_lease_unknown_locked(self, lease: ExternalLease, reason: str) -> ExternalLease:
        if lease.lifecycle_state == LeaseStatus.OWNERSHIP_UNKNOWN:
            return lease
        lease.lifecycle_state = LeaseStatus.OWNERSHIP_UNKNOWN
        lease.unknown_at = time.time()
        lease.unknown_reason = reason
        self._write_lease_locked(lease)
        self._write_receipt_locked(
            self.lease_receipts_dir,
            f"{lease.lease_id}-ownership-unknown.json",
            {
                "transition": "ownership_unknown",
                "lease_id": lease.lease_id,
                "reason": reason,
                "owner": lease.owner,
                "effective_route": lease.effective_route,
            },
        )
        self._emit_event_locked("lease_ownership_unknown", lease.lease_id, {"reason": reason})
        return lease

    def _refresh_lease_observation_locked(self) -> ExternalLease | None:
        from .lease_controls import decode_record
        try:
            raw = self.current_lease_path.read_bytes()
        except FileNotFoundError:
            return None
        _, lease = decode_record(raw)
        if lease.lifecycle_state in (LeaseStatus.RELEASED, LeaseStatus.OWNERSHIP_UNKNOWN):
            return lease
        if lease.ttl_seconds is not None and time.time() - lease.renewed_at > lease.ttl_seconds:
            return self._mark_lease_unknown_locked(lease, "ttl_expired")
        if not lease.process_start_identity or not lease.pid or lease.pid < 1:
            return self._mark_lease_unknown_locked(lease, "holder_identity_unbound")
        if lease.lifecycle_state == LeaseStatus.ACTIVE:
            if self._pid_alive(lease.pid) is False:
                return self._mark_lease_unknown_locked(lease, "holder_pid_dead_without_release")
            try:
                observed = self._capture_lease_start_identity(lease.pid, lease.process_group)
            except ValueError:
                observed = None
            if observed != lease.process_start_identity:
                return self._mark_lease_unknown_locked(lease, "holder_identity_changed_or_unverifiable")
        return lease

    def _capture_lease_start_identity(self, pid: int | None, process_group: int | None) -> str:
        if type(pid) is not int or pid < 1:
            raise ValueError("lease identity requires a positive holder PID")
        if process_group is not None and (type(process_group) is not int or process_group < 1):
            raise ValueError("lease identity requires a positive process group")
        before = self._process_start_identity(pid)
        try:
            observed_group = os.getpgid(pid)
        except OSError as exc:
            raise ValueError("lease process identity is not observable") from exc
        if (not before or self._process_start_identity(pid) != before
                or (process_group is not None and process_group != observed_group)):
            raise ValueError("lease process identity changed or group does not match")
        return before

    @staticmethod
    def _validate_lease_ttl(ttl_seconds: float) -> None:
        if type(ttl_seconds) not in (int, float) or not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("lease TTL must be positive and finite")

    def _assert_new_lease_id_locked(self, lease_id: str) -> None:
        current = self._read_lease_locked()
        if ((current is not None and current.lease_id == lease_id)
                or self._lease_history_path(lease_id).exists()
                or self._lease_id_has_receipt_locked(lease_id)):
            raise ValueError("lease ids must be unique; cannot reuse an earlier claim")

    def _lease_id_has_receipt_locked(self, lease_id: str) -> bool:
        return any((self.lease_receipts_dir / f"{lease_id}-{transition}.json").exists()
                   for transition in ("claim", "release", "recovery", "handoff-claim"))

    def _external_execution_blocked(self) -> bool:
        with self._coordination_lock():
            return self._external_execution_blocked_locked()

    def _external_execution_blocked_locked(self) -> bool:
        from .lease_controls import LeaseRecordError
        try:
            lease = self._refresh_lease_observation_locked()
        except (OSError, LeaseRecordError):
            return True
        return lease is not None and lease.lifecycle_state != LeaseStatus.RELEASED

    def _read_pause_state_locked(self) -> dict | None:
        if not self.pause_path.exists():
            return None
        text = self.pause_path.read_text().strip()
        if not text:
            return {
                "schema": "gpu-greenroom.pause-state.legacy-marker",
                "status": "effective",
                "owner": None,
                "epoch": None,
                "contention_class": None,
                "queue_dir": str(self.queue_dir.resolve()),
                "requested_at": None,
                "effective_at": None,
            }
        payload = json.loads(text)
        if payload.get("schema") != PAUSE_STATE_SCHEMA:
            raise ValueError(f"unsupported pause state schema: {payload.get('schema')!r}")
        return payload

    def pause_state(self) -> dict | None:
        """Return durable effective pause identity, including legacy markers."""
        with self._coordination_lock():
            return self._read_pause_state_locked()

    def _pause_locked(
        self,
        *,
        owner: str = "local",
        epoch: str | None = None,
        contention_class: str | None = None,
        requested_at: float | None = None,
        escalate: bool = False,
    ) -> dict:
        explicit_epoch = epoch is not None
        requested_at = time.time() if requested_at is None else requested_at
        existing = self._read_pause_state_locked()
        if existing is not None:
            observed_epoch = existing.get("epoch")
            if explicit_epoch and observed_epoch != epoch:
                raise PauseStateError(
                    f"queue is already paused under epoch {observed_epoch!r}",
                    expected_epoch=epoch,
                    observed_epoch=observed_epoch,
                )
            if escalate:
                now_ts = time.time()
                escalated_epoch = observed_epoch or uuid.uuid4().hex
                state = {
                    **existing,
                    "schema": PAUSE_STATE_SCHEMA,
                    "status": "effective",
                    "owner": owner,
                    "epoch": escalated_epoch,
                    "contention_class": contention_class or existing.get("contention_class"),
                    "queue_dir": str(self.queue_dir.resolve()),
                    "requested_at": existing.get("requested_at") or requested_at,
                    "effective_at": existing.get("effective_at") or now_ts,
                    "escalated_at": now_ts,
                    "previous_owner": existing.get("owner"),
                    "previous_contention_class": existing.get("contention_class"),
                }
                self._write_json_atomic(self.pause_path, state)
                self._emit_event_locked(
                    "queue_paused",
                    state["epoch"],
                    {
                        "owner": state["owner"],
                        "epoch": state["epoch"],
                        "contention_class": state.get("contention_class"),
                        "escalated": True,
                    },
                )
                return {
                    "schema": PAUSE_ACK_SCHEMA,
                    "action": "pause",
                    "owner": state["owner"],
                    "epoch": state["epoch"],
                    "queue_dir": state["queue_dir"],
                    "acknowledged_at": now_ts,
                    "effective_paused": True,
                    "idempotent": False,
                    "escalated": True,
                    "pause_state": state,
                }
            return {
                "schema": PAUSE_ACK_SCHEMA,
                "action": "pause",
                "owner": existing.get("owner"),
                "epoch": observed_epoch,
                "queue_dir": str(self.queue_dir.resolve()),
                "acknowledged_at": time.time(),
                "effective_paused": True,
                "idempotent": True,
                "pause_state": existing,
            }

        effective_at = time.time()
        state = {
            "schema": PAUSE_STATE_SCHEMA,
            "status": "effective",
            "owner": owner,
            "epoch": epoch or uuid.uuid4().hex,
            "contention_class": contention_class,
            "queue_dir": str(self.queue_dir.resolve()),
            "requested_at": requested_at,
            "effective_at": effective_at,
        }
        self._write_json_atomic(self.pause_path, state)
        self._emit_event_locked(
            "queue_paused",
            state["epoch"],
            {
                "owner": state["owner"],
                "epoch": state["epoch"],
                "contention_class": state.get("contention_class"),
                "escalated": False,
            },
        )
        return {
            "schema": PAUSE_ACK_SCHEMA,
            "action": "pause",
            "owner": state["owner"],
            "epoch": state["epoch"],
            "queue_dir": state["queue_dir"],
            "acknowledged_at": effective_at,
            "effective_paused": True,
            "idempotent": False,
            "pause_state": state,
        }

    @contextmanager
    def _withdrawals_after_unlock(self):
        retired = []
        try:
            yield retired
        finally:
            self._notify_withdrawn_starts(retired)

    @contextmanager
    def _performance_control(self, *, job_id=None):
        with self._withdrawals_after_unlock() as retired, self._coordination_lock():
            starts = list(performance_admission.starts_locked(self.queue_dir, job_id=job_id))
            try:
                yield
            finally:
                if starts:
                    retired.extend(performance_admission.retire_displaced_locked(self.queue_dir, starts))

    def _retire_paused_starts_locked(self):
        retired = []
        try:
            retired.extend(performance_admission.retire_starts_locked(self.queue_dir))
        except (ValueError, OSError) as error:
            # Pause and panic must remain effective. Resume retries before
            # removing the marker and cannot reuse an unretired answer.
            print(f'Performance confirmation withdrawal failed: {error}', file=sys.stderr)
        return retired

    def _notify_withdrawn_starts(self, retired):
        if not retired:
            return
        try:
            self._send_withdrawal([item for item, _ in retired])
        finally:
            for _, fence in retired:
                fence.close()

    def _send_withdrawal(self, retired):
        ids = ', '.join(item['job_id'] for item in retired)
        report = {'action': 'pause-withdrawal', 'attempts': retired, 'requested_at': time.time(),
                  'human_observation': 'unverified'}
        try:
            performance_window.native_notice(
                'Greenroom: measurement not started',
                f'{ids} did not start. You no longer need to keep the machine quiet for this work. '
                'Any retry will need a new confirmation.', 2)
            report['status'] = 'submitted'
        except Exception as error:
            report.update(status='failed', error=str(error))
        try:
            self._write_json_atomic(self.control_receipts_dir / f'{time.time_ns()}-pause-withdrawal.json', report)
        except OSError as error:
            print(f'Performance withdrawal receipt failed: {error}', file=sys.stderr)

    def pause(
        self,
        *,
        owner: str = "local",
        epoch: str | None = None,
        contention_class: str | None = None,
        requested_at: float | None = None,
    ) -> dict:
        """Linearize queued-to-running pause and return the native acknowledgement."""
        with self._coordination_lock():
            ack = self._pause_locked(
                owner=owner,
                epoch=epoch,
                contention_class=contention_class,
                requested_at=requested_at,
            )
            retired = self._retire_paused_starts_locked()
        self._notify_withdrawn_starts(retired)
        return ack

    def _resume_target_locked(self, epoch, expected_pause):
        """Compare the observed hold at release, not just its escalation-stable epoch."""
        existing = self._read_pause_state_locked()
        observed_epoch = (existing or {}).get('epoch')
        if expected_pause is None and (existing or {}).get('contention_class') == 'panic':
            raise PauseStateError(
                "panic requires explicit release in the monitor or resume --expected-pause with the observed record",
                expected_epoch=epoch, observed_epoch=observed_epoch,
            )
        if expected_pause is not None and existing != expected_pause:
            raise PauseStateError(
                "pause record changed; refresh before resuming",
                expected_epoch=epoch, observed_epoch=observed_epoch,
            )
        if existing is not None and epoch is not None and observed_epoch != epoch:
            raise PauseStateError(
                f"pause epoch mismatch: requested {epoch!r}, observed {observed_epoch!r}",
                expected_epoch=epoch, observed_epoch=observed_epoch,
            )
        return existing

    def resume(
        self,
        *,
        owner: str = "local",
        epoch: str | None = None,
        expected_pause: dict | None = None,
    ) -> dict:
        """Release a pause, optionally matching the exact hold acquired by automation."""
        with self._withdrawals_after_unlock() as retired, self._coordination_lock():
            existing = self._resume_target_locked(epoch, expected_pause)
            if existing is None:
                return {
                    "schema": PAUSE_ACK_SCHEMA,
                    "action": "resume",
                    "owner": owner,
                    "epoch": epoch,
                    "queue_dir": str(self.queue_dir.resolve()),
                    "acknowledged_at": time.time(),
                    "effective_paused": False,
                    "idempotent": True,
                    "paused_seconds": 0.0,
                    "previous_pause": None,
                }
            observed_epoch = existing.get("epoch")
            ack_at = time.time()
            started_pause_at = existing.get("effective_at") or existing.get("requested_at")
            paused_seconds = (
                round(max(0.0, ack_at - float(started_pause_at)), 4)
                if isinstance(started_pause_at, (int, float))
                else None
            )
            retired.extend(performance_admission.retire_starts_locked(self.queue_dir))
            self.pause_path.unlink()
            self._emit_event_locked(
                "queue_resumed",
                observed_epoch or "legacy",
                {
                    "owner": owner,
                    "epoch": observed_epoch,
                    "paused_seconds": paused_seconds,
                    "previous_owner": existing.get("owner"),
                    "previous_contention_class": existing.get("contention_class"),
                },
            )
            ack = {
                "schema": PAUSE_ACK_SCHEMA,
                "action": "resume",
                "owner": owner,
                "epoch": observed_epoch,
                "queue_dir": str(self.queue_dir.resolve()),
                "acknowledged_at": ack_at,
                "effective_paused": False,
                "idempotent": False,
                "paused_seconds": paused_seconds,
                "previous_pause": existing,
            }
        return ack

    def is_paused(self) -> bool:
        return self.pause_path.exists()

    def _try_execution_lock(self):
        lock_fd = open(self.lock_path, "w")
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return lock_fd
        except BlockingIOError:
            lock_fd.close()
            return None

    def lease_status(self) -> ExternalLease | None:
        """Return the current external lease, refreshing stale observations first."""
        with self._coordination_lock():
            return self._refresh_lease_observation_locked()

    def claim_lease(
        self,
        *,
        owner: str,
        agent_id: str,
        repo_root: str,
        effective_route: str,
        backend: str,
        device: str,
        profile: str,
        supports_checkpoints: bool,
        interruptible: bool,
        lease_id: str | None = None,
        pid: int | None = None,
        process_group: int | None = None,
        ttl_seconds: float = 300.0,
        handoff_bump_id: str | None = None,
        raise_on_blocked: bool = True,
    ) -> ExternalLease | None:
        """Claim a cooperative external GPU lease.

        The claim briefly acquires gpu.lock to prove no Greenroom worker owns
        the execution mutex at the claim boundary. The lease then blocks worker
        dispatch until it is released or deliberately handed off.
        """
        lock_fd = self._try_execution_lock()
        if lock_fd is None:
            if raise_on_blocked:
                raise RuntimeError("gpu.lock is held; cannot claim external lease")
            return None
        retired = []
        try:
            with self._coordination_lock():
                # Normal starts-only pauses permit direct use. An installer
                # must let the worker take gpu.lock for startup recovery
                # without admitting a lease before the coordinated resume.
                hold = (self._read_pause_state_locked() or {}).get("contention_class")
                if hold in ("dispatch-maintenance", "panic"):
                    if raise_on_blocked:
                        reason = "panic" if hold == "panic" else "dispatch maintenance"
                        raise RuntimeError(f"{reason} blocks external lease claim")
                    return None
                if any((self.queue_dir / "running").iterdir()):
                    if raise_on_blocked:
                        raise RuntimeError(
                            "unresolved running workload blocks external lease claim"
                        )
                    return None
                retired.extend(performance_admission.retire_unavailable_locked(self.queue_dir))
                if (performance_admission.withdrawing(self.queue_dir)
                        or any(performance_admission.starts_locked(self.queue_dir))):
                    if raise_on_blocked:
                        raise RuntimeError('confirmed measurement has priority over external lease')
                    return None
                current = self._refresh_lease_observation_locked()
                replacing_handoff = False
                if current is not None and current.lifecycle_state != LeaseStatus.RELEASED:
                    replacing_handoff = (
                        current.lifecycle_state == LeaseStatus.HANDOFF
                        and handoff_bump_id is not None
                        and current.handoff_bump_id == handoff_bump_id
                    )
                    bump = self._read_bump_locked(handoff_bump_id) if replacing_handoff else None
                    claimant_matches_bump = (
                        bump is not None
                        and bump.status == BumpStatus.GRANTED
                        and owner == bump.requester
                        and agent_id == bump.agent_id
                        and repo_root == bump.repo_root
                        and effective_route == bump.intended_route
                    )
                    if not replacing_handoff or not claimant_matches_bump:
                        if raise_on_blocked:
                            raise RuntimeError("external lease already blocks Greenroom execution")
                        return None

                start_identity = self._capture_lease_start_identity(pid, process_group)
                self._validate_lease_ttl(ttl_seconds)
                if lease_id is not None:
                    self._assert_new_lease_id_locked(lease_id)
                now = time.time()
                lease = ExternalLease(
                    lease_id=lease_id or uuid.uuid4().hex[:12],
                    owner=owner,
                    agent_id=agent_id,
                    repo_root=repo_root,
                    pid=pid,
                    process_group=process_group,
                    process_start_identity=start_identity,
                    effective_route=effective_route,
                    backend=backend,
                    device=device,
                    profile=profile,
                    supports_checkpoints=supports_checkpoints,
                    interruptible=interruptible,
                    claimed_at=now,
                    renewed_at=now,
                    ttl_seconds=ttl_seconds,
                    handoff_bump_id=handoff_bump_id,
                )
                self._write_lease_locked(lease)
                self._write_receipt_locked(
                    self.lease_receipts_dir,
                    f"{lease.lease_id}-claim.json",
                    {
                        "transition": "claim",
                        "lease_id": lease.lease_id,
                        "owner": owner,
                        "agent_id": agent_id,
                        "repo_root": repo_root,
                        "pid": pid,
                        "process_group": process_group,
                        "process_start_identity": start_identity,
                        "effective_route": effective_route,
                        "backend": backend,
                        "device": device,
                        "profile": profile,
                        "supports_checkpoints": supports_checkpoints,
                        "interruptible": interruptible,
                        "handoff_bump_id": handoff_bump_id,
                    },
                )
                if replacing_handoff and current is not None:
                    self._write_receipt_locked(
                        self.lease_receipts_dir,
                        f"{current.lease_id}-handoff-claim.json",
                        {
                            "transition": "handoff_claimed",
                            "lease_id": current.lease_id,
                            "handoff_bump_id": handoff_bump_id,
                            "claimed_by_lease_id": lease.lease_id,
                            "claimed_by_owner": lease.owner,
                        },
                    )
                self._emit_event_locked("lease_claim", lease.lease_id, {"owner": owner, "handoff_bump_id": handoff_bump_id})
                return lease
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            lock_fd.close()
            self._notify_withdrawn_starts(retired)

    def renew_lease(
        self,
        lease_id: str,
        *,
        interruptible: bool | None = None,
        ttl_seconds: float | None = None,
        lifecycle_state: LeaseStatus | str | None = None,
    ) -> ExternalLease:
        """Renew an existing lease without changing its route identity."""
        with self._coordination_lock():
            lease = self._refresh_lease_observation_locked()
            if lease is None or lease.lease_id != lease_id:
                raise KeyError(f"lease {lease_id} not found")
            if lease.lifecycle_state == LeaseStatus.RELEASED:
                raise RuntimeError(f"lease {lease_id} is released")
            if lease.lifecycle_state == LeaseStatus.OWNERSHIP_UNKNOWN:
                raise RuntimeError(f"lease {lease_id} requires explicit recovery")
            if lifecycle_state is not None:
                requested = LeaseStatus(lifecycle_state)
                if requested == LeaseStatus.OWNERSHIP_UNKNOWN:
                    return self._mark_lease_unknown_locked(lease, "holder_reported_unknown")
                if requested != lease.lifecycle_state:
                    raise ValueError("renew cannot change lease lifecycle; use release or bump grant")
            if ttl_seconds is not None:
                self._validate_lease_ttl(ttl_seconds)
            lease.renewed_at = time.time()
            if interruptible is not None:
                lease.interruptible = interruptible
            if ttl_seconds is not None:
                lease.ttl_seconds = ttl_seconds
            self._write_lease_locked(lease)
            self._write_receipt_locked(
                self.lease_receipts_dir,
                f"{lease.lease_id}-renew.json",
                {
                    "transition": "renew",
                    "lease_id": lease.lease_id,
                    "interruptible": lease.interruptible,
                    "ttl_seconds": lease.ttl_seconds,
                    "lifecycle_state": lease.lifecycle_state.value,
                },
            )
            self._emit_event_locked("lease_renew", lease.lease_id, {"lifecycle_state": lease.lifecycle_state.value})
            return lease

    def release_lease(self, lease_id: str, *, released_by: str, reason: str) -> ExternalLease:
        """Release a lease or move it into handoff when a checkpoint grant is waiting."""
        with self._coordination_lock():
            lease = self._refresh_lease_observation_locked()
            if lease is None or lease.lease_id != lease_id:
                raise KeyError(f"lease {lease_id} not found")
            if lease.lifecycle_state == LeaseStatus.OWNERSHIP_UNKNOWN:
                raise RuntimeError(f"lease {lease_id} requires explicit recovery")
            if lease.released_at is not None:
                return lease

            waiting_bump = None
            sticky_handoff_bump = self._granted_lease_handoff_locked(lease)
            for bump in self.list_bumps_locked():
                if (sticky_handoff_bump is None and bump.holder_lease_id == lease_id
                        and bump.status == BumpStatus.GRANT_PENDING_CHECKPOINT):
                    waiting_bump = bump
                    break

            lease.released_at = time.time()
            lease.released_by = released_by
            lease.release_reason = reason
            if waiting_bump is not None:
                lease.lifecycle_state = LeaseStatus.HANDOFF
                lease.handoff_bump_id = waiting_bump.bump_id
                waiting_bump.status = BumpStatus.GRANTED
                waiting_bump.updated_at = time.time()
                waiting_bump.granted_at = waiting_bump.granted_at or time.time()
                waiting_bump.quiescence_confirmed = True
                self._write_bump_locked(waiting_bump)
                self._write_receipt_locked(
                    self.bump_receipts_dir,
                    f"{waiting_bump.bump_id}-grant.json",
                    {
                        "transition": "grant",
                        "bump_id": waiting_bump.bump_id,
                        "holder_lease_id": lease_id,
                        "granted_by": waiting_bump.granted_by,
                        "checkpoint": waiting_bump.checkpoint,
                        "quiescence_confirmed": True,
                    },
                )
                self._emit_event_locked("bump_granted", waiting_bump.bump_id, {"holder_lease_id": lease_id})
            elif sticky_handoff_bump is not None:
                lease.lifecycle_state = LeaseStatus.HANDOFF
                lease.handoff_bump_id = sticky_handoff_bump.bump_id
            else:
                lease.lifecycle_state = LeaseStatus.RELEASED
            self._write_receipt_locked(
                self.lease_receipts_dir,
                f"{lease.lease_id}-release.json",
                {
                    "transition": "release",
                    "lease_id": lease.lease_id,
                    "released_by": released_by,
                    "reason": reason,
                    "lifecycle_state": lease.lifecycle_state.value,
                    "handoff_bump_id": lease.handoff_bump_id,
                    "process_start_identity": lease.process_start_identity,
                    "quiescence_authority": "healthy_holder_confirms_settlement",
                },
            )
            self._write_lease_locked(lease)
            self._emit_event_locked("lease_release", lease.lease_id, {"lifecycle_state": lease.lifecycle_state.value})
            return lease

    def _granted_lease_handoff_locked(self, lease: ExternalLease) -> BumpRequest | None:
        # The bump may have committed just before a failed lease-state write.
        granted = [bump for bump in self.list_bumps_locked()
                   if bump.holder_lease_id == lease.lease_id and bump.status == BumpStatus.GRANTED]
        if len(granted) > 1:
            raise RuntimeError("conflicting granted handoffs require recovery")
        return granted[0] if granted else None

    def recover_lease(
        self, lease_id: str, *, expected_start_identity: str,
        recovered_by: str, reason: str,
    ) -> ExternalLease:
        """Recover lost authority only after the recorded process tree has exited.

        Missing legacy bindings and still-live holders remain blocked. This is
        not a force-release command or a signal to any external process.
        """
        lock_fd = self._try_execution_lock()
        if lock_fd is None:
            raise RuntimeError("gpu.lock is held; cannot recover external lease")
        try:
            with self._coordination_lock():
                lease = self._refresh_lease_observation_locked()
                if lease is None or lease.lease_id != lease_id:
                    raise KeyError(f"lease {lease_id} not found")
                if not expected_start_identity or lease.process_start_identity != expected_start_identity:
                    raise RuntimeError("lease recovery identity does not match the recorded holder")
                receipt_path = self.lease_receipts_dir / f"{lease_id}-recovery.json"
                if lease.lifecycle_state in (LeaseStatus.RELEASED, LeaseStatus.HANDOFF) and receipt_path.exists():
                    return lease
                if lease.lifecycle_state != LeaseStatus.OWNERSHIP_UNKNOWN:
                    raise RuntimeError("only ownership_unknown leases need recovery")
                if (not lease.pid or lease.pid < 1 or not lease.process_group or lease.process_group < 1
                        or self._pid_alive(lease.pid) is not False
                        or self._process_group_alive(lease.process_group) is not False):
                    raise RuntimeError("recorded process tree is live or quiescence cannot be verified")
                if not recovered_by.strip() or not reason.strip():
                    raise ValueError("lease recovery needs attribution and a reason")
                previous_state = lease.lifecycle_state.value
                handoff = self._granted_lease_handoff_locked(lease)
                lease.lifecycle_state = LeaseStatus.HANDOFF if handoff else LeaseStatus.RELEASED
                if handoff:
                    lease.handoff_bump_id = handoff.bump_id
                    lease.renewed_at = time.time()
                lease.released_at = time.time()
                lease.released_by = recovered_by
                lease.release_reason = reason
                self._write_receipt_locked(self.lease_receipts_dir, receipt_path.name, {
                    "transition": "recovery", "lease_id": lease_id,
                    "previous_state": previous_state, "unknown_reason": lease.unknown_reason,
                    "lifecycle_state": lease.lifecycle_state.value,
                    "handoff_bump_id": lease.handoff_bump_id,
                    "recovered_by": recovered_by, "reason": reason,
                    "pid": lease.pid, "process_group": lease.process_group,
                    "process_start_identity": lease.process_start_identity,
                    "effective_route": lease.effective_route,
                    "quiescence_authority": "recorded_process_tree_exited",
                })
                self._write_lease_locked(lease)
                self._emit_event_locked("lease_recovery", lease_id, {"recovered_by": recovered_by})
                return lease
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            lock_fd.close()

    def request_bump(
        self,
        *,
        requester: str,
        agent_id: str,
        repo_root: str,
        intended_route: str,
        workload_class: str,
        memory_pressure: str,
        estimated_occupancy: str,
        full_quiescence_required: bool,
        reason: str,
        callback_address: str,
        bump_id: str | None = None,
    ) -> BumpRequest:
        """Create an idempotent inbound bump request."""
        with self._coordination_lock():
            bump_id = bump_id or uuid.uuid4().hex[:12]
            existing = self._read_bump_locked(bump_id)
            if existing is not None:
                return existing
            bump = BumpRequest(
                bump_id=bump_id,
                requester=requester,
                agent_id=agent_id,
                repo_root=repo_root,
                intended_route=intended_route,
                workload_class=workload_class,
                memory_pressure=memory_pressure,
                estimated_occupancy=estimated_occupancy,
                full_quiescence_required=full_quiescence_required,
                reason=reason,
                callback_address=callback_address,
            )
            self._write_bump_locked(bump)
            self._write_receipt_locked(
                self.bump_receipts_dir,
                f"{bump.bump_id}-request.json",
                {
                    "transition": "request",
                    "bump_id": bump.bump_id,
                    "requester": requester,
                    "agent_id": agent_id,
                    "repo_root": repo_root,
                    "intended_route": intended_route,
                    "workload_class": workload_class,
                    "memory_pressure": memory_pressure,
                    "estimated_occupancy": estimated_occupancy,
                    "estimated_occupancy_authority": bump.estimated_occupancy_authority,
                    "full_quiescence_required": full_quiescence_required,
                    "reason": reason,
                    "callback_address": callback_address,
                },
            )
            self._emit_event_locked("bump_request", bump.bump_id, {"requester": requester})
            return bump

    def list_bumps_locked(self, status: BumpStatus | str | None = None) -> list[BumpRequest]:
        target = BumpStatus(status) if status else None
        bumps = []
        for path in sorted(self.bumps_dir.glob("*.json")):
            bump = BumpRequest.from_json(path.read_text())
            if target is None or bump.status == target:
                bumps.append(bump)
        return bumps

    def list_bumps(self, status: BumpStatus | str | None = None) -> list[BumpRequest]:
        with self._coordination_lock():
            return self.list_bumps_locked(status)

    def get_bump(self, bump_id: str) -> BumpRequest | None:
        with self._coordination_lock():
            return self._read_bump_locked(bump_id)

    def grant_bump(
        self,
        bump_id: str,
        *,
        granted_by: str,
        checkpoint: str,
        quiescence_confirmed: bool,
    ) -> BumpRequest:
        """Grant a bump now or after a named checkpoint.

        A quiesced grant moves the current lease into handoff. A non-quiesced
        grant records a pending checkpoint; release_lease completes the handoff.
        """
        from .lease_controls import LeaseRecordError
        with self._coordination_lock():
            try:
                lease = self._refresh_lease_observation_locked()
            except LeaseRecordError:
                lease = None
            bump = self._read_bump_locked(bump_id)
            if bump is None:
                raise KeyError(f"bump {bump_id} not found")
            if bump.status != BumpStatus.PENDING:
                return bump
            if lease is None or lease.lifecycle_state != LeaseStatus.ACTIVE:
                return bump
            bump.holder_lease_id = lease.lease_id
            bump.granted_by = granted_by
            bump.granted_at = time.time()
            bump.updated_at = bump.granted_at
            bump.checkpoint = checkpoint
            bump.quiescence_confirmed = quiescence_confirmed
            if quiescence_confirmed:
                bump.status = BumpStatus.GRANTED
                lease.lifecycle_state = LeaseStatus.HANDOFF
                lease.handoff_bump_id = bump.bump_id
                self._write_lease_locked(lease)
                self._emit_event_locked("bump_granted", bump.bump_id, {"holder_lease_id": lease.lease_id})
            else:
                bump.status = BumpStatus.GRANT_PENDING_CHECKPOINT
                self._emit_event_locked("bump_grant_pending_checkpoint", bump.bump_id, {"checkpoint": checkpoint})
            self._write_bump_locked(bump)
            self._write_receipt_locked(
                self.bump_receipts_dir,
                f"{bump.bump_id}-grant.json",
                {
                    "transition": "grant",
                    "bump_id": bump.bump_id,
                    "holder_lease_id": bump.holder_lease_id,
                    "granted_by": granted_by,
                    "checkpoint": checkpoint,
                    "quiescence_confirmed": quiescence_confirmed,
                    "status": bump.status.value,
                },
            )
            return bump

    def decline_bump(self, bump_id: str, *, declined_by: str, reason: str) -> BumpRequest:
        with self._coordination_lock():
            bump = self._read_bump_locked(bump_id)
            if bump is None:
                raise KeyError(f"bump {bump_id} not found")
            if bump.status in (BumpStatus.GRANTED, BumpStatus.DECLINED, BumpStatus.CLOSED):
                return bump
            bump.status = BumpStatus.DECLINED
            bump.declined_by = declined_by
            bump.declined_at = time.time()
            bump.updated_at = bump.declined_at
            bump.decline_reason = reason
            self._write_bump_locked(bump)
            self._write_receipt_locked(
                self.bump_receipts_dir,
                f"{bump.bump_id}-decline.json",
                {
                    "transition": "decline",
                    "bump_id": bump.bump_id,
                    "declined_by": declined_by,
                    "reason": reason,
                },
            )
            self._emit_event_locked("bump_declined", bump.bump_id, {"declined_by": declined_by})
            return bump

    def wait_for_bump(self, bump_id: str, *, timeout: float | None = None) -> BumpRequest:
        """Wait for a bump to reach a terminal/wake state using filesystem events."""
        deadline = time.time() + timeout if timeout is not None else None

        def current_if_wakeable():
            bump = self.get_bump(bump_id)
            if bump is None:
                raise KeyError(f"bump {bump_id} not found")
            if bump.status in (BumpStatus.GRANTED, BumpStatus.DECLINED, BumpStatus.CLOSED):
                return bump
            return None

        ready = current_if_wakeable()
        if ready is not None:
            return ready

        if hasattr(select, "kqueue"):
            fd = os.open(self.events_dir, os.O_RDONLY)
            kq = select.kqueue()
            try:
                event = select.kevent(
                    fd,
                    filter=select.KQ_FILTER_VNODE,
                    flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE | select.KQ_EV_CLEAR,
                    fflags=select.KQ_NOTE_WRITE | select.KQ_NOTE_EXTEND | select.KQ_NOTE_RENAME,
                )
                kq.control([event], 0, 0)
                ready = current_if_wakeable()
                if ready is not None:
                    return ready
                while True:
                    wait = None if deadline is None else max(0.0, deadline - time.time())
                    if wait == 0.0:
                        raise TimeoutError(f"timed out waiting for bump {bump_id}")
                    kq.control(None, 1, wait)
                    ready = current_if_wakeable()
                    if ready is not None:
                        return ready
            finally:
                kq.close()
                os.close(fd)

        while True:
            if deadline is not None and time.time() >= deadline:
                raise TimeoutError(f"timed out waiting for bump {bump_id}")
            time.sleep(0.1)
            ready = current_if_wakeable()
            if ready is not None:
                return ready

    def _is_volatile(self, path: str) -> bool:
        resolved = str(Path(path).resolve())
        return any(resolved == p or resolved.startswith(p + "/")
                    for p in self.VOLATILE_PREFIXES)

    def _submission_replay_locked(self, request):
        existing = [self.queue_dir / state.value / request.job_id
                    for state in JobStatus
                    if (self.queue_dir / state.value / request.job_id).exists()]
        if not existing:
            return None
        if len(existing) != 1:
            raise ValueError('job identity is ambiguous')
        raw, digest = dispatch.read_request(existing[0] / 'request.json')
        previous = JobRequest.from_json(json.dumps(raw))
        if not admission.same_request(previous, request):
            raise ValueError('job identity already belongs to a different request')
        override = dispatch.policy(self.queue_dir).get('job_overrides', {}).get(request.job_id)
        if override and override['request_digest'] != digest:
            raise ValueError('submitted replay request digest differs from operator override')
        return existing[0]

    def submit(self, request: JobRequest, *, _staged=False, validation=None) -> Path:
        """Submit a job. Returns the job directory path.

        If output_dir is empty, auto-assigns a durable path under
        queue_dir/outputs/<job_id>/. If output_dir is under /tmp or
        /private/tmp, records a volatile_output warning.
        """
        from .producer_checkpoints import bind as bind_producer_checkpoint
        bind_producer_checkpoint(request)
        if type(request.cooperative_checkpoint) is not bool:
            raise ValueError('cooperative_checkpoint must be a boolean')
        from . import runtime_hints
        runtime_hints.validate(request.runtime_hint)
        if request.runtime_hint is not None and runtime_hints.CAPABILITY not in request.required_worker_capabilities:
            request.required_worker_capabilities.append(runtime_hints.CAPABILITY)
        if request.runtime_profile is not None:
            from .runtime_history import identity, CAPABILITY
            identity(request,request.runtime_profile)
            if CAPABILITY not in request.required_worker_capabilities:
                request.required_worker_capabilities.append(CAPABILITY)
        if request.performance_window is not None:
            performance_admission.check_measurement_type(request.job_type)
            if not isinstance(request.performance_window, str) or not request.performance_window.strip():
                raise ValueError('performance_window must be a nonblank reason')
            if performance_window.CAPABILITY not in request.required_worker_capabilities:
                request.required_worker_capabilities.append(performance_window.CAPABILITY)
        if request.cooperative_checkpoint:
            from .producer_checkpoints import checkpoint_owner
            if not request.command_argv:
                raise ValueError('checkpoint continuation requires a structured command and explicit owner')
            checkpoint_owner(request)
            if 'checkpoint-continuation.v1' not in request.required_worker_capabilities:
                request.required_worker_capabilities.append('checkpoint-continuation.v1')
            if (request.command_env or {}).get('GPU_GREENROOM_RESUME_CHECKPOINT') and (
                    not request.params.get('continuation_of') or not request.params.get('checkpoint_sha256')):
                raise ValueError('resume checkpoint must be bound to a declared continuation')
        if request.service_class == 'quick' and dispatch.CAPABILITY not in request.required_worker_capabilities:
            request.required_worker_capabilities.append(dispatch.CAPABILITY)
        if (
            request.command_argv is not None
            and STRUCTURED_COMMAND_CAPABILITY
            not in request.required_worker_capabilities
        ):
            request.required_worker_capabilities.append(
                STRUCTURED_COMMAND_CAPABILITY
            )
        if not request.output_dir:
            request.output_dir = str(self.queue_dir / "outputs" / request.job_id)

        if admission.CAPABILITY in request.required_worker_capabilities:
            admission.assert_current(request, validation)

        if not _staged:
            with self._coordination_lock():
                existing = self._submission_replay_locked(request)
                if existing:
                    return existing
                dispatch.classify(json.loads(request.to_json()), dispatch.policy(self.queue_dir),queue_dir=self.queue_dir)
        else:
            dispatch.classify(json.loads(request.to_json()), dispatch.policy(self.queue_dir),queue_dir=self.queue_dir)

        staging_root = self.queue_dir / 'submission-staging'
        staging_root.mkdir(exist_ok=True)
        job_dir = (self.queue_dir / 'continuation-staging' / request.job_id if _staged else
                   Path(tempfile.mkdtemp(prefix=request.job_id + '-', dir=staging_root)))
        if _staged:
            job_dir.mkdir(parents=True, exist_ok=False)

        # Write request
        dispatch.atomic_write(job_dir/'request.json',json.loads(request.to_json()))
        if validation is not None:
            dispatch.atomic_write(job_dir/'validation.json',validation)

        warnings = []
        if self._is_volatile(request.output_dir):
            warnings.append("volatile_output")

        # Write initial status
        state = JobState(
            job_id=request.job_id,
            status=JobStatus.PENDING,
            job_type=request.job_type,
            input_path=request.input_path,
            output_dir=request.output_dir,
            params=request.params,
            submitted_at=request.submitted_at,
            warnings=warnings,
        )
        dispatch.atomic_write(job_dir/'status.json',json.loads(state.to_json()))
        if not _staged:
            destination = self.queue_dir / 'pending' / request.job_id
            with self._coordination_lock():
                existing = self._submission_replay_locked(request)
                if existing:
                    shutil.rmtree(job_dir)
                    return existing
                job_dir.rename(destination)
                for directory in (staging_root, destination.parent):
                    directory_fd = os.open(directory, os.O_RDONLY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
            job_dir = destination

        return job_dir

    def publish_continuation(self, stage):
        stage=Path(stage)
        with self._coordination_lock():
            if stage.parent.resolve()!=(self.queue_dir/'continuation-staging').resolve():
                raise ValueError('continuation staging root differs from this queue')
            if not stage.exists():
                matches=[self.queue_dir/state.value/stage.name for state in JobStatus
                         if (self.queue_dir/state.value/stage.name/'checkpoint-handoff.json').is_file()]
                if len(matches)==1:
                    stage=matches[0]
                else:
                    raise ValueError('continuation is neither staged nor uniquely admitted')
            commit=json.loads((stage/'checkpoint-handoff.json').read_text())
            request_bytes=(stage/'request.json').read_bytes()
            request=JobRequest.from_json(request_bytes.decode())
            state=JobState.from_json((stage/'status.json').read_text())
            if (commit.get('schema')!='gpu-greenroom.checkpoint-handoff.v2' or commit.get('status')!='committed'
                    or commit.get('next_job_id')!=stage.name or request.job_id!=stage.name
                    or commit.get('next_request_sha256')!=hashlib.sha256(request_bytes).hexdigest()
                    or request.params.get('continuation_of')!=commit.get('job_id')):
                raise ValueError('continuation commit or request identity is unverified')
            if stage.parent.name!='continuation-staging':
                return stage
            from .cancellation import parent_request, cancel_successor
            cancelled_parent = parent_request(self, commit['job_id'])
            if cancelled_parent:
                return cancel_successor(self,stage,commit['job_id'],cancelled_parent)
            if state.status!=JobStatus.PENDING or state.job_id!=stage.name:
                raise ValueError('prepared continuation state is unverified')
            if commit.get('next_state_sha256')!=hashlib.sha256((stage/'status.json').read_bytes()).hexdigest():
                raise ValueError('prepared continuation state changed after registration')
            if self.get_job(request.job_id) is not None:
                raise ValueError('continuation identity is already admitted')
            from .job_controls import inherit_hold
            inherit_hold(self,commit['job_id'],request.job_id,commit['next_request_sha256'])
            destination=stage.rename(self.queue_dir/'pending'/request.job_id)
            for directory in (destination.parent,self.queue_dir/'continuation-staging'):
                fd=os.open(directory,os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            return destination

    def recover_continuations(self):
        directory=self.queue_dir/'continuation-staging'
        recovered=[]
        for stage in directory.iterdir() if directory.is_dir() else ():
            commit=stage/'checkpoint-handoff.json'
            if commit.is_file():
                try:
                    value=json.loads(commit.read_text())
                    if not isinstance(value,dict):
                        raise ValueError('continuation commit must be an object')
                    if value.get('status')=='committed':
                        recovered.append(self.publish_continuation(stage).name)
                except FileNotFoundError as error:
                    with self._coordination_lock():
                        if stage.is_dir():
                            dispatch.atomic_write(stage/'recovery-error.json',
                                {'phase':'continuation-publication','error':str(error),'observed_at':time.time()})
                    continue
                except (ValueError,TypeError,KeyError,OSError) as error:
                    dispatch.atomic_write(stage/'recovery-error.json',
                        {'phase':'continuation-publication','error':str(error),'observed_at':time.time()})
        return recovered

    def cancel(self, job_id: str) -> bool:
        """Cancel a pending or deferred job without launching it.

        Uses the short transition lock shared with run_one().
        """
        with self._performance_control(job_id=job_id):
            pending_dir = next((self.queue_dir / sub / job_id for sub in ('pending', 'deferred')
                                if (self.queue_dir / sub / job_id).is_dir()), None)
            if pending_dir is None:
                return False

            state = JobState.from_json((pending_dir / "status.json").read_text())
            state.status = JobStatus.CANCELLED
            state.finished_at = time.time()
            self._write_text_atomic(pending_dir / "status.json", state.to_json())

            dest = self.queue_dir / "cancelled" / job_id
            shutil.move(str(pending_dir), str(dest))
            return True

    @staticmethod
    def _load_job_state_safe(job_dir: Path) -> tuple[JobState, int] | None:
        status_file = job_dir / "status.json"
        if not status_file.is_file():
            return None
        try:
            state = JobState.from_json(status_file.read_text())
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if state.job_id != job_dir.name:
            return None
        score = (
            int((job_dir / "request.json").is_file())
            + int(status_file.is_file())
            + int((job_dir / "receipt.json").is_file())
            + int(state.status.value == job_dir.parent.name)
        )
        return state, score

    def list_jobs(
        self,
        status: JobStatus | None = None,
        *,
        limit: int | None = None,
    ) -> list[JobState]:
        """List jobs, optionally filtered by status and/or capped to the N most recent."""
        if limit is not None and limit <= 0:
            return []
        all_dirs = ("pending", "deferred", "running", "done", "failed", "cancelled")
        by_id: dict[str, tuple[int, int, JobState]] = {}
        order_counter = 0
        for sub in all_dirs:
            sub_dir = self.queue_dir / sub
            if not sub_dir.exists():
                continue
            for job_dir in sorted(sub_dir.iterdir()):
                if not job_dir.is_dir():
                    continue
                loaded = self._load_job_state_safe(job_dir)
                if loaded is None:
                    continue
                state, score = loaded
                order_counter += 1
                prev = by_id.get(state.job_id)
                if prev is None or score > prev[0]:
                    by_id[state.job_id] = (score, prev[1] if prev is not None else order_counter, state)
        results = [
            item[2]
            for item in sorted(by_id.values(), key=lambda entry: entry[1])
            if status is None or item[2].status == status
        ]
        if limit is not None:
            results = sorted(
                results,
                key=lambda j: (
                    j.submitted_at or j.started_at or j.finished_at or 0.0,
                    j.job_id,
                ),
            )[-limit:]
        return results

    def get_job(self, job_id: str) -> JobState | None:
        """Get a specific job's state, tolerating foreign/corrupt status files."""
        best_state: JobState | None = None
        best_score = -1
        for sub in ("pending", "deferred", "running", "done", "failed", "cancelled"):
            job_dir = self.queue_dir / sub / job_id
            if not job_dir.is_dir():
                continue
            loaded = self._load_job_state_safe(job_dir)
            if loaded is None:
                continue
            state, score = loaded
            if score > best_score:
                best_state = state
                best_score = score
        return best_state

    def configure_dispatch(self, value, *, owner, reset_fairness=False):
        value=dispatch.validate(value)
        if not isinstance(owner,str) or not owner.strip():
            raise ValueError('dispatch policy owner must be explicit')
        with self._performance_control():
            try:
                current=dispatch.policy(self.queue_dir)
            except (ValueError,OSError):
                current={}
            requested_schema = value['schema']
            if current.get('schema') in (dispatch.OVERRIDE_SCHEMA,dispatch.HISTORY_SCHEMA,dispatch.HINT_SCHEMA,*dispatch.CONTROL_SCHEMAS):
                value = {**value, 'schema': dispatch.HINT_SCHEMA if value.get('producer_hints') is not None else dispatch.HISTORY_SCHEMA if value.get('runtime_history') is not None else dispatch.OVERRIDE_SCHEMA,
                         'job_overrides': current.get('job_overrides', {}),
                         'action_receipts': current.get('action_receipts', {})}
            if current.get('schema') in dispatch.CONTROL_SCHEMAS:
                value.update(schema=current['schema'], **{key:current.get(key,{})
                    for key in ('job_holds','job_positions','job_actions','job_restores')})
            if requested_schema == dispatch.PERFORMANCE_SCHEMA:
                value['schema'] = requested_schema
            value = dispatch.validate(value)
            fields={key:item for key,item in current.items() if key not in {'epoch','owner','configured_at'}}
            if value==fields and not reset_fairness:
                return current
            receipt={**value,'epoch':uuid.uuid4().hex,'owner':owner,'configured_at':time.time()}
            dispatch.atomic_write(self.queue_dir/'dispatch-policy.json',receipt)
            if reset_fairness:
                dispatch.atomic_write(self.queue_dir/'dispatch-state.json',
                    {'schema':'gpu-greenroom.dispatch-state.v1','last_class':'normal','reset_by':owner,'at':time.time()})
            self._emit_event_locked('dispatch_policy_changed',receipt['epoch'],receipt)
            return receipt

    def override_dispatch(self, *, job_id, service_class, request_digest, request_id, requested_by):
        receipt = dispatch.validate_override({
            'schema': 'gpu-greenroom.dispatch-override.v1', 'job_id': job_id,
            'service_class': service_class, 'request_digest': request_digest,
            'request_id': request_id, 'requested_by': requested_by, 'at': time.time(),
            'authority': 'authenticated-console; caller identity unverified',
        })
        with self._coordination_lock():
            config = dispatch.policy(self.queue_dir)
            prior = config.get('action_receipts', {}).get(request_id)
            if prior:
                if any(prior[key] != receipt[key] for key in ('job_id', 'service_class', 'request_digest', 'requested_by')):
                    raise ValueError('dispatch request identity reused with a different action')
                return prior
            if config['mode'] != 'two-class':
                raise ValueError('manual Quick moves require two-class dispatch')
            directory = self.queue_dir / 'pending' / job_id
            if not directory.is_dir():
                raise ValueError('job is no longer pending')
            state = JobState.from_json((directory / 'status.json').read_text())
            request, digest = dispatch.read_request(directory / 'request.json')
            if state.job_id != job_id or state.status != JobStatus.PENDING or not isinstance(request, dict) or request.get('job_id') != job_id:
                raise ValueError('pending job identity or containment is unverified')
            if digest != request_digest:
                raise ValueError('pending request digest changed; refresh the queue')
            # Classification and its retry receipt share one fsynced commit point.
            updated = {**config, 'schema': dispatch.HINT_SCHEMA if config.get('producer_hints') is not None else dispatch.HISTORY_SCHEMA if config.get('runtime_history') is not None else dispatch.OVERRIDE_SCHEMA,
                       'job_overrides': {**config.get('job_overrides', {}), job_id: receipt},
                       'action_receipts': {**config.get('action_receipts', {}), request_id: receipt}}
            if config['schema'] in dispatch.CONTROL_SCHEMAS:
                updated['schema'] = config['schema']
            dispatch.atomic_write(self.queue_dir / 'dispatch-policy.json', dispatch.validate(updated))
            return receipt

    def _next_pending(self, config=None) -> Path | None:
        """Get the oldest pending job directory."""
        jobs=dispatch.pending_order(self.queue_dir,config)
        return jobs[0] if jobs else None

    @staticmethod
    def _read_performance_deferral(job_dir, request):
        record = json.loads((job_dir / 'performance-defer.json').read_text())
        report = performance_window.read_receipt(job_dir / 'performance-window.json', request)
        digest = hashlib.sha256((job_dir / 'request.json').read_bytes()).hexdigest()
        if (not isinstance(record, dict) or record.get('schema') != 'gpu-greenroom.performance-deferral.v1'
                or record.get('job_id') != request.job_id or record.get('request_sha256') != digest
                or record.get('performance_window') != report or report['status'] != 'deferred'
                or record.get('quiescence') != 'confirmed'):
            raise ValueError('Performance deferral identity or quiescence conflicts')
        return record

    def _apply_performance_deferral(self, job_dir, request, record):
        # The receipt is committed before status/rename, so either interrupted
        # write can be replayed under the original execution mutex.
        attempt = JobState.from_json(json.dumps(record['attempt']))
        if (not attempt.child_process_group or self._process_group_alive(attempt.child_process_group)
                or self._process_start_identity(attempt.child_pid)):
            raise ValueError('Deferred confirmation process is not quiescent')
        if self._recover_cancelled_locked(job_dir, attempt):
            return
        report = record['performance_window']
        state = JobState(job_id=request.job_id, status=JobStatus.DEFERRED, job_type=request.job_type,
            input_path=request.input_path, output_dir=request.output_dir, params=request.params,
            submitted_at=request.submitted_at,
            performance_deferral={'deferred_until': report['deferred_until'],
                                  'defer_seconds': report['defer_seconds'], 'attempt_id': report['attempt_id']})
        performance_window.atomic_write(job_dir / 'status.json', json.loads(state.to_json()))
        if job_dir.parent.name != 'deferred':
            self._move_job(job_dir, 'deferred')

    def _defer_performance_job(self, job_dir, request, state, report, worker):
        record = {'schema': 'gpu-greenroom.performance-deferral.v1', 'job_id': request.job_id,
            'request_sha256': hashlib.sha256((job_dir / 'request.json').read_bytes()).hexdigest(),
            'performance_window': report, 'attempt': json.loads(state.to_json()),
            'worker': worker, 'quiescence': 'confirmed', 'recorded_at': time.time()}
        history = job_dir / 'performance-deferrals'
        history.mkdir(exist_ok=True)
        performance_window.atomic_write(history / (report['attempt_id'] + '.json'), record)
        performance_window.atomic_write(job_dir / 'performance-defer.json', record)
        self._apply_performance_deferral(job_dir, request, record)

    def _recover_cancelled_locked(self, job_dir, state):
        from .cancellation import read_request, cancel_handoff
        record = read_request(job_dir,state)
        if not record:
            return False
        if (not all((state.child_pid,state.child_process_group,state.child_start_identity))
                or self._process_start_identity(state.child_pid)
                or self._process_group_alive(state.child_process_group) is not False):
            raise ValueError('Cancelled process-group quiescence is unverified')
        cancel_handoff(self,job_dir,record)
        state.status,state.finished_at = JobStatus.CANCELLED,time.time()
        state.failure_phase = 'operator_cancelled_recovery'
        state.error_message = 'Accepted cancellation recovered after exact process-group quiescence'
        self._write_text_atomic(job_dir/'status.json',state.to_json())
        self._write_json_atomic(job_dir/'receipt.json',{
            'job_id':state.job_id,'job_type':state.job_type,'status':'cancelled',
            'started_at':state.started_at,'finished_at':state.finished_at,
            'child_pid':state.child_pid,'child_process_group':state.child_process_group,
            'child_start_identity':state.child_start_identity,'failure_phase':state.failure_phase,
            'error_message':state.error_message,'effective_route':state.effective_route,
            'cancellation':record,'recovered_by':worker_identity()})
        self._move_job(job_dir,'cancelled')
        return True

    def _promote_due_performance_jobs(self):
        for job_dir in sorted((self.queue_dir / 'deferred').iterdir()):
            try:
                request = JobRequest.from_json((job_dir / 'request.json').read_text())
                record = self._read_performance_deferral(job_dir, request)
                state = JobState.from_json((job_dir / 'status.json').read_text())
                if state.job_id != request.job_id or state.performance_deferral is None:
                    raise ValueError('Deferred status identity missing')
                if record['performance_window']['deferred_until'] > time.time():
                    continue
                state.status = JobStatus.PENDING
                performance_window.atomic_write(job_dir / 'status.json', json.loads(state.to_json()))
                self._move_job(job_dir, 'pending')
            except (OSError, ValueError, TypeError, KeyError) as error:
                performance_window.atomic_write(job_dir / 'deferral-error.json',
                    {'phase': 'performance-deferral', 'error': str(error), 'observed_at': time.time()})

    def _write_metadata_sidecar(self, request: JobRequest, state: JobState):
        """Write metadata.json into output_dir for asset browser consumption."""
        out = Path(request.output_dir)
        if not out.is_dir():
            return

        # Derive a human-readable name from input filename if not provided
        name = request.params.get("name", "")
        if not name:
            inp = Path(request.input_path)
            name = inp.stem  # e.g. "dragon" from "dragon.png"

        # Collect output files
        output_files = [
            f.name for f in sorted(out.iterdir())
            if f.is_file() and not f.name.startswith(".")
            and f.name != "metadata.json"
        ]

        metadata = {
            "name": name,
            "job_type": request.job_type,
            "job_id": request.job_id,
            "input_path": request.input_path,
            "input_name": Path(request.input_path).name,
            "params": request.params,
            "output_files": output_files,
            "created_at": state.finished_at,
            "duration_s": round(state.finished_at - state.started_at, 1)
            if state.started_at and state.finished_at else None,
        }

        (out / "metadata.json").write_text(json.dumps(metadata, indent=2))

    def _move_job(self, job_dir: Path, dest_status: str) -> Path:
        """Move a job directory to a new status folder."""
        dest = self.queue_dir / dest_status / job_dir.name
        shutil.move(str(job_dir), str(dest))
        return dest

    @staticmethod
    def _file_artifact(path: Path, *, recorded_path: str | None = None) -> dict:
        if not path.is_file():
            raise FileNotFoundError(f"artifact is not a file: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return {
            "path": recorded_path if recorded_path is not None else str(path),
            "sha256": digest.hexdigest(),
            "size_bytes": path.stat().st_size,
        }

    @staticmethod
    def _git_source_snapshot(input_path: Path) -> dict:
        if not input_path.is_file():
            raise FileNotFoundError(f"attested input is not a file: {input_path}")

        def git(*args: str) -> str:
            result = subprocess.run(
                ["git", "-C", str(input_path.parent), *args],
                check=True,
                capture_output=True,
                text=True,
            )
            return result.stdout.strip()

        root = git("rev-parse", "--show-toplevel")
        commit = git("rev-parse", "HEAD")
        status = git("status", "--porcelain=v1", "--untracked-files=all")
        return {
            "root": root,
            "commit": commit,
            "clean": not bool(status),
            "status": status.splitlines(),
        }

    @classmethod
    def _terminal_artifact_manifest(cls, output_dir: Path, patterns: list[str]) -> list[dict]:
        manifest = {}
        for pattern in patterns:
            pattern_path = Path(pattern)
            if pattern_path.is_absolute() or ".." in pattern_path.parts:
                raise ValueError(f"artifact manifest pattern must stay under output_dir: {pattern}")
            matches = sorted(output_dir.glob(pattern))
            if not matches:
                raise FileNotFoundError(f"artifact manifest pattern matched no files: {pattern}")
            for path in matches:
                if not path.is_file():
                    raise ValueError(f"artifact manifest matched a non-file: {path}")
                relative = path.relative_to(output_dir).as_posix()
                manifest[relative] = cls._file_artifact(path, recorded_path=relative)
        return [manifest[path] for path in sorted(manifest)]

    def _fail_invalid_input_locked(self, error, worker):
        job_dir, request = error.path, error.request
        offer = performance_admission.read_offer(job_dir) if request.performance_window else None
        state = JobState.from_json((job_dir / 'status.json').read_text())
        state.status = JobStatus.FAILED
        state.finished_at = time.time()
        state.exit_code = -1
        state.failure_phase = 'validation-invalidated'
        state.error_message = str(error)
        dispatch.atomic_write(job_dir / 'status.json', json.loads(state.to_json()))
        receipt = {
            'job_id': request.job_id, 'status': 'failed', 'exit_code': -1,
            'failure_phase': state.failure_phase, 'error_message': str(error),
            'execution_started': False, 'worker': worker,
            'requested_route': request.route_identity, 'finished_at': state.finished_at}
        dispatch.atomic_write(job_dir / 'receipt.json', receipt)
        failed = self._move_job(job_dir, 'failed')
        if offer and offer.get('decision', {}).get('action') == 'start':
            return failed, request, receipt
        return None

    def run_one(self, job_types: dict, *, claimant: dict | None = None) -> bool:
        """Pick and run the next pending job under flock.

        job_types: mapping of job_type name -> command template list.
            Template strings may contain {input_path}, {output_dir}, and
            any key from params.

        Returns True if a job was run, False if queue was empty.
        """
        from .job_controls import recover as recover_operator_jobs
        try:
            recover_operator_jobs(self)
        except (ValueError,KeyError,TypeError,OSError) as error:
            dispatch.atomic_write(self.queue_dir/'dispatch-error.json',
                {'phase':'dispatch-policy','error':str(error),'observed_at':time.time()})
            return False
        if self._worker_shutdown_requested or self.is_paused():
            return False
        if self._external_execution_blocked():
            return False

        lock_fd = self._try_execution_lock()
        if lock_fd is None:
            return False

        performance_notice = None
        retired = []
        confirmed_offer = None
        launch = None
        eligible_paths = None
        try:
            with self._coordination_lock():
                if self.is_paused() or performance_admission.withdrawing(self.queue_dir):
                    return False
                if self._worker_shutdown_requested:
                    return False
                if self._external_execution_blocked_locked():
                    return False
                if any((self.queue_dir / "running").iterdir()):
                    return False

                self._promote_due_performance_jobs()

                try:
                    min_free = int(
                        os.environ.get("GPU_GREENROOM_MIN_FREE_BYTES", str(self.min_free_bytes))
                    )
                except ValueError:
                    min_free = self.min_free_bytes
                effective_claimant = claimant or worker_identity()
                try:
                    dispatch_policy=dispatch.policy(self.queue_dir)
                    if dispatch_policy['schema'] in dispatch.CONTROL_SCHEMAS and 'operator-job-controls.v1' not in effective_claimant.get('capabilities',[]):
                        return False
                    if dispatch_policy['mode']=='two-class' and dispatch.CAPABILITY not in effective_claimant.get('capabilities',[]):
                        return False
                    if dispatch_policy['schema'] in (dispatch.OVERRIDE_SCHEMA,dispatch.HISTORY_SCHEMA,dispatch.HINT_SCHEMA) and dispatch.OVERRIDE_CAPABILITY not in effective_claimant.get('capabilities', []):
                        return False
                    if dispatch_policy['schema'] in (dispatch.HISTORY_SCHEMA,dispatch.HINT_SCHEMA) and dispatch.HISTORY_CAPABILITY not in effective_claimant.get('capabilities', []):
                        return False
                    if dispatch_policy['schema'] == dispatch.HINT_SCHEMA and 'runtime-hint.v1' not in effective_claimant.get('capabilities', []):
                        return False
                    if dispatch_policy['schema'] == dispatch.PERFORMANCE_SCHEMA:
                        if performance_admission.CAPABILITY not in effective_claimant.get('capabilities', []):
                            return False
                        performance_admission.recover_cancellations_locked(self)
                        choices, launch = performance_admission.advance_locked(
                            self.queue_dir, dispatch_policy, effective_claimant, min_free, job_types, retired,
                        )
                        if retired:
                            return True  # Release the operator before polling for another job.
                        job_dir, confirmed_offer = choices[0] if choices else (None, None)
                        eligible_paths = {path for path, _ in choices}
                    else:
                        job_dir = self._next_pending(dispatch_policy)
                except admission.InvalidPendingInput as error:
                    performance_notice = self._fail_invalid_input_locked(error, effective_claimant)
                    return True
                except (ValueError,KeyError,TypeError,OSError) as error:
                    dispatch.atomic_write(self.queue_dir/'dispatch-error.json',
                        {'schema':'gpu-greenroom.dispatch-error.v1','phase':'dispatch-policy','error':str(error),
                         'observed_at':time.time(),'worker':effective_claimant})
                    return False
                # A parked measurement still needs the normal disk watchdog.
                if job_dir is None and not (
                    dispatch_policy['schema'] == dispatch.PERFORMANCE_SCHEMA
                    and any((self.queue_dir / 'pending').iterdir())
                ):
                    return False
                if min_free > 0:
                    try:
                        free_bytes = shutil.disk_usage(self.queue_dir).free
                    except OSError:
                        free_bytes = None
                    if free_bytes is not None and free_bytes < min_free:
                        pause_ack = self._pause_locked(
                            owner="gpu-greenroom:watchdog",
                            contention_class="disk_headroom_low",
                        )
                        retired.extend(self._retire_paused_starts_locked())
                        dispatch.atomic_write(
                            self.queue_dir / "dispatch-error.json",
                            {
                                "schema": "gpu-greenroom.dispatch-error.v1",
                                "phase": "disk_headroom_low",
                                "free_bytes": free_bytes,
                                "min_free_bytes": min_free,
                                "pause_epoch": pause_ack.get("epoch"),
                                "observed_at": time.time(),
                                "worker": effective_claimant,
                            },
                        )
                        return False

                if job_dir is None:
                    return False
                raw_request, request_digest = dispatch.read_request(job_dir / 'request.json')
                request = JobRequest.from_json(json.dumps(raw_request))
                try:
                    service_class,basis=dispatch.classify(raw_request,dispatch_policy,request_digest=request_digest,queue_dir=self.queue_dir)
                except ValueError as error:
                    dispatch.atomic_write(self.queue_dir/'dispatch-error.json',
                        {'schema':'gpu-greenroom.dispatch-error.v1','phase':'dispatch-policy','error':str(error),
                         'observed_at':time.time(),'worker':effective_claimant})
                    return False
                effective_claimant = claimant or worker_identity()
                # External admission belongs to its polling client, never a worker.
                if request.job_type == "external-lease-admission":
                    return False
                claimant_capabilities = frozenset(
                    effective_claimant.get("capabilities", [])
                )
                if not required_worker_capabilities(request).issubset(
                    claimant_capabilities
                ):
                    return False

                try:
                    admission.assert_pending(job_dir, request)
                except admission.InvalidPendingInput as error:
                    performance_notice = self._fail_invalid_input_locked(error, effective_claimant)
                    return True

                # Pause creation shares this short-lived transition lock, so
                # returning from pause means no later pending-to-running move
                # can belong to the paused epoch.
                other_pending_dirs = [
                    p
                    for p in sorted((self.queue_dir / "pending").iterdir())
                    if p.is_dir() and p != job_dir
                ]
                pending_count_at_claim = len(other_pending_dirs)
                bypassed_normal_pairs: list[tuple[float, str]] = []
                if service_class == "quick":
                    for other_dir in other_pending_dirs:
                        if eligible_paths is not None and other_dir not in eligible_paths:
                            continue
                        try:
                            other_raw, other_digest = dispatch.read_request(
                                other_dir / "request.json"
                            )
                            other_sub = float(other_raw.get("submitted_at") or 0.0)
                            if (
                                request.submitted_at
                                and other_sub <= float(request.submitted_at)
                            ):
                                other_class, _ = dispatch.classify(
                                    other_raw,
                                    dispatch_policy,
                                    request_digest=other_digest,
                                    queue_dir=self.queue_dir,
                                )
                                if other_class == "normal":
                                    bypassed_normal_pairs.append(
                                        (other_sub, other_dir.name)
                                    )
                        except Exception:
                            continue
                bypassed_normal_pairs.sort()
                bypassed_pending_normal_job_ids = [
                    jid for _sub, jid in bypassed_normal_pairs
                ]

                # Validation and class accounting may themselves take the
                # remaining pickup window. This move consumes permission.
                if confirmed_offer and performance_admission.pickup_missed(confirmed_offer):
                    retired.append(performance_admission._retire(job_dir, confirmed_offer))
                    return True
                job_dir = self._move_job(job_dir, "running")
                state = JobState.from_json((job_dir / "status.json").read_text())
                state.status = JobStatus.RUNNING
                state.started_at = time.time()
                state.pid = os.getpid()
                state.worker_pid = os.getpid()
                state.worker_capabilities = list(effective_claimant.get('capabilities', []))
                state.dispatch={
                    'mode':dispatch_policy['mode'],
                    'service_class':service_class,
                    'policy_epoch':dispatch_policy.get('epoch'),
                    'eligibility_basis':basis,
                    'pending_count_at_claim': pending_count_at_claim,
                    'bypassed_pending_normal_count': len(bypassed_pending_normal_job_ids),
                    'bypassed_pending_normal_job_ids': bypassed_pending_normal_job_ids,
                }
                if dispatch_policy['mode'] == 'two-class' and request.job_id in dispatch_policy.get('job_overrides', {}):
                    state.dispatch['operator_override'] = dispatch_policy['job_overrides'][request.job_id]
                if dispatch_policy['mode']=='two-class' or dispatch_policy['schema'] == dispatch.PERFORMANCE_SCHEMA:
                    last_class = service_class if dispatch_policy['mode'] == 'two-class' else dispatch.last_class(self.queue_dir)
                    dispatch.atomic_write(self.queue_dir/'dispatch-state.json',
                        {'schema':'gpu-greenroom.dispatch-state.v1','last_class':last_class,
                         'job_id':state.job_id,'policy_epoch':dispatch_policy.get('epoch'),'claimed_at':state.started_at})
                self._write_text_atomic(job_dir / "status.json", state.to_json())
                queue_wait_seconds = (
                    round(max(0.0, float(state.started_at) - float(request.submitted_at)), 4)
                    if request.submitted_at
                    else 0.0
                )
                print(
                    f"[job-start] {state.job_id} class={service_class} "
                    f"route={request.route_identity or state.job_type} "
                    f"agent={request.agent_id or 'unattributed'} "
                    f"wait={queue_wait_seconds:.2f}s "
                    f"bypassed_normal={len(bypassed_pending_normal_job_ids)}",
                    flush=True,
                )

            is_command_job = request.command_argv is not None
            try:
                launch = launch or admission.resolve_launch(request, job_types)
            except (ValueError, TypeError, KeyError) as error:
                state.status = JobStatus.FAILED
                state.finished_at = time.time()
                state.failure_phase = "dispatch"
                state.error_message = str(error)
                state.exit_code = -1
                (job_dir / "status.json").write_text(state.to_json())
                self._move_job(job_dir, "failed")
                return True

            cmd, job_cwd, job_env = launch.argv, launch.cwd, launch.env
            job_defaults, job_timeout = launch.defaults, launch.timeout
            ignored_params = launch.ignored
            source_attestation_mode = launch.config.get("source_attestation")
            runtime_cmd = launch.config.get("runtime_identity_cmd")
            artifact_manifest_patterns = launch.config.get("artifact_manifest")
            from .producer_checkpoints import assert_current as assert_producer_checkpoint
            from .producer_checkpoints import typed_command_metadata
            try:
                assert_producer_checkpoint(request)
                typed = typed_command_metadata(request)
                if is_command_job and typed is not None:
                    job_defaults = typed['defaults']
                    ignored_params = typed['ignored_params']
            except (ValueError, OSError, KeyError, TypeError) as error:
                state.status, state.failure_phase, state.exit_code = JobStatus.FAILED, 'producer_checkpoint_preflight', -1
                state.error_message = str(error)
            state.effective_route = shlex.join(cmd)
            (job_dir / "status.json").write_text(state.to_json())

            # Build subprocess environment
            run_env = None
            if job_env:
                run_env = {**os.environ, **job_env}
            if run_env is None:
                run_env=dict(os.environ)
            performance_window.inherit_ui_isolation(run_env)
            run_env.pop('GPU_GREENROOM_CONTEXT',None)
            run_env.pop('GPU_GREENROOM_READY_FD',None)
            run_env.pop('GPU_GREENROOM_RESUME_CHECKPOINT',None)
            run_env['GPU_GREENROOM_CANCEL_REQUEST'] = str((job_dir/'cancel-request.json').resolve())
            run_env['GREENROOM_JOB_ID'] = request.job_id
            run_env['GPU_GREENROOM_JOB_ID'] = request.job_id
            run_env['GPU_GREENROOM_QUEUE_DIR'] = str(self.queue_dir.resolve())
            if request.cooperative_checkpoint and (job_env or {}).get('GPU_GREENROOM_RESUME_CHECKPOINT'):
                if not request.params.get('continuation_of') or not request.params.get('checkpoint_sha256'):
                    state.status=JobStatus.FAILED
                    state.failure_phase='managed_context_preflight'
                    state.error_message='resume checkpoint must be bound to a declared continuation'
                    state.exit_code=-1
                else:
                    run_env['GPU_GREENROOM_RESUME_CHECKPOINT']=job_env['GPU_GREENROOM_RESUME_CHECKPOINT']

            from .runtime_history import generation
            history_generation_before = generation(self.queue_dir)
            # Evidence-custody preflight: attest the input source and probe the
            # runtime before anything touches output_dir.
            input_artifact = None
            source_attestation = None
            runtime_identity = None
            artifact_manifest = None
            profile_observation = None
            dest_status = "failed"
            if state.status == JobStatus.RUNNING and request.runtime_profile is not None:
                from .runtime_history import capture
                try:
                    profile_observation = capture(request,cmd,job_cwd)
                except (ValueError,TypeError,KeyError,OSError) as error:
                    state.status,state.failure_phase,state.exit_code = JobStatus.FAILED,'runtime_profile_preflight',-1
                    state.error_message = str(error)

            if source_attestation_mode not in (None, "git-clean-input"):
                state.status = JobStatus.FAILED
                state.failure_phase = "source_preflight"
                state.error_message = f"Unsupported source attestation mode: {source_attestation_mode}"
                state.exit_code = -1

            if state.status == JobStatus.RUNNING and source_attestation_mode == "git-clean-input":
                try:
                    input_path = Path(request.input_path)
                    input_artifact = self._file_artifact(input_path, recorded_path=request.input_path)
                    snapshot = self._git_source_snapshot(input_path)
                    source_attestation = {
                        "mode": source_attestation_mode,
                        "root": snapshot["root"],
                        "commit": snapshot["commit"],
                        "clean_before": snapshot["clean"],
                        "status_before": snapshot["status"],
                    }
                    if not snapshot["clean"]:
                        raise RuntimeError("attested input source is not clean")
                except Exception as exc:
                    state.status = JobStatus.FAILED
                    state.failure_phase = "source_preflight"
                    state.error_message = str(exc)
                    state.exit_code = -1

            # A confirmed probe belongs to the worker-owned, cancellable group,
            # not an untracked subprocess between taking Start and spawning it.
            controlled_probe = runtime_cmd if confirmed_offer is not None else None
            if state.status == JobStatus.RUNNING and runtime_cmd and not controlled_probe:
                try:
                    probe = subprocess.run(
                        runtime_cmd,
                        capture_output=True,
                        text=True,
                        cwd=job_cwd,
                        env=run_env,
                    )
                    runtime_identity = {
                        "command": runtime_cmd,
                        "exit_code": probe.returncode,
                        "stdout": probe.stdout,
                        "stderr": probe.stderr,
                    }
                    executable = Path(runtime_cmd[0])
                    if not executable.is_file():
                        resolved = shutil.which(runtime_cmd[0])
                        executable = Path(resolved) if resolved else executable
                    if executable.is_file():
                        runtime_identity["executable"] = self._file_artifact(executable)
                    if probe.returncode != 0:
                        raise RuntimeError(f"runtime identity command exited with code {probe.returncode}")
                except Exception as exc:
                    state.status = JobStatus.FAILED
                    state.failure_phase = "runtime_identity"
                    state.error_message = str(exc)
                    state.exit_code = runtime_identity["exit_code"] if runtime_identity else -1

            # Execute
            stdout_path = job_dir / "stdout.log"
            stderr_path = job_dir / "stderr.log"
            stdout_path.touch()
            stderr_path.touch()
            proc = None
            shutdown_exception = None
            ownership_unresolved = False
            ready_read=ready_write=None
            launch_cmd = cmd
            performance_report = None
            metal_timeout_line = None
            watchdog_auto_pause_epoch = None
            control_termination = None
            ws_at_launch = None

            if state.status == JobStatus.RUNNING:
                try:
                    from .cancellation import read_request as read_cancellation
                    if read_cancellation(job_dir, state):
                        raise RuntimeError('Cancelled before workload launch')
                    if not controlled_probe:
                        os.makedirs(request.output_dir, exist_ok=True)
                    if request.performance_window is not None:
                        # Preserve old decisions in performance-deferrals/, but never
                        # let recovery mistake one for this newly dispatched attempt.
                        (job_dir / 'performance-defer.json').unlink(missing_ok=True)
                        (job_dir / 'performance-window.json').unlink(missing_ok=True)
                    with open(stdout_path, "w") as out_f, open(stderr_path, "w") as err_f:
                        child_options={}
                        if request.cooperative_checkpoint:
                            ready_read,ready_write=os.pipe()
                            context_path=job_dir/'context.json'
                            dispatch.atomic_write(context_path,{'schema':'gpu-greenroom.job-context.v1',
                                'queue_dir':str(self.queue_dir.resolve()),'job_id':request.job_id,
                                'request_sha256':hashlib.sha256((job_dir/'request.json').read_bytes()).hexdigest(),
                                'ready_inode':os.fstat(ready_read).st_ino,'ready_device':os.fstat(ready_read).st_dev})
                            run_env['GPU_GREENROOM_CONTEXT']=str(context_path.resolve())
                            run_env['GPU_GREENROOM_READY_FD']=str(ready_read)
                            child_options['pass_fds']=(ready_read,)
                        if confirmed_offer is not None:
                            launch_cmd = performance_window.runner_command(
                                job_dir, request, cmd, job_timeout, confirmed_offer=confirmed_offer,
                                runtime_probe=controlled_probe)
                        elif request.performance_window is not None:
                            launch_cmd = performance_window.runner_command(job_dir, request, cmd, job_timeout)
                        with self._coordination_lock():
                            if read_cancellation(job_dir, state):
                                raise RuntimeError('Cancelled before workload launch')
                            control_termination = self._read_control_termination(job_dir)
                            pause_now = self._read_pause_state_locked()
                            if (
                                (control_termination and control_termination.get("action") == "panic")
                                or (pause_now and pause_now.get("contention_class") == "panic")
                            ):
                                if control_termination is None:
                                    control_termination = {
                                        "schema": TERMINATION_RECEIPT_SCHEMA,
                                        "action": "panic",
                                        "job_id": state.job_id,
                                        "requested_by": (pause_now or {}).get("owner") or "operator-panic",
                                        "reason": "Queue entered panic state during job preflight",
                                        "signal": int(signal.SIGKILL),
                                        "requested_at": time.time(),
                                    }
                                    self._write_json_atomic(
                                        job_dir / "control-termination.json",
                                        control_termination,
                                    )
                                raise _PanicPreflightAbortError(
                                    f"Aborted before workload launch by operator panic "
                                    f"({control_termination.get('requested_by')}): "
                                    f"{control_termination.get('reason')}"
                                )
                            self._write_now_playing(
                                {
                                    "active": True,
                                    "job_id": state.job_id,
                                    "job_type": state.job_type,
                                    "agent_id": request.agent_id,
                                    "repo_root": request.repo_root,
                                    "requested_route": request.route_identity,
                                    "effective_route": state.effective_route,
                                    "service_class": (state.dispatch or {}).get("service_class"),
                                    "started_at": state.started_at,
                                    "worker_pid": state.worker_pid,
                                    "child_pid": None,
                                    "child_process_group": None,
                                    "child_start_identity": None,
                                }
                            )
                            proc = subprocess.Popen(
                                launch_cmd,
                                stdout=out_f,
                                stderr=err_f,
                                cwd=job_cwd,
                                env=run_env,
                                start_new_session=True,
                                **child_options,
                            )
                            if ready_read is not None:
                                os.close(ready_read)
                                ready_read=None
                            self._owned_child = proc
                            self._owned_process_group = os.getpgid(proc.pid)
                            if self._worker_shutdown_requested:
                                raise KeyboardInterrupt
                            state.pid = proc.pid
                            state.child_pid = proc.pid
                            state.child_process_group = self._owned_process_group
                            state.child_start_identity = self._process_start_identity(proc.pid)
                            if not state.child_start_identity:
                                raise RuntimeError("could not record child process start identity")
                            state.last_observed_alive_at = time.time()
                            self._write_text_atomic(job_dir / "status.json", state.to_json())
                        ws_at_launch = self._windowserver_start_identity()
                        self._write_job_heartbeat(job_dir, state, ws_at_launch=ws_at_launch)
                        self._write_now_playing(
                            {
                                "active": True,
                                "job_id": state.job_id,
                                "job_type": state.job_type,
                                "agent_id": request.agent_id,
                                "repo_root": request.repo_root,
                                "requested_route": request.route_identity,
                                "effective_route": state.effective_route,
                                "service_class": (state.dispatch or {}).get("service_class"),
                                "started_at": state.started_at,
                                "worker_pid": state.worker_pid,
                                "child_pid": state.child_pid,
                                "child_process_group": state.child_process_group,
                                "child_start_identity": state.child_start_identity,
                            }
                        )
                        if ready_write is not None:
                            try:
                                os.write(ready_write,b'1')
                            except BrokenPipeError:
                                pass
                            os.close(ready_write)
                            ready_write=None
                        from .cancellation import wait as wait_cancellable
                        state.exit_code = wait_cancellable(self, job_dir, state, proc,
                            None if request.performance_window is not None else job_timeout)
                        if self._worker_shutdown_requested:
                            raise KeyboardInterrupt
                    metal_timeout_line = self._detect_metal_gpu_timeout(stderr_path, stdout_path)
                    if metal_timeout_line:
                        if "metal_gpu_timeout" not in state.warnings:
                            state.warnings.append("metal_gpu_timeout")
                        try:
                            pause_ack = self.pause(
                                owner="gpu-greenroom:watchdog",
                                contention_class="metal_gpu_timeout",
                            )
                            watchdog_auto_pause_epoch = pause_ack.get("epoch")
                        except Exception as pause_exc:
                            state.warnings.append(f"watchdog_pause_failed:{pause_exc}")
                    if not self._quiesce_owned_child(proc, state.child_process_group):
                        ownership_unresolved = True
                        state.status = JobStatus.RUNNING
                        state.failure_phase = "completion_quiescence_unresolved"
                        state.error_message = (
                            "Command leader exited but process-group quiescence is unresolved"
                        )
                        state.warnings.append("ownership_unknown:process_group_live")
                        dest_status = None
                    elif metal_timeout_line:
                        state.status = JobStatus.FAILED
                        state.failure_phase = "metal_gpu_timeout"
                        state.error_message = (
                            f"Metal GPU command buffer timeout (exit code {state.exit_code}): "
                            f"{metal_timeout_line}"
                        )
                        dest_status = "failed"
                    elif state.exit_code == 0:
                        state.status = JobStatus.DONE
                        dest_status = "done"
                    else:
                        control_termination = self._read_control_termination(job_dir)
                        state.status = JobStatus.FAILED
                        if (
                            control_termination
                            and control_termination.get("action") == "panic"
                        ):
                            state.failure_phase = "operator_panic"
                            state.error_message = (
                                f"Terminated by operator panic "
                                f"({control_termination.get('requested_by')}): "
                                f"{control_termination.get('reason')} "
                                f"(exit code {state.exit_code})"
                            )
                        else:
                            state.failure_phase = "execution"
                            state.error_message = f"Process exited with code {state.exit_code}"
                        dest_status = "failed"
                except subprocess.TimeoutExpired:
                    if self._quiesce_owned_child(proc, state.child_process_group):
                        metal_timeout_line = self._detect_metal_gpu_timeout(
                            stderr_path, stdout_path
                        )
                        state.status = JobStatus.FAILED
                        if metal_timeout_line:
                            state.failure_phase = "metal_gpu_timeout"
                            state.error_message = (
                                f"Job exceeded {job_timeout}s timeout after Metal GPU timeout: "
                                f"{metal_timeout_line}"
                            )
                            if "metal_gpu_timeout" not in state.warnings:
                                state.warnings.append("metal_gpu_timeout")
                            try:
                                pause_ack = self.pause(
                                    owner="gpu-greenroom:watchdog",
                                    contention_class="metal_gpu_timeout",
                                )
                                watchdog_auto_pause_epoch = pause_ack.get("epoch")
                            except Exception as pause_exc:
                                state.warnings.append(f"watchdog_pause_failed:{pause_exc}")
                        else:
                            state.failure_phase = "timeout"
                            state.error_message = f"Job exceeded {job_timeout}s timeout"
                        state.exit_code = -1
                        dest_status = "failed"
                    else:
                        ownership_unresolved = True
                        state.status = JobStatus.RUNNING
                        state.failure_phase = "timeout_quiescence_unresolved"
                        state.error_message = "Timed-out process group could not be quiesced"
                        state.warnings.append("ownership_unknown:process_group_live")
                        dest_status = None
                except KeyboardInterrupt as exc:
                    if self._quiesce_owned_child(proc, state.child_process_group):
                        state.status = JobStatus.FAILED
                        state.failure_phase = "worker_shutdown"
                        state.error_message = "Worker stopped; owned child process group quiesced"
                        state.exit_code = -1
                        dest_status = "failed"
                    else:
                        ownership_unresolved = True
                        state.status = JobStatus.RUNNING
                        state.failure_phase = "worker_shutdown_quiescence_unresolved"
                        state.error_message = (
                            "Worker stopped but process-group quiescence is unresolved"
                        )
                        state.warnings.append("ownership_unknown:process_group_live")
                        dest_status = None
                    shutdown_exception = exc
                except _PanicPreflightAbortError as exc:
                    if self._quiesce_owned_child(proc, state.child_process_group):
                        state.status = JobStatus.FAILED
                        state.failure_phase = "operator_panic"
                        state.error_message = str(exc)
                        state.exit_code = -1
                        dest_status = "failed"
                    else:
                        ownership_unresolved = True
                        state.status = JobStatus.RUNNING
                        state.failure_phase = "launch_quiescence_unresolved"
                        state.error_message = f"{exc}; process-group quiescence is unresolved"
                        state.warnings.append("ownership_unknown:process_group_live")
                        dest_status = None
                except Exception as e:
                    if self._quiesce_owned_child(proc, state.child_process_group):
                        state.status = JobStatus.FAILED
                        state.failure_phase = "launch"
                        state.error_message = str(e)
                        state.exit_code = -1
                        dest_status = "failed"
                    else:
                        ownership_unresolved = True
                        state.status = JobStatus.RUNNING
                        state.failure_phase = "launch_quiescence_unresolved"
                        state.error_message = (
                            f"{e}; process-group quiescence is unresolved"
                        )
                        state.warnings.append("ownership_unknown:process_group_live")
                        dest_status = None

            if ws_at_launch is not None:
                ws_at_end = self._windowserver_start_identity()
                if ws_at_end and ws_at_end != ws_at_launch:
                    state.correlated_windowserver_restart = True
                    if "correlated_windowserver_restart" not in state.warnings:
                        state.warnings.append("correlated_windowserver_restart")
                    try:
                        pause_ack = self.pause(
                            owner="gpu-greenroom:watchdog",
                            contention_class="windowserver_restart",
                        )
                        if watchdog_auto_pause_epoch is None:
                            watchdog_auto_pause_epoch = pause_ack.get("epoch")
                    except Exception as pause_exc:
                        state.warnings.append(f"watchdog_pause_failed:{pause_exc}")

            if request.performance_window is not None and proc is not None:
                try:
                    performance_report = performance_window.read_receipt(job_dir / 'performance-window.json', request)
                    if controlled_probe:
                        runtime_identity = performance_report.pop('runtime_identity', None)
                    if (performance_report['status'] == 'deferred' and not ownership_unresolved
                            and state.failure_phase == 'execution'
                            and state.exit_code == performance_window.DEFER_EXIT
                            and not self._worker_shutdown_requested):
                        with self._coordination_lock():
                            if read_cancellation(job_dir, state) is None:
                                self._defer_performance_job(job_dir, request, state, performance_report, effective_claimant)
                                self._write_now_playing(
                                    {
                                        "active": False,
                                        "ownership_unresolved": False,
                                        "last_job_id": state.job_id,
                                        "last_status": "deferred",
                                        "last_failure_phase": None,
                                        "finished_at": time.time(),
                                    }
                                )
                                self._owned_child = self._owned_process_group = None
                                for descriptor in (ready_read, ready_write):
                                    if descriptor is not None:
                                        os.close(descriptor)
                                return True
                    if (
                        not ownership_unresolved
                        and state.failure_phase
                        not in {'worker_shutdown', 'metal_gpu_timeout', 'operator_panic'}
                    ):
                        if performance_report['status'] not in {'complete', 'failed', 'cancelled'}:
                            state.status = JobStatus.FAILED
                            state.failure_phase = 'performance_window_interrupted'
                            state.error_message = 'Performance-window process stopped before its terminal report'
                            dest_status = 'failed'
                        elif performance_report['status'] != 'complete':
                            state.status = JobStatus.FAILED
                            state.failure_phase = ('runtime_identity' if performance_report['phase'] == 'runtime_identity'
                                                   else 'performance_window_' + performance_report['phase'])
                            state.error_message = performance_report.get('error') or 'Performance measurement cancelled before launch'
                            dest_status = 'failed'
                except (OSError, ValueError, KeyError, TypeError) as error:
                    if (
                        not ownership_unresolved
                        and state.failure_phase
                        not in {'worker_shutdown', 'metal_gpu_timeout', 'operator_panic'}
                    ):
                        state.status = JobStatus.FAILED
                        state.failure_phase = 'performance_window_receipt'
                        state.error_message = str(error)
                        state.exit_code = -1
                        dest_status = 'failed'

            self._owned_child = None
            self._owned_process_group = None

            if state.status == JobStatus.DONE and source_attestation_mode == "git-clean-input":
                try:
                    snapshot = self._git_source_snapshot(Path(request.input_path))
                    source_attestation.update({
                        "commit_after": snapshot["commit"],
                        "clean_after": snapshot["clean"],
                        "status_after": snapshot["status"],
                    })
                    if (
                        not snapshot["clean"]
                        or snapshot["root"] != source_attestation["root"]
                        or snapshot["commit"] != source_attestation["commit"]
                        or self._file_artifact(
                            Path(request.input_path), recorded_path=request.input_path
                        ) != input_artifact
                    ):
                        raise RuntimeError("attested input source changed during execution")
                except Exception as exc:
                    state.status = JobStatus.FAILED
                    state.failure_phase = "source_postflight"
                    state.error_message = str(exc)
                    state.exit_code = -1
                    dest_status = "failed"

            if profile_observation is not None:
                from .runtime_history import identity
                try:
                    profile_observation['source_unchanged'] = identity(request,request.runtime_profile) == profile_observation['key']
                except (ValueError,TypeError,KeyError,OSError) as error:
                    profile_observation['error'] = str(error)
            state.finished_at = None if ownership_unresolved else time.time()

            # Metadata must exist before terminal artifacts are hashed.
            if state.status == JobStatus.DONE:
                try:
                    self._write_metadata_sidecar(request, state)
                except Exception as exc:
                    state.status = JobStatus.FAILED
                    state.failure_phase = "metadata"
                    state.error_message = str(exc)
                    state.exit_code = -1
                    dest_status = "failed"

            if state.status == JobStatus.DONE and artifact_manifest_patterns:
                try:
                    artifact_manifest = self._terminal_artifact_manifest(
                        Path(request.output_dir), artifact_manifest_patterns
                    )
                except Exception as exc:
                    state.status = JobStatus.FAILED
                    state.failure_phase = "artifact_manifest"
                    state.error_message = str(exc)
                    state.exit_code = -1
                    dest_status = "failed"

            if source_attestation is not None and "clean_after" not in source_attestation:
                source_attestation["clean_after"] = None
                source_attestation["status_after"] = None

            self._write_text_atomic(job_dir / "status.json", state.to_json())

            for descriptor in (ready_read,ready_write):
                if descriptor is not None:
                    os.close(descriptor)

            # Write receipt with full route identity
            final_job_dir = (
                job_dir
                if ownership_unresolved
                else self.queue_dir / dest_status / state.job_id
            )
            effective_env = job_env
            if job_env and performance_window.DISABLE_NATIVE_UI in job_env:
                effective_env = dict(job_env)
                key = performance_window.DISABLE_NATIVE_UI
                if key in run_env:
                    effective_env[key] = run_env[key]
                else:
                    effective_env.pop(key)
            injected_env = {
                key: run_env[key]
                for key in (
                    "GREENROOM_JOB_ID",
                    "GPU_GREENROOM_JOB_ID",
                    "GPU_GREENROOM_QUEUE_DIR",
                    "GPU_GREENROOM_CANCEL_REQUEST",
                    "GPU_GREENROOM_CONTEXT",
                    "GPU_GREENROOM_READY_FD",
                    "GPU_GREENROOM_RESUME_CHECKPOINT",
                    performance_window.DISABLE_NATIVE_UI,
                )
                if key in run_env
            }
            execution_seconds = (
                round(max(0.0, float(state.finished_at) - float(state.started_at)), 4)
                if (state.started_at is not None and state.finished_at is not None)
                else None
            )
            receipt = {
                "job_id": state.job_id,
                "job_type": state.job_type,
                "dispatch": state.dispatch,
                "status": (
                    "ownership_unknown" if ownership_unresolved else state.status.value
                ),
                "input_path": state.input_path,
                "output_dir": state.output_dir,
                "repo_root": request.repo_root,
                "requested_route": request.route_identity,
                "effective_route": state.effective_route,
                "effective_argv": launch_cmd,
                "workload_argv": cmd,
                "performance_window": performance_report,
                "performance_window_effective_status": (
                    'interrupted' if performance_report and not ownership_unresolved
                    and performance_report['status'] in {'waiting', 'confirmed', 'running'}
                    else performance_report.get('status') if performance_report else None),
                "effective_cwd": job_cwd,
                "effective_env": effective_env,
                "injected_env": injected_env,
                "environment_inheritance": "worker-plus-overlay",
                "managed_context": run_env.get('GPU_GREENROOM_CONTEXT'),
                "managed_context_record": str(final_job_dir/'context.json') if request.cooperative_checkpoint else None,
                "reserved_environment_policy": "managed context overwritten; legacy context/ready/resume removed; native UI isolation worker-owned",
                "effective_defaults": job_defaults,
                "effective_timeout": job_timeout,
                "timeout_scope": "workload-after-operator-confirmation" if request.performance_window is not None else "command",
                "worker_pid": state.worker_pid,
                "child_pid": state.child_pid,
                "child_process_group": state.child_process_group,
                "child_start_identity": state.child_start_identity,
                "ignored_params": ignored_params if ignored_params else None,
                "submitted_at": request.submitted_at,
                "started_at": state.started_at,
                "finished_at": state.finished_at,
                "queue_wait_seconds": queue_wait_seconds,
                "execution_seconds": execution_seconds,
                "exit_code": state.exit_code,
                "failure_phase": state.failure_phase,
                "error_message": state.error_message,
                "metal_gpu_timeout": True if metal_timeout_line else None,
                "metal_gpu_timeout_signature": metal_timeout_line,
                "correlated_windowserver_restart": state.correlated_windowserver_restart,
                "watchdog_auto_pause_epoch": watchdog_auto_pause_epoch,
                "control_termination": control_termination,
                "warnings": state.warnings if state.warnings else None,
                "request_path": str(final_job_dir / "request.json"),
                "stdout_path": str(final_job_dir / "stdout.log"),
                "stderr_path": str(final_job_dir / "stderr.log"),
                "worker": effective_claimant,
                "input_artifact": input_artifact,
                "source_attestation": source_attestation,
                "runtime_identity": runtime_identity,
                "runtime_profile_observation": profile_observation,
                "artifact_manifest": artifact_manifest,
            }
            # Serialize the final decision with operator admission so an accepted
            # request cannot disappear between the last read and terminal rename.
            with self._coordination_lock():
                from .cancellation import read_request as read_cancellation
                try:
                    cancellation_record = read_cancellation(job_dir, state)
                except (ValueError, TypeError, KeyError, OSError) as error:
                    cancellation_record = None
                    receipt['cancellation_error'] = str(error)
                    if not ownership_unresolved:
                        state.status, dest_status = JobStatus.FAILED, 'failed'
                        state.failure_phase, state.error_message = 'cancellation_invalid', str(error)
                        receipt.update(status='failed', failure_phase=state.failure_phase, error_message=str(error))
                if cancellation_record:
                    receipt['cancellation'] = cancellation_record
                    from .cancellation import cancel_handoff
                    try:
                        cancel_handoff(self,job_dir,cancellation_record)
                    except (ValueError,TypeError,KeyError,OSError) as error:
                        ownership_unresolved = True
                        state.status,state.finished_at = JobStatus.RUNNING,None
                        state.failure_phase = 'cancellation_handoff_unresolved'
                        state.error_message = str(error)
                        state.warnings.append('ownership_unknown:checkpoint_handoff_unresolved')
                        final_job_dir = job_dir
                        receipt.update(status='ownership_unknown',finished_at=None,
                            failure_phase=state.failure_phase,error_message=str(error),warnings=state.warnings)
                    if not ownership_unresolved:
                        state.status = JobStatus.CANCELLED
                        state.failure_phase = 'operator_cancelled'
                        state.error_message = 'Cancelled by operator; owned process group quiesced'
                        dest_status = 'cancelled'
                        final_job_dir = self.queue_dir/dest_status/state.job_id
                        receipt.update(status='cancelled', failure_phase=state.failure_phase,
                                       error_message=state.error_message)
                for key in ('request_path', 'stdout_path', 'stderr_path', 'managed_context_record'):
                    if receipt.get(key):
                        receipt[key] = str(final_job_dir/Path(receipt[key]).name)
                from .runtime_hints import comparison
                if request.runtime_hint is not None:
                    receipt['runtime_hint'] = request.runtime_hint
                    receipt['runtime_hint_comparison'] = comparison(request.runtime_hint, receipt)
                self._write_text_atomic(job_dir/'status.json', state.to_json())
                self._write_json_atomic(job_dir / "receipt.json", receipt)
                if not ownership_unresolved:
                    self._move_job(job_dir, dest_status)
                self._write_now_playing(
                    {
                        "active": False,
                        "ownership_unresolved": ownership_unresolved,
                        "last_job_id": state.job_id,
                        "last_status": (
                            "ownership_unknown" if ownership_unresolved else state.status.value
                        ),
                        "last_failure_phase": state.failure_phase,
                        "finished_at": state.finished_at,
                    }
                )
            print(
                f"[job-end] {state.job_id} status={receipt['status']} "
                f"exit_code={state.exit_code} "
                f"exec={(execution_seconds or 0.0):.2f}s "
                f"wait={queue_wait_seconds:.2f}s",
                flush=True,
            )
            if dispatch_policy.get('runtime_history'):
                from .runtime_history import record_completion
                try:
                    record_completion(self.queue_dir,dispatch_policy['runtime_history']['index'],final_job_dir,history_generation_before)
                except Exception as error:
                    # A stale generation disables empirical Quick classification;
                    # cache failure never hides a completed workload's receipt.
                    self._write_json_atomic(self.queue_dir/'runtime-history-error.json',
                        {'job_id':request.job_id,'error':str(error),'at':time.time()})
            if request.performance_window is not None:
                performance_notice = (final_job_dir, request, receipt)
            if shutdown_exception is not None:
                raise shutdown_exception
            return True

        finally:
            # Transfer exclusion before dropping gpu.lock. This also covers
            # an accepted input that failed before leaving pending authority.
            fence = None
            try:
                if performance_notice is not None:
                    fence = performance_admission.release_fence(self.queue_dir)
            finally:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                lock_fd.close()
            try:
                self._notify_withdrawn_starts(retired)
                if performance_notice is not None:
                    try:
                        performance_window.notify_completion(*performance_notice)
                    except Exception as error:
                        print(f'Performance notification failed: {error}', file=sys.stderr)
            finally:
                if fence is not None:
                    fence.close()

    def recover_stale(self) -> list[str]:
        """Check for stale running jobs (process no longer alive) and move to failed.

        Acquires flock to prevent race with run_one().
        Returns list of recovered job IDs.
        """
        lock_fd = open(self.lock_path, "w")
        performance_notices = []
        def record_notice(job_dir, receipt):
            try:
                request = JobRequest.from_json((job_dir / 'request.json').read_text())
                if request.performance_window is not None:
                    performance_notices.append((job_dir, request, receipt))
            except (OSError, ValueError, TypeError):
                pass

        def record_unknown(job_dir, state):
            if self._pid_alive(state.worker_pid) is False:
                record_notice(job_dir, {'job_id': state.job_id, 'status': 'ownership_unknown',
                                       'finished_at': None, 'failure_phase': 'stale_recovery'})
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)

            recovered = []
            running_dir = self.queue_dir / "running"
            if not running_dir.exists():
                return recovered

            for job_dir in list(running_dir.iterdir()):
                status_file = job_dir / "status.json"
                if not status_file.exists():
                    continue
                try:
                    state = JobState.from_json(status_file.read_text())
                except (OSError, ValueError, json.JSONDecodeError):
                    continue
                if (job_dir / 'performance-defer.json').exists():
                    try:
                        request = JobRequest.from_json((job_dir / 'request.json').read_text())
                        record = self._read_performance_deferral(job_dir, request)
                        with self._coordination_lock():
                            self._apply_performance_deferral(job_dir, request, record)
                        cancelled = self.queue_dir/'cancelled'/state.job_id
                        if cancelled.exists():
                            record_notice(cancelled,json.loads((cancelled/'receipt.json').read_text()))
                            self._clear_now_playing_if_matching(
                                state.job_id,
                                last_status="cancelled",
                                last_failure_phase="operator_cancelled",
                            )
                        else:
                            self._clear_now_playing_if_matching(
                                state.job_id,
                                last_status="deferred",
                                last_failure_phase=None,
                            )
                        recovered.append(state.job_id)
                        continue
                    except (OSError, ValueError, TypeError, KeyError) as error:
                        performance_window.atomic_write(job_dir / 'deferral-error.json',
                            {'phase': 'performance-deferral-recovery', 'error': str(error), 'observed_at': time.time()})
                exact_identity = all((
                    state.child_pid,
                    state.child_process_group,
                    state.child_start_identity,
                ))
                if not exact_identity:
                    warning = "ownership_unknown:missing_exact_child_identity"
                    if warning not in state.warnings:
                        state.warnings.append(warning)
                        self._write_text_atomic(status_file, state.to_json())
                    record_unknown(job_dir, state)
                    continue

                observed_identity = self._process_start_identity(state.child_pid)
                group_alive = self._process_group_alive(state.child_process_group)
                if observed_identity:
                    if observed_identity != state.child_start_identity:
                        warning = "ownership_unknown:child_identity_changed"
                    else:
                        try:
                            observed_group = os.getpgid(state.child_pid)
                        except ProcessLookupError:
                            observed_group = None
                        if observed_group != state.child_process_group:
                            warning = "ownership_unknown:child_process_group_changed"
                        else:
                            warning = (
                                "ownership_unknown:worker_dead_child_live"
                                if self._pid_alive(state.worker_pid) is False
                                else ""
                            )
                    if warning and warning not in state.warnings:
                        state.warnings.append(warning)
                        self._write_text_atomic(status_file, state.to_json())
                    if warning:
                        record_unknown(job_dir, state)
                    continue
                if group_alive:
                    warning = "ownership_unknown:child_missing_group_live"
                    if warning not in state.warnings:
                        state.warnings.append(warning)
                        self._write_text_atomic(status_file, state.to_json())
                    record_unknown(job_dir, state)
                    continue

                try:
                    with self._coordination_lock():
                        if self._recover_cancelled_locked(job_dir,state):
                            cancelled = self.queue_dir/'cancelled'/state.job_id
                            record_notice(cancelled,json.loads((cancelled/'receipt.json').read_text()))
                            self._clear_now_playing_if_matching(
                                state.job_id,
                                last_status="cancelled",
                                last_failure_phase="operator_cancelled",
                            )
                            recovered.append(state.job_id)
                            continue
                except (OSError,ValueError,TypeError,KeyError) as error:
                    self._write_json_atomic(job_dir/'recovery-error.json',
                        {'phase':'cancellation-recovery','error':str(error),'observed_at':time.time()})
                    continue

                try:
                    request = JobRequest.from_json((job_dir / 'request.json').read_text())
                    if request.performance_window is not None:
                        report = performance_window.read_receipt(job_dir / 'performance-window.json', request)
                        if report['status'] == 'deferred':
                            with self._coordination_lock():
                                self._defer_performance_job(job_dir, request, state, report,
                                    {'recovered_by': worker_identity()})
                                self._clear_now_playing_if_matching(
                                    state.job_id,
                                    last_status="deferred",
                                    last_failure_phase=None,
                                )
                            recovered.append(state.job_id)
                            continue
                except (OSError, ValueError, TypeError, KeyError):
                    pass

                heartbeat_path = job_dir / "heartbeat.json"
                heartbeat = {}
                if heartbeat_path.is_file():
                    try:
                        heartbeat = json.loads(heartbeat_path.read_text())
                    except (OSError, ValueError):
                        heartbeat = {}
                ws_at_launch = heartbeat.get("windowserver_start_identity_at_launch")
                ws_at_recovery = self._windowserver_start_identity()
                correlated_ws = bool(
                    ws_at_launch and ws_at_recovery and ws_at_launch != ws_at_recovery
                )
                metal_timeout_line = self._detect_metal_gpu_timeout(
                    job_dir / "stderr.log", job_dir / "stdout.log"
                )

                state.status = JobStatus.FAILED
                state.finished_at = time.time()
                state.last_observed_alive_at = (
                    heartbeat.get("last_observed_alive_at") or state.started_at
                )
                state.correlated_windowserver_restart = correlated_ws
                if correlated_ws and "correlated_windowserver_restart" not in state.warnings:
                    state.warnings.append("correlated_windowserver_restart")
                if metal_timeout_line and "metal_gpu_timeout" not in state.warnings:
                    state.warnings.append("metal_gpu_timeout")
                state.failure_phase = "stale_recovery"
                state.error_message = (
                    f"Exact child {state.child_pid} and process group "
                    f"{state.child_process_group} are no longer alive"
                    + (
                        " (WindowServer restart detected between job launch and recovery)"
                        if correlated_ws
                        else ""
                    )
                )
                state.exit_code = -1
                self._write_text_atomic(status_file, state.to_json())

                watchdog_auto_pause_epoch = None
                if correlated_ws or metal_timeout_line:
                    try:
                        pause_ack = self.pause(
                            owner="gpu-greenroom:watchdog",
                            contention_class=(
                                "windowserver_restart"
                                if correlated_ws
                                else "metal_gpu_timeout"
                            ),
                        )
                        watchdog_auto_pause_epoch = pause_ack.get("epoch")
                    except Exception as pause_exc:
                        state.warnings.append(f"watchdog_pause_failed:{pause_exc}")

                receipt = {
                    "job_id": state.job_id,
                    "job_type": state.job_type,
                    "status": "failed",
                    "failure_phase": "stale_recovery",
                    "error_message": state.error_message,
                    "child_pid": state.child_pid,
                    "child_process_group": state.child_process_group,
                    "child_start_identity": state.child_start_identity,
                    "started_at": state.started_at,
                    "last_observed_alive_at": state.last_observed_alive_at,
                    "recovered_at": state.finished_at,
                    "finished_at": state.finished_at,
                    "windowserver_start_identity_at_launch": ws_at_launch,
                    "windowserver_start_identity_at_recovery": ws_at_recovery,
                    "correlated_windowserver_restart": correlated_ws,
                    "metal_gpu_timeout": True if metal_timeout_line else None,
                    "metal_gpu_timeout_signature": metal_timeout_line,
                    "watchdog_auto_pause_epoch": watchdog_auto_pause_epoch,
                    "warnings": state.warnings if state.warnings else None,
                }
                self._write_json_atomic(job_dir / "receipt.json", receipt)

                final_dir = self._move_job(job_dir, "failed")
                self._clear_now_playing_if_matching(
                    state.job_id,
                    last_status="failed",
                    last_failure_phase="stale_recovery",
                    finished_at=state.finished_at,
                )
                record_notice(final_dir, receipt)
                recovered.append(state.job_id)
            return recovered
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            lock_fd.close()
            for notice in performance_notices:
                try:
                    performance_window.notify_completion(*notice)
                except Exception as error:
                    print(f'Performance recovery notification failed: {error}', file=sys.stderr)
