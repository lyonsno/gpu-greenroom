"""FIFO admission tickets for work executed by an external page or process.

Workers leave these tickets pending. The requesting client polls queued_claim;
only the head ticket can exchange its queue position for an external lease.
The done receipt concerns admission, never completion of the external workload.
"""

import fcntl
import hashlib
import json
import math
import os
import re
import time

from . import dispatch
from .models import ExternalLease, JobRequest, JobState, JobStatus, LeaseStatus

JOB_TYPE = "external-lease-admission"
WARM_PAUSE_REASON = "checkpoint fenced; external model parked"
# Intentionally absent from every worker's advertised capabilities. This also
# keeps existing capability-aware workers from consuming a client's ticket.
CLIENT_CAPABILITY = "client-claimed-external-lease.v1"


def _identity(lease_id):
    if not isinstance(lease_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", lease_id):
        raise ValueError("queued admission needs a safe explicit lease id")
    return "external-" + lease_id


def _cancellation(queue, lease_id):
    return queue.queue_dir / "external-admission-cancellations" / (lease_id + ".json")


def _assert_admission_identity_locked(queue, lease_id, job_id):
    current = queue._read_lease_locked()
    historical = queue._read_lease_history_locked(lease_id)
    bound = current if current is not None and current.lease_id == lease_id else historical
    receipt = queue.lease_receipts_dir / f"{lease_id}-claim.json"
    if historical is not None and historical.admission_job_id != job_id:
        raise ValueError("lease ids must be unique; cannot reuse a historical claim")
    if queue._lease_id_has_receipt_locked(lease_id) or bound is not None:
        claim = (json.loads(receipt.read_text()) if receipt.exists() else
                 {"admission_job_id": bound.admission_job_id} if bound is not None else {})
        if claim.get("admission_job_id") != job_id:
            raise ValueError("lease ids must be unique; queued admission cannot reuse an earlier claim")


def _record_claim(queue, lease):
    queue._write_receipt_locked(queue.lease_receipts_dir, lease.lease_id + "-claim.json", {
        **json.loads(lease.to_json()), "transition": "queued_claim",
    })


def _finish(queue, request, lease):
    directory = queue.queue_dir / "pending" / request.job_id
    if not directory.exists():
        return
    now = lease.claimed_at
    config = dispatch.policy(queue.queue_dir)
    raw_request, request_digest = dispatch.read_request(directory / "request.json")
    service_class, basis = dispatch.classify(raw_request, config, request_digest=request_digest, queue_dir=queue.queue_dir)
    state = JobState.from_json((directory / "status.json").read_text())
    state.status = JobStatus.DONE
    state.started_at = state.finished_at = now
    state.exit_code = 0
    state.effective_route = lease.effective_route
    state.dispatch = {"mode": config["mode"], "service_class": service_class,
                      "policy_epoch": config.get("epoch"), "eligibility_basis": basis}
    if request.job_id in config.get("job_overrides", {}):
        state.dispatch["operator_override"] = config["job_overrides"][request.job_id]
    dispatch.atomic_write(directory / "status.json", json.loads(state.to_json()))
    dispatch.atomic_write(directory / "receipt.json", {
        "schema": "gpu-greenroom.external-admission.v1", "job_id": request.job_id,
        "status": "done", "scope": "external-lease-admission-only", "inference_completed": False,
        "lease_id": lease.lease_id, "effective_route": lease.effective_route,
        "queue_dir": str(queue.queue_dir), "admitted_at": now,
        "submitted_at": request.submitted_at, "queue_wait_seconds": now - request.submitted_at,
        "holder_pid": lease.pid, "dispatch": state.dispatch,
    })
    if config["mode"] == "two-class":
        dispatch.atomic_write(queue.queue_dir / "dispatch-state.json", {
            "schema": "gpu-greenroom.dispatch-state.v1", "last_class": service_class,
            "job_id": request.job_id, "policy_epoch": config.get("epoch"), "claimed_at": now,
        })
    queue._move_job(directory, "done")


def queued_claim(queue, *, lease_id, warm_pause=False, **identity):
    """Idempotently enqueue and attempt admission without waiting in the CLI."""
    job_id = _identity(lease_id)
    if type(warm_pause) is not bool:
        raise ValueError("warm_pause must be a boolean")
    if warm_pause and not re.fullmatch(r"[A-Za-z0-9_-]+", lease_id):
        raise ValueError("warm pause needs a lease id supported by operator job controls")
    if warm_pause and (not identity.get("supports_checkpoints") or not identity.get("process_group")):
        raise ValueError("warm pause needs checkpoint support and an observable process group")
    for field in ("owner", "agent_id", "repo_root", "effective_route", "backend", "device", "profile"):
        if not isinstance(identity.get(field), str) or not identity[field].strip():
            raise ValueError(f"queued admission needs {field}")
    ttl = identity.get("ttl_seconds", 300.0)
    if type(ttl) not in (int, float) or not math.isfinite(ttl) or ttl <= 0:
        raise ValueError("lease TTL must be positive and finite")
    with queue._coordination_lock():
        _assert_admission_identity_locked(queue, lease_id, job_id)
    external = {"lease_id": lease_id, **identity}
    if warm_pause:
        external["warm_pause"] = True
    request = JobRequest(job_type=JOB_TYPE, input_path="", job_id=job_id,
        agent_id=identity["agent_id"], repo_root=identity["repo_root"], route_identity=identity["effective_route"],
        params={"external_lease": external}, service_class="normal",
        required_worker_capabilities=[CLIENT_CAPABILITY])
    directory = queue.submit(request)
    request = JobRequest.from_json((directory / "request.json").read_text())
    lock_fd = queue._try_execution_lock()
    try:
        with queue._coordination_lock():
            state = queue.get_job(job_id)
            try:
                _assert_admission_identity_locked(queue, lease_id, job_id)
            except ValueError as error:
                directory = queue.queue_dir / "pending" / job_id
                if directory.exists():
                    state.status = JobStatus.FAILED
                    state.finished_at = time.time()
                    state.failure_phase = "external_admission_identity"
                    state.error_message = str(error)
                    dispatch.atomic_write(directory / "status.json", json.loads(state.to_json()))
                    dispatch.atomic_write(directory / "receipt.json", {
                        "status": "failed", "scope": "external-lease-admission-only",
                        "failure_phase": state.failure_phase, "error": str(error),
                        "lease_id": lease_id, "job_id": job_id, "inference_completed": False,
                    })
                    queue._move_job(directory, "failed")
                raise
            if _cancellation(queue, lease_id).exists() or state.status == JobStatus.CANCELLED:
                directory = queue.queue_dir / "pending" / job_id
                if directory.exists():
                    state.status = JobStatus.CANCELLED
                    state.finished_at = time.time()
                    dispatch.atomic_write(directory / "status.json", json.loads(state.to_json()))
                    queue._move_job(directory, "cancelled")
                return {"status": "cancelled", "jobId": job_id}
            current = queue._refresh_lease_observation_locked()
            historical = queue._read_lease_history_locked(lease_id)
            if historical is not None and (current is None or current.lease_id != lease_id):
                if historical.lifecycle_state not in (LeaseStatus.RELEASED, LeaseStatus.HANDOFF):
                    raise RuntimeError("historical admission is not settled; recovery required")
                if not (queue.lease_receipts_dir / f"{lease_id}-claim.json").exists():
                    _record_claim(queue, historical)
                _finish(queue, request, historical)
                return {"status": historical.lifecycle_state.value, "jobId": job_id, "leaseId": lease_id}
            if current and current.lease_id == lease_id:
                if not (queue.lease_receipts_dir / f"{lease_id}-claim.json").exists():
                    _record_claim(queue, current)
                # Admission happened even if the holder subsequently settled or
                # lost authority before the client's response was recovered.
                _finish(queue, request, current)
                if current.lifecycle_state == LeaseStatus.ACTIVE:
                    # Recover a lost response or a crash between lease creation
                    # and the admission receipt. Never start a second lease.
                    return {"status": "held", "jobId": job_id, "leaseId": lease_id, "ttlSeconds": current.ttl_seconds}
                return {"status": current.lifecycle_state.value, "jobId": job_id, "leaseId": lease_id}
            if state.status != JobStatus.PENDING:
                return {"status": state.status.value, "jobId": job_id}
            order = dispatch.pending_order(queue.queue_dir)
            ids = [path.name for path in order]
            if job_id not in ids:
                return {"status": "waiting", "jobId": job_id, "position": None, "ahead": [],
                        "queueHeld": True, "reason": "operator queue hold", "queueDir": str(queue.queue_dir)}
            running = sorted(path.name for path in (queue.queue_dir / "running").iterdir())
            blocked = current and current.lifecycle_state != LeaseStatus.RELEASED
            if lock_fd is None or queue.is_paused() or running or blocked or ids[0] != job_id:
                return {"status": "waiting", "jobId": job_id, "position": ids.index(job_id) + 1,
                    "ahead": ids[:ids.index(job_id)], "heldBy": ([current.owner] if blocked else running),
                    "paused": queue.is_paused(), "queueDir": str(queue.queue_dir)}
            now = time.time()
            queue._assert_new_lease_id_locked(lease_id)
            start_identity = queue._capture_lease_start_identity(identity.get("pid"), identity.get("process_group"))
            lease = ExternalLease(lease_id=lease_id, **identity, process_start_identity=start_identity,
                                  admission_job_id=job_id, claimed_at=now, renewed_at=now)
            queue._write_lease_locked(lease)
            _record_claim(queue, lease)
            queue._emit_event_locked("lease_claim", lease_id, {"owner": lease.owner, "admission_job_id": job_id})
            _finish(queue, request, lease)
            return {"status": "held", "jobId": job_id, "leaseId": lease_id, "ttlSeconds": lease.ttl_seconds}
    finally:
        if lock_fd is not None:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            lock_fd.close()


def withdraw(queue, *, lease_id):
    """Withdraw only before the client starts execution, including a lost grant.

The caller must know that its external workload has not started. Once running,
normal lease release requires the caller's positive settlement evidence.
"""
    job_id = _identity(lease_id)
    with queue._coordination_lock():
        dispatch.atomic_write(_cancellation(queue, lease_id), {
            "lease_id": lease_id, "job_id": job_id, "cancelled_at": time.time(),
            "quiescence_authority": "caller-confirms-external-work-not-started",
        })
        directory = queue.queue_dir / "pending" / job_id
        if directory.exists():
            state = JobState.from_json((directory / "status.json").read_text())
            state.status = JobStatus.CANCELLED
            state.finished_at = time.time()
            dispatch.atomic_write(directory / "status.json", json.loads(state.to_json()))
            queue._move_job(directory, "cancelled")
        lease = queue._refresh_lease_observation_locked()
        held = lease and lease.lease_id == lease_id and lease.lifecycle_state != LeaseStatus.RELEASED
    if held:
        queue.release_lease(lease_id, released_by="admission-client", reason="request withdrawn before external execution")
    return {"status": "cancelled", "jobId": job_id}


def warm_ticket(request):
    if request.job_type != JOB_TYPE:
        return False
    identity = request.params.get("external_lease") if isinstance(request.params, dict) else None
    if not isinstance(identity, dict) or type(identity.get("warm_pause", False)) is not bool:
        raise ValueError("invalid external lease warm-pause contract")
    if not identity.get("warm_pause"):
        return False
    lease_id = identity.get("lease_id")
    if request.job_id != _identity(lease_id) or not re.fullmatch(r"[A-Za-z0-9_-]+", lease_id):
        raise ValueError("warm admission ticket identity changed")
    return True


def warm_control(root, request, digest, state, config, current):
    """Project a live or parked external lease from its completed admission ticket."""
    if state.status != JobStatus.DONE or not warm_ticket(request):
        return None
    lease_id = request.params["external_lease"]["lease_id"]
    if current is not None and current.lease_id == lease_id:
        lease = current
    else:
        history = root / "leases" / "history" / (hashlib.sha256(lease_id.encode()).hexdigest() + ".json")
        try:
            lease = ExternalLease.from_json(history.read_text())
        except FileNotFoundError as error:
            raise ValueError("warm admission lease history is unavailable") from error
    if (lease.lease_id != lease_id or lease.admission_job_id != request.job_id
            or lease.claimed_at != state.started_at):
        raise ValueError("warm admission and lease identity disagree")
    hold = config.get("job_holds", {}).get(request.job_id)
    if hold and hold["request_digest"] != digest:
        raise ValueError("warm pause request identity changed")
    if current is lease and lease.lifecycle_state == LeaseStatus.ACTIVE:
        phase = "pause-requested" if hold else "running"
    elif hold and lease.release_reason == WARM_PAUSE_REASON and lease.released_at is not None:
        phase = "paused"
    elif hold and lease.lifecycle_state == LeaseStatus.OWNERSHIP_UNKNOWN:
        phase = "lost"
    else:
        return None
    from .queue import GPUQueue

    if phase != "lost":
        try:
            same_group = os.getpgid(lease.pid) == lease.process_group
        except (OSError, TypeError):
            same_group = False
        if not same_group or not lease.process_start_identity or GPUQueue._process_start_identity(lease.pid) != lease.process_start_identity:
            phase = "lost"
    return {
        "job_id": request.job_id, "lease_id": lease_id, "request_digest": digest,
        "status": state.status.value, "started_at": state.started_at, "phase": phase,
        "owner": lease.owner, "route": lease.effective_route,
    }


def warm_controls(root, config, current):
    holds = config.get("job_holds", {})
    ids = set(holds)
    current_job_id = current.admission_job_id if current else None
    if current_job_id:
        ids.add(current_job_id)
    controls = []
    for job_id in sorted(j for j in ids if j.startswith("external-")):
        path = root / "done" / job_id
        try:
            raw, digest = dispatch.read_request(path / "request.json")
            hold = holds.get(job_id)
            if hold is not None and hold["request_digest"] != digest:
                raise ValueError("warm pause request identity changed")
            request = JobRequest.from_json(json.dumps(raw))
            if not warm_ticket(request):
                if hold is not None:
                    raise ValueError("held external admission no longer declares warm pause")
                continue
            state = JobState.from_json((path / "status.json").read_text())
            if request.job_id != job_id or state.job_id != job_id or state.status != JobStatus.DONE:
                raise ValueError("warm admission ticket identity or state changed")
            control = warm_control(root, request, digest, state, config, current)
            if control:
                controls.append(control)
        except FileNotFoundError:
            if job_id in holds or job_id == current_job_id:
                controls.append({"job_id": job_id, "phase": "unverified", "error": "warm admission record is missing"})
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            controls.append({"job_id": job_id, "phase": "unverified", "error": str(error)})
    return controls


def warm_pause_requested(queue, lease_id):
    """Read the exact operator hold for an admitted external warm segment."""
    job_id = _identity(lease_id)
    with queue._coordination_lock():
        config = dispatch.policy(queue.queue_dir)
        hold = config.get("job_holds", {}).get(job_id)
        if hold:
            raw, digest = dispatch.read_request(queue.queue_dir / "done" / job_id / "request.json")
            if (hold["request_digest"] != digest or raw["job_id"] != job_id
                    or raw.get("params", {}).get("external_lease", {}).get("warm_pause") is not True):
                raise ValueError("warm pause request identity changed")
        return hold is not None
