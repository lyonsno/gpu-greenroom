import errno
import json
from pathlib import Path
import subprocess
import sys
import threading
from unittest.mock import Mock

from gpu_queue import dispatch, job_controls, operator_attention
from gpu_queue.smoke_delivery import SmokeDelivery


def disk_full():
    return OSError(errno.ENOSPC, "fixture disk full")


def run_inline(monkeypatch, between_cycles):
    stop = Mock()
    stop.is_set.side_effect = lambda: stop.wait.call_count >= len(between_cycles)
    stop.wait.side_effect = lambda _: between_cycles[stop.wait.call_count - 1]()
    monkeypatch.setattr(threading, "Event", lambda: stop)
    monkeypatch.setattr(threading, "Thread", lambda *, target, args=(), **kw:
                        Mock(start=lambda: target(*args)))


def test_attention_recovers_without_freshening_stale_data_or_losing_alert(tmp_path, monkeypatch):
    from gpu_queue import operator_server

    path = tmp_path / "operator-attention.json"
    root = tmp_path / "operator-attention"
    item_id = "a" * 64
    alert = root / (item_id + ".json")
    url = "http://127.0.0.1:8766/"
    state = {"jobs": []}
    previous = operator_attention.snapshot(tmp_path, state, url, now=1)
    dispatch.atomic_write(path, previous)
    dispatch.atomic_write(alert, {})
    value = operator_attention.snapshot(tmp_path, state, url, now=2)
    value["items"] = [{"id": item_id, "kind": "runtime-overrun", "status": "waiting",
                       "title": "Overrun", "target_url": url, "job_id": "one", "summary": "Overrun"}]
    monkeypatch.setattr(operator_server, "queue_snapshot", Mock(return_value=state))
    monkeypatch.setattr(operator_attention, "snapshot", Mock(return_value=value))
    prompt = Mock(return_value=False)
    monkeypatch.setattr(operator_attention.performance_window, "_native_prompt", prompt)
    original_write = dispatch.atomic_write
    cycle = 0

    def write(target, payload):
        target = Path(target)
        if (cycle == 0 and target.name in {path.name, "operator-attention-health.json"}
                or cycle == 1 and target == alert):
            raise disk_full()
        original_write(target, payload)

    def advance():
        nonlocal cycle
        if cycle == 0:
            assert json.loads(path.read_text()) == previous
        if cycle < 2:
            assert json.loads(alert.read_text()) == {}
            prompt.assert_not_called()
        cycle += 1

    monkeypatch.setattr(dispatch, "atomic_write", write)
    run_inline(monkeypatch, [advance] * 4)
    operator_attention.start(tmp_path, url)
    assert json.loads(path.read_text()) == value
    assert json.loads(alert.read_text())["notice_attempted_at"] > 0
    prompt.assert_called_once()


def test_feedback_recovers_by_status_after_delivery_receipt_write_fails(tmp_path, monkeypatch):
    path = tmp_path / "job-feedback" / "one.json"
    dispatch.atomic_write(path, {"schema": "gpu-greenroom.job-feedback.v1", "event_id": "one",
        "job_id": "job", "request_digest": "a" * 64, "text": "Overrun",
        "target_diaulos": "owner", "status": "saved"})
    operations = []

    def adapter(argv, **kwargs):
        operations.append(json.loads(kwargs["input"])["operation"])
        return subprocess.CompletedProcess(argv, 0, '{"event_id":"one","status":"queued"}', "")

    original_write = dispatch.atomic_write

    def write(target, payload):
        if operations == ["deliver"] and (target.name == "job-feedback-health.json"
                or target == path and payload["status"] in {"queued", "uncertain"}):
            raise disk_full()
        original_write(target, payload)

    def check_unsettled():
        assert json.loads(path.read_text())["status"] == "sending"

    monkeypatch.setattr(subprocess, "run", adapter)
    monkeypatch.setattr(dispatch, "atomic_write", write)
    run_inline(monkeypatch, [check_unsettled, lambda: None, lambda: None])
    job_controls.start_feedback(tmp_path, sys.executable)
    assert operations == ["deliver", "status"]
    assert json.loads(path.read_text())["status"] == "queued"


def test_smoke_loop_retries_when_its_diagnostic_write_also_fails(tmp_path, monkeypatch):
    delivery = SmokeDelivery(Mock(directory=tmp_path / "requests"))
    run_once = Mock(side_effect=[disk_full(), None])
    monkeypatch.setattr(delivery, "run_once", run_once)
    original_write = dispatch.atomic_write

    def write(target, payload):
        if target.name == "health.json":
            raise disk_full()
        original_write(target, payload)

    monkeypatch.setattr(dispatch, "atomic_write", write)
    monkeypatch.setattr("gpu_queue.smoke_delivery.atomic_write", write)
    run_inline(monkeypatch, [lambda: None, lambda: None])
    delivery.start()
    assert run_once.call_count == 2
