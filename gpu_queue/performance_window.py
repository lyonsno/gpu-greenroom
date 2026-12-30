"""Native operator confirmation before performance-sensitive commands."""

import argparse
import ctypes
import fcntl
import hashlib
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

CAPABILITY = 'performance-window.v1'
SCHEMA = 'gpu-greenroom.performance-window.v1'
DEFER_EXIT = 75
# macOS SDK mach/message.h; observed on the effective CoreFoundation receive path.
MACH_RCV_TIMED_OUT = 0x10004003


def delay_seconds(minutes):
    if isinstance(minutes, bool):
        raise ValueError('Reminder delay must be a positive number of minutes')
    seconds = float(minutes) * 60
    if not math.isfinite(seconds) or seconds <= 0 or not math.isfinite(time.time() + seconds):
        raise ValueError('Reminder delay must be a positive finite number of minutes')
    return seconds


def atomic_write(path, value):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        parent = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


def decision(job_dir, attempt_id, *, job_id=None):
    if not isinstance(attempt_id, str) or not re.fullmatch(r'[a-f0-9]{32}', attempt_id):
        raise ValueError('invalid performance attempt')
    path = Path(job_dir)/f'performance-decision-{attempt_id}.json'
    try:
        value = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    if (not isinstance(value,dict) or value.get('attempt_id') != attempt_id
            or not isinstance(value.get('action'),str) or value['action'] not in {'start','defer','cancel'}
            or value.get('schema') != 'gpu-greenroom.performance-decision.v1'
            or not isinstance(value.get('job_id'),str) or not value['job_id']
            or (job_id is not None and value['job_id'] != job_id)
            or not isinstance(value.get('request_id'),str) or not re.fullmatch(r'[A-Za-z0-9_-]+',value['request_id'])
            or not isinstance(value.get('source'),str) or not value['source']
            or type(value.get('decided_at')) not in (int,float) or not math.isfinite(value['decided_at'])):
        raise ValueError('invalid performance decision receipt')
    if ('request_digest' in value or 'started_at' in value) and (
            not isinstance(value.get('request_digest'),str) or not re.fullmatch(r'[a-f0-9]{64}',value['request_digest'])
            or type(value.get('started_at')) not in (int,float) or not math.isfinite(value['started_at'])):
        raise ValueError('invalid saved decision attempt binding')
    expected = attempt_binding(job_dir,attempt_id,job_id=job_id)
    if expected and any(value.get(key) != field for key,field in expected.items()):
        raise ValueError('saved decision conflicts with original request or execution attempt')
    if value['action'] == 'defer':
        if type(value.get('defer_minutes')) not in (int,float):
            raise ValueError('invalid saved deferral delay')
        delay_seconds(value['defer_minutes'])
    return value


def attempt_binding(job_dir, attempt_id, *, job_id=None):
    """The worker's launch record retains original authority after a deferral clears start time."""
    job_dir = Path(job_dir)
    if not any((job_dir/name).exists() for name in ('request.json','status.json','performance-launch.json')):
        return None  # Standalone unit/CPU invocations have no queued execution authority.
    try:
        launch = json.loads((job_dir/'performance-launch.json').read_text())
        request_bytes = (job_dir/'request.json').read_bytes()
        request = json.loads(request_bytes)
        state = json.loads((job_dir/'status.json').read_text())
    except (OSError,ValueError) as error:
        raise ValueError('original performance attempt binding unavailable') from error
    if (not all(isinstance(v,dict) for v in (launch,request,state))
            or launch.get('schema') != SCHEMA or launch.get('attempt_id') != attempt_id
            or launch.get('job_id') != request.get('job_id') or launch.get('job_id') != state.get('job_id')
            or (job_id is not None and launch.get('job_id') != job_id)
            or launch.get('request_digest') != hashlib.sha256(request_bytes).hexdigest()
            or type(launch.get('started_at')) not in (int,float) or not math.isfinite(launch['started_at'])
            or state.get('status') not in {'running','deferred','done','failed','cancelled'}
            or (state.get('status')=='running' and state.get('started_at') != launch['started_at'])
            or (state.get('started_at') is not None and state['started_at'] != launch['started_at'])):
        raise ValueError('original performance request or execution attempt conflicts')
    return {key:launch[key] for key in ('request_digest','started_at')}


def decide(job_dir, *, attempt_id, request_id, action, source, defer_minutes=5):
    """First valid native or web response wins; execution still belongs to the worker."""
    if (not isinstance(request_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]+',request_id)
            or action not in {'start','defer','cancel'} or not isinstance(source,str) or not source):
        raise ValueError('invalid performance decision')
    if action == 'defer':
        delay_seconds(defer_minutes)
    job_dir = Path(job_dir)
    with (job_dir/'.performance-decision.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        report = json.loads((job_dir/'performance-window.json').read_text())
        if not isinstance(report,dict) or not isinstance(report.get('job_id'),str) or not report['job_id']:
            raise ValueError('invalid performance request receipt')
        if report.get('attempt_id') != attempt_id:
            raise ValueError('performance attempt changed; refresh')
        binding = attempt_binding(job_dir,attempt_id,job_id=report['job_id'])
        previous = decision(job_dir,attempt_id,job_id=report['job_id'])
        if previous:
            return previous
        if report.get('status') != 'waiting' or report.get('workload_started') is not False:
            raise ValueError('performance attempt is no longer waiting')
        value = {'schema':'gpu-greenroom.performance-decision.v1', 'job_id':report['job_id'],
                 'attempt_id':attempt_id, 'request_id':request_id, 'action':action,
                 'source':source, 'decided_at':time.time(),
                 **({'defer_minutes':float(defer_minutes)} if action=='defer' else {})}
        if binding:
            value.update(binding)
        atomic_write(job_dir/f'performance-decision-{attempt_id}.json',value)
        return value


def answer_from_decision(value):
    return {'defer_minutes':value['defer_minutes']} if value['action']=='defer' else value['action']=='start'


DISABLE_NATIVE_UI = 'GPU_GREENROOM_DISABLE_NATIVE_UI'


def inherit_ui_isolation(env):
    # Test isolation belongs to the parent, never to a job manifest.
    env.pop(DISABLE_NATIVE_UI, None)
    if os.environ.get(DISABLE_NATIVE_UI) == '1':
        env[DISABLE_NATIVE_UI] = '1'


def _notification_library():
    if os.environ.get(DISABLE_NATIVE_UI) == '1':
        raise RuntimeError('Greenroom native UI disabled for this process')
    return ctypes.CDLL('/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation')


def _native_prompt(spec, error_message=None, *, check_answer=None):
    if sys.platform != 'darwin':
        raise RuntimeError('Native performance confirmation requires the macOS console')
    cf = _notification_library()
    cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    cf.CFStringCreateWithCString.restype = ctypes.c_void_p
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    cf.CFDictionaryCreateMutable.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]
    cf.CFDictionaryCreateMutable.restype = ctypes.c_void_p
    cf.CFDictionarySetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    cf.CFArrayCreate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_long, ctypes.c_void_p]
    cf.CFArrayCreate.restype = ctypes.c_void_p
    cf.CFUserNotificationCreate.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_void_p]
    cf.CFUserNotificationCreate.restype = ctypes.c_void_p
    cf.CFUserNotificationReceiveResponse.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.POINTER(ctypes.c_ulong)]
    cf.CFUserNotificationReceiveResponse.restype = ctypes.c_int32
    cf.CFUserNotificationCancel.argtypes = [ctypes.c_void_p]
    cf.CFUserNotificationCancel.restype = ctypes.c_int32
    cf.CFUserNotificationGetResponseValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long]
    cf.CFUserNotificationGetResponseValue.restype = ctypes.c_void_p
    cf.CFStringGetLength.argtypes = [ctypes.c_void_p]
    cf.CFStringGetLength.restype = ctypes.c_long
    cf.CFStringGetMaximumSizeForEncoding.argtypes = [ctypes.c_long, ctypes.c_uint32]
    cf.CFStringGetMaximumSizeForEncoding.restype = ctypes.c_long
    cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long, ctypes.c_uint32]
    cf.CFStringGetCString.restype = ctypes.c_bool
    message = (
        'Please quit Chrome, or stop live rendering and other GPU-heavy activity before continuing. '
        'The command has not started. Keep competing activity stopped until this run finishes.\n\n'
        f"Job: {spec['job_id']}\nOwner: {spec.get('owner') or 'not recorded'}\n"
        f"Route: {spec['route']}\n{spec['reason']}\n\n"
        'Need Chrome a little longer? Remind me later lets other queued work proceed. '
        'The measurement will ask again after your chosen delay; it will not start automatically. '
        'Confirmation does not verify GPU quietness.')
    if error_message:
        message += '\n\n' + error_message
    if spec.get('parked'):
        message = (
            'You can keep using Chrome while you decide. Stop competing GPU activity just before Start. '
            'Only an accepted Start asks you to keep the machine quiet until the result. '
            'If this offer disappears before you answer, keep working.\n\n'
            f"Job: {spec['job_id']}\nOwner: {spec.get('owner') or 'not recorded'}\n"
            f"Route: {spec['route']}\n{spec['reason']}\n\n"
            'Dismiss leaves this request in Greenroom for you to start or cancel. '
            'Remind me later keeps your place and asks again. Other jobs can run meanwhile.')
        if error_message:
            message += '\n\n' + error_message
    if spec.get('attention_url'):
        message = (f"Job: {spec['job_id']}\nOwner: {spec.get('owner') or 'not recorded'}\n\n"
                   f"{spec['reason']}\n\nAn owner notice was saved first; Greenroom shows its delivery status. This alert does not stop the job. "
                   'Greenroom has the current report and pause/owner controls.')
    values = []
    notification = None
    settled = False
    native_path = (Path(spec['receipt_path']).parent/f"performance-native-{spec['attempt_id']}.json"
                   if spec.get('receipt_path') and spec.get('attempt_id') else None)
    def native_record(status, **fields):
        if native_path:
            atomic_write(native_path,{'schema':'gpu-greenroom.native-prompt.v1','job_id':spec['job_id'],
                'attempt_id':spec['attempt_id'],'status':status,'at':time.time(),**fields})
    def keep(value):
        if not value:
            raise RuntimeError('Could not construct native performance confirmation')
        values.append(value)
        return value
    def key(name):
        return ctypes.c_void_p.in_dll(cf, 'kCFUserNotification' + name + 'Key').value
    def string(text):
        return keep(cf.CFStringCreateWithCString(None, text.encode('utf-8'), 0x08000100))
    try:
        dictionary = keep(cf.CFDictionaryCreateMutable(None, 0, None, None))
        fields = (
                ('AlertHeader', 'Greenroom: performance measurement'), ('AlertMessage', message),
                ('DefaultButtonTitle', 'Dismiss' if spec.get('parked') else 'Cancel run'),
                ('AlternateButtonTitle', 'Start measurement'),
                ('OtherButtonTitle', 'Remind me later'), ('TextFieldTitles', 'Remind me in (minutes)'),
                ('TextFieldValues', '5'))
        if spec.get('admission_error'):
            fields = (('AlertHeader', 'Greenroom: decision not applied'),
                      ('AlertMessage', f"{error_message}\n\nJob: {spec['job_id']}\nCheck the request in Greenroom."),
                      ('DefaultButtonTitle', 'Dismiss'))
        elif spec.get('attention_url'):
            fields = (('AlertHeader','Greenroom: runtime needs attention'),('AlertMessage',message),
                      ('DefaultButtonTitle','Dismiss popup'),('AlternateButtonTitle','Open Greenroom'))
        for name, text in fields:
            value = string(text)
            if name.startswith('TextField'):
                value = keep(cf.CFArrayCreate(None, (ctypes.c_void_p * 1)(value), 1, None))
            cf.CFDictionarySetValue(dictionary, key(name), value)
        error = ctypes.c_int32()
        notification = keep(cf.CFUserNotificationCreate(None, 0, 2, ctypes.byref(error), dictionary))
        if error.value:
            raise OSError(error.value, 'Native performance confirmation failed')
        native_record('created',backend='CoreFoundation.CFUserNotificationCreate')
        response = ctypes.c_ulong(3)
        while True:
            if check_answer and check_answer():
                if spec.get('withdrawn') and not spec.get('admission_error'):
                    # Change this dialog in place. This passive message lasts one
                    # attention refresh, not a new prompt or a deadline to answer.
                    cf.CFUserNotificationUpdate.argtypes = [ctypes.c_void_p, ctypes.c_double,
                                                            ctypes.c_ulong, ctypes.c_void_p]
                    cf.CFUserNotificationUpdate.restype = ctypes.c_int32
                    info = keep(cf.CFDictionaryCreateMutable(None, 0, None, None))
                    for name, text in (
                            ('AlertHeader', 'Greenroom: keep working'),
                            ('AlertMessage', f"Job {spec['job_id']} did not start. You can keep using Chrome. "
                                             "Check Greenroom for the current job status."),
                            ('DefaultButtonTitle', 'OK')):
                        cf.CFDictionarySetValue(info, key(name), string(text))
                    code = cf.CFUserNotificationUpdate(notification, 0, 1, info)
                    if code:
                        raise OSError(code, 'Could not update withdrawn performance prompt')
                    if cf.CFUserNotificationReceiveResponse(notification, 5, ctypes.byref(response)) == 0:
                        settled = True
                        return None
                code = cf.CFUserNotificationCancel(notification)
                if code:
                    raise OSError(code,'Could not dismiss settled attention notification')
                settled = True
                return False
            if spec.get('receipt_path') and spec.get('attempt_id'):
                accepted = decision(Path(spec['receipt_path']).parent,spec['attempt_id'],job_id=spec['job_id'])
                if accepted:
                    code = cf.CFUserNotificationCancel(notification)
                    if code:
                        raise OSError(code,'Could not dismiss answered performance notification')
                    settled = True
                    native_record('dismissed-after-shared-decision',cancel_result=code,
                                  decision_request_id=accepted['request_id'])
                    return answer_from_decision(accepted)
            # This bounds a blocking receive, not the operator's response window.
            code = cf.CFUserNotificationReceiveResponse(notification, .25 if spec.get('receipt_path') or check_answer else 0,
                                                       ctypes.byref(response))
            if code == 0:
                settled = True
                native_record('native-response',response_flags=response.value)
                break
            if code != MACH_RCV_TIMED_OUT or not (spec.get('receipt_path') or check_answer):
                raise OSError(code, 'Native performance response failed')
        if spec.get('admission_error'):
            return None
        if response.value == 2:
            value = cf.CFUserNotificationGetResponseValue(notification, key('TextFieldValues'), 0)
            if not value:
                raise ValueError('Reminder delay was not returned by macOS')
            size = cf.CFStringGetMaximumSizeForEncoding(cf.CFStringGetLength(value), 0x08000100) + 1
            buffer = ctypes.create_string_buffer(size)
            if not cf.CFStringGetCString(value, buffer, size, 0x08000100):
                raise ValueError('Could not read reminder delay')
            return {'defer_minutes': buffer.value.decode('utf-8')}
        if spec.get('parked') and response.value != 1:
            return None
        return response.value == 1
    finally:
        if notification and not settled:
            cf.CFUserNotificationCancel(notification)
        for value in reversed(values):
            cf.CFRelease(value)


def native_dialog(spec):
    error_message = None
    while True:
        answer = _native_prompt(spec, error_message)
        if isinstance(answer, dict):
            try:
                delay_seconds(answer['defer_minutes'])
            except (ValueError, TypeError, OverflowError):
                error_message = 'Please enter a positive number of minutes, for example 5 or 2.5.'
                continue
        return answer


def native_notice(title, message, level):
    if sys.platform != 'darwin':
        raise RuntimeError('Native performance notification requires the macOS console')
    cf = _notification_library()
    cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    cf.CFStringCreateWithCString.restype = ctypes.c_void_p
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    cf.CFUserNotificationDisplayNotice.argtypes = [
        ctypes.c_double, ctypes.c_ulong, *([ctypes.c_void_p] * 6)]
    cf.CFUserNotificationDisplayNotice.restype = ctypes.c_int32
    values = []
    try:
        for text in (title, message, 'OK'):
            value = cf.CFStringCreateWithCString(None, text.encode('utf-8'), 0x08000100)
            if not value:
                raise RuntimeError('Could not construct native performance notification')
            values.append(value)
        # The one-way API returns without waiting for dismissal.
        error = cf.CFUserNotificationDisplayNotice(0, level, None, None, None, *values)
        if error:
            raise OSError(error, 'Native performance notification failed')
    finally:
        for value in values:
            cf.CFRelease(value)


def notify_completion(job_dir, request, receipt):
    if receipt.get('job_id') != request.job_id:
        raise ValueError('Performance notification job identity conflicts')
    finished = receipt.get('finished_at')
    phase = receipt.get('failure_phase')
    confirmed = (receipt.get('status') in {'done', 'failed', 'cancelled'}
                 and type(finished) in (int, float) and math.isfinite(finished) and finished > 0
                 and (phase is None or (isinstance(phase, str) and not phase.endswith('_quiescence_unresolved'))))
    if not confirmed:
        outcome, level = 'cleanup uncertain', 0
        detail = ('Some processes may still be running. Cleanup is not confirmed; '
                  'do not treat this as an end-of-window or GPU-free notice.')
    else:
        outcome = ('finished' if receipt['status'] == 'done' else
                   'cancelled' if (receipt['status'] == 'cancelled'
                                  or (receipt.get('performance_window') or {}).get('status') == 'cancelled') else
                   'interrupted' if phase in {'worker_shutdown', 'stale_recovery', 'performance_window_interrupted'}
                   else 'failed')
        level = 1 if outcome == 'finished' else 2
        detail = ("This job's processes have stopped. Its performance window has ended. "
                  'Other measurements may request their own window; this does not certify GPU quietness.')
        if phase == 'validation-invalidated' and receipt.get('execution_started') is False:
            detail = ('The measurement did not start because its inputs failed validation. '
                      'You no longer need to keep the machine quiet for this job.')
    path = Path(job_dir) / ('performance-completion-notice.json' if confirmed else 'performance-ownership-warning.json')
    report = {'schema': 'gpu-greenroom.performance-notification.v1', 'job_id': request.job_id,
              'owner': request.agent_id, 'route': request.route_identity or request.job_type,
              'reason': request.performance_window, 'outcome': outcome, 'failure_phase': phase,
              'quiescence': 'confirmed' if confirmed else 'unknown', 'status': 'submission-unknown',
              'requested_at': time.time(), 'backend': 'CoreFoundation.CFUserNotificationDisplayNotice',
              'human_observation': 'unverified', 'quietness_proved': False}
    try:
        with path.open('x') as stream:
            json.dump(report, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        return {'status': 'already-attempted', 'receipt_path': str(path)}
    message = (f"Job: {request.job_id}\nOwner: {request.agent_id or 'not recorded'}\n"
               f"Route: {report['route']}\nOutcome: {outcome}\n"
               f"{request.performance_window}\n\n{detail}")
    if phase:
        message += f'\nFailure phase: {phase}'
    try:
        native_notice('Greenroom: measurement ' + outcome, message, level)
        report['status'] = 'submitted'
    except Exception as error:
        report.update(status='failed', error=str(error))
    report['finished_at'] = time.time()
    atomic_write(path, report)
    return report


def runner_command(job_dir, request, argv, timeout, *, confirmed_offer=None, runtime_probe=None):
    spec = {'schema': SCHEMA, 'job_id': request.job_id, 'owner': request.agent_id,
            'route': request.route_identity or request.job_type, 'reason': request.performance_window,
            'argv': argv, 'timeout': timeout, 'attempt_id': uuid.uuid4().hex,
            'receipt_path': str((job_dir / 'performance-window.json').resolve())}
    spec['request_digest'] = hashlib.sha256((job_dir/'request.json').read_bytes()).hexdigest()
    spec['started_at'] = json.loads((job_dir/'status.json').read_text())['started_at']
    if confirmed_offer is not None:
        spec['attempt_id'] = confirmed_offer['attempt_id']
        spec['confirmed_offer'] = confirmed_offer
        if runtime_probe:
            spec['runtime_probe'] = runtime_probe
            spec['output_dir'] = os.path.abspath(request.output_dir)
    validation_path = job_dir / 'validation.json'
    if 'command-preflight.v1' in request.required_worker_capabilities or validation_path.exists():
        spec['validation'] = json.loads(validation_path.read_text())
        spec['request'] = json.loads(request.to_json())
    path = job_dir / 'performance-launch.json'
    atomic_write(path, spec)
    return [sys.executable, str(Path(__file__).resolve()), '--launch', str(path.resolve())]


class _CancelledBeforeLaunch(Exception):
    pass


class _LaunchInvalidated(ValueError):
    pass


def _spawn(spec, argv, *, validated_stamp=None, **options):
    """Commit each queued spawn under the same authority as Cancel and Panic."""
    if 'started_at' not in spec:  # Standalone, not a worker invocation.
        return subprocess.Popen(argv, **options)

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from gpu_queue import cancellation
    from gpu_queue.models import JobState, JobStatus
    from gpu_queue.queue import GPUQueue

    job = Path(spec['receipt_path']).parent
    queue = GPUQueue(job.parent.parent)
    with queue._coordination_lock():
        state = JobState.from_json((job/'status.json').read_text())
        if (job != queue.queue_dir/'running'/spec['job_id']
                or state.status != JobStatus.RUNNING or state.child_pid != os.getpid()
                or attempt_binding(job, spec['attempt_id'], job_id=spec['job_id']) != {
                    'started_at': spec['started_at'], 'request_digest': spec['request_digest']}):
            raise ValueError('performance runner no longer owns this launch')
        if cancellation.read_request(job, state):
            raise _CancelledBeforeLaunch('Cancelled before measurement launch')
        if ((queue._read_control_termination(job) or {}).get('action') == 'panic'
                or (queue._read_pause_state_locked() or {}).get('contention_class') == 'panic'):
            raise _CancelledBeforeLaunch('Emergency stop before measurement launch')
        if spec.get('confirmed_offer') is not None:
            # Hash before waiting, then verify the same files and command are
            # still present under launch authority. This isn't a filesystem lock.
            from gpu_queue import admission
            try:
                binding = spec['confirmed_offer']['launch']
                admission.check_launch(job, binding)
                if (admission.directory_identity('.') != binding.get('directory_identity')
                        or admission.input_stamp(job) != validated_stamp):
                    raise ValueError('validated input changed while waiting for launch')
            except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
                raise _LaunchInvalidated(str(error)) from error
        return subprocess.Popen(argv, **options)


def run(spec, *, prompt=None):
    spec = {**spec, 'attempt_id':spec.get('attempt_id') or uuid.uuid4().hex}
    path = Path(spec['receipt_path'])
    offer = spec.get('confirmed_offer')
    report = {'schema': SCHEMA, 'job_id': spec['job_id'], 'owner': spec['owner'],
              'route': spec['route'], 'reason': spec['reason'], 'status': 'waiting',
              'phase': 'operator-confirmation', 'requested_at': time.time(),
              'backend': 'CoreFoundation.CFUserNotificationCreate',
              'decision_protocol': 'parked.v1' if offer is not None else 'shared.v1',
              'attempt_id': spec.get('attempt_id') or uuid.uuid4().hex,
              'quietness_proved': False, 'authority': 'operator-acknowledgement-only',
              'workload_started': False, 'workload_argv': spec['argv']}
    try:
        if offer is not None:
            report['phase'] = 'performance-admission'
        atomic_write(path, report)
        binding = attempt_binding(path.parent,spec['attempt_id'],job_id=spec['job_id'])
        if binding and any(spec.get(key) != field for key,field in binding.items()):
            raise ValueError('runner invocation conflicts with original execution attempt')
        if offer is not None:
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
            from gpu_queue.performance_admission import read_offer
            if not binding or read_offer(path.parent, digest=binding['request_digest']) != offer:
                raise ValueError('parked confirmation conflicts with the exact launched request')
            accepted = offer.get('decision') or {}
            if accepted.get('action') != 'start' or offer['attempt_id'] != spec['attempt_id']:
                raise ValueError('parked performance attempt has no exact Start answer')
            report['requested_at'] = offer['offered_at']
        else:
            accepted = decision(path.parent,spec['attempt_id'],job_id=spec['job_id'])
            answer = answer_from_decision(accepted) if accepted else (prompt or native_dialog)(spec)
            accepted = decide(path.parent, attempt_id=spec['attempt_id'],request_id=uuid.uuid4().hex,
                              action='defer' if isinstance(answer,dict) and 'defer_minutes' in answer else
                                     'start' if answer is True else 'cancel', source='native',
                              defer_minutes=answer.get('defer_minutes',5) if isinstance(answer,dict) else 5)
        answer = answer_from_decision(accepted)
        report['decision'] = accepted
        if isinstance(answer, dict) and 'defer_minutes' in answer:
            seconds = delay_seconds(answer['defer_minutes'])
            finished = time.time()
            report.update(status='deferred', finished_at=finished, defer_seconds=seconds,
                          deferred_until=finished + seconds, operator_wait_seconds=finished - report['requested_at'])
            atomic_write(path, report)
            return DEFER_EXIT
        if answer is not True:
            report.update(status='cancelled', finished_at=time.time())
            report['operator_wait_seconds'] = report['finished_at'] - report['requested_at']
            atomic_write(path, report)
            return 125
        report.update(status='confirmed', confirmed_at=accepted['decided_at'] if offer else time.time())
        report['operator_wait_seconds'] = report['confirmed_at'] - report['requested_at']
        atomic_write(path, report)
        report.update(phase='validation-invalidated')
        atomic_write(path, report)
        if 'validation' in spec:
            # The native dialog may stay open while an owner edits the source.
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
            from gpu_queue import admission
            from gpu_queue.models import JobRequest
            admission.assert_current(JobRequest.from_json(json.dumps(spec['request'])), spec['validation'])
        validated_stamp = None
        if offer is not None:
            from gpu_queue import admission
            binding = offer['launch']

            def validate_target():
                from gpu_queue.models import JobRequest
                request = JobRequest.from_json((path.parent/'request.json').read_text())
                admission.check_program(spec['argv'], binding)
                return admission.assert_pending(path.parent, request)

            validated_stamp = validate_target()
            if 'probe_executable' in binding:
                from gpu_queue.queue import GPUQueue
                probe = spec['runtime_probe']
                if probe[0] != binding['probe_executable']:
                    raise ValueError('registered runtime probe changed before launch')
                report.update(phase='runtime_identity', probe_started_at=time.time())
                atomic_write(path, report)
                # The caller's timeout applies to each command independently.
                # An unlimited probe remains stoppable via the owned group.
                result = _spawn(spec, probe, validated_stamp=validated_stamp,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                try:
                    stdout, stderr = result.communicate(timeout=spec['timeout'])
                except subprocess.TimeoutExpired:
                    result.kill()
                    result.wait()
                    raise
                report['runtime_identity'] = {
                    'command':probe, 'exit_code':result.returncode, 'stdout':stdout,
                    'stderr':stderr, 'executable':GPUQueue._file_artifact(Path(probe[0]))}
                if result.returncode:
                    report.update(status='failed', error=f'runtime identity command exited with code {result.returncode}',
                                  finished_at=time.time(), exit_code=result.returncode)
                    atomic_write(path, report)
                    return result.returncode if result.returncode > 0 else 128 - result.returncode
                report['phase'] = 'validation-invalidated'
                validated_stamp = validate_target()
                os.makedirs(spec['output_dir'], exist_ok=True)
        report.update(phase='launch')
        atomic_write(path, report)
        # Stay in the worker-owned process group so its Stop/shutdown still owns every child.
        ready = os.environ.get('GPU_GREENROOM_READY_FD')
        options = {'pass_fds': (int(ready),)} if ready is not None else {}
        started = time.monotonic()
        child = _spawn(spec, spec['argv'], validated_stamp=validated_stamp, **options)
        report.update(status='running', phase='execution', workload_started=True,
                      workload_pid=child.pid, workload_started_at=time.time())
        atomic_write(path, report)
        try:
            code = child.wait(timeout=spec['timeout'])
        except subprocess.TimeoutExpired:
            # The worker quiesces this entire group before releasing its execution lock.
            report.update(status='failed', phase='timeout', error='Command exceeded its execution timeout',
                          finished_at=time.time(), command_wall_seconds=time.monotonic() - started, exit_code=124)
            atomic_write(path, report)
            return 124
        report.update(status='complete' if code == 0 else 'failed', exit_code=code,
                      finished_at=time.time(), command_wall_seconds=time.monotonic() - started)
        if code != 0:
            report['error'] = f'Command exited with code {code}'
        atomic_write(path, report)
        return code if code >= 0 else 128 - code
    except _CancelledBeforeLaunch as error:
        report.update(status='cancelled', phase='before-launch', error=str(error), finished_at=time.time())
        atomic_write(path, report)
        return 125
    except Exception as error:
        if isinstance(error, _LaunchInvalidated):
            report['phase'] = 'validation-invalidated'
        report.update(status='failed', error=str(error), finished_at=time.time())
        if 'confirmed_at' not in report:
            report['operator_wait_seconds'] = report['finished_at'] - report['requested_at']
        atomic_write(path, report)
        return 125


def read_receipt(path, request):
    value = json.loads(Path(path).read_text())
    if (not isinstance(value, dict) or value.get('schema') != SCHEMA
            or value.get('job_id') != request.job_id or value.get('reason') != request.performance_window
            or value.get('owner') != request.agent_id
            or value.get('route') != (request.route_identity or request.job_type)
            or value.get('quietness_proved') is not False
            or value.get('authority') != 'operator-acknowledgement-only'
            or value.get('status') not in {'waiting', 'confirmed', 'running', 'complete', 'cancelled', 'failed', 'deferred'}):
        raise ValueError('Performance-window receipt identity or status conflicts')
    if value['status'] == 'deferred' and (
            value.get('workload_started') is not False or value.get('phase') != 'operator-confirmation'
            or not isinstance(value.get('attempt_id'), str) or len(value['attempt_id']) != 32
            or any(c not in '0123456789abcdef' for c in value['attempt_id'])
            or not all(type(value.get(key)) in (float, int) and math.isfinite(value[key]) and value[key] >= 0
                       for key in ('defer_seconds', 'finished_at', 'deferred_until', 'operator_wait_seconds'))
            or value['defer_seconds'] <= 0
            or value['deferred_until'] != value['finished_at'] + value['defer_seconds']
            or 'workload_pid' in value or 'confirmed_at' in value):
        raise ValueError('Performance deferral lacks a valid delay and unstarted-workload evidence')
    if value['status'] == 'complete' and (
            value.get('workload_started') is not True or value.get('exit_code') != 0
            or value.get('phase') != 'execution'
            or not all(type(value.get(key)) in (float, int) and math.isfinite(value[key]) and value[key] >= 0
                       for key in ('operator_wait_seconds', 'command_wall_seconds', 'confirmed_at', 'workload_started_at', 'finished_at'))):
        raise ValueError('Performance-window completion lacks confirmed execution evidence')
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--launch', required=True)
    args = parser.parse_args()
    sys.exit(run(json.loads(Path(args.launch).read_text())))
