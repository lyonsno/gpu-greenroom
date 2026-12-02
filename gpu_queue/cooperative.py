"""Checkpoint a finite unit and enqueue its continuation without preemption."""

import hashlib
import json
import os
from pathlib import Path
import stat
import time

from . import dispatch
from .gc import RetentionPins
from .models import JobRequest
from .queue import GPUQueue
from .models import JobState
from .cancellation import read_request as read_cancellation
from .producer_checkpoints import checkpoint_owner


def report_pause_estimate(seconds, *, checkpoint=''):
    """Report seconds until safe yield, including save/quiesce/exit overhead.

    Call before a finite unit or update when its forecast changes. None withdraws
    the forecast. This neither requests pause nor acknowledges GPU release.
    Unmanaged invocations are a no-op, like the other cooperative hooks.
    """
    from .pause_estimates import SCHEMA, valid_seconds
    if (seconds is not None and not valid_seconds(seconds)) or not isinstance(checkpoint, str):
        raise ValueError('pause estimate needs finite nonnegative seconds or None and a checkpoint label')
    context = _context()
    if context is None:
        return False
    _, job, request, state = context
    dispatch.atomic_write(job/'pause-estimate.json', {
        'schema': SCHEMA, 'job_id': request.job_id,
        'request_sha256': hashlib.sha256((job/'request.json').read_bytes()).hexdigest(),
        'started_at': state['started_at'], 'child_pid': state['child_pid'],
        'child_start_identity': state['child_start_identity'],
        'reported_at': time.time(), 'seconds': seconds, 'checkpoint': checkpoint})
    return True


def run_units(units, *, perform, quiesce, continuation, on_submitted):
    """Resume a finite JSON-described case list at completed-unit boundaries.

    ``perform`` returns a durable result descriptor. Producer callbacks own GPU
    synchronization/release and completion registration, not this loop helper.
    """
    from .cancellation import cancellation
    digest = hashlib.sha256(json.dumps(units,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    saved = load_checkpoint()
    state = saved or {'unit_list_sha256':digest,'next_unit':0,'results':[]}
    if (state.get('unit_list_sha256') != digest or type(state.get('next_unit')) is not int
            or not 0 <= state['next_unit'] <= len(units) or not isinstance(state.get('results'),list)
            or len(state['results']) != state['next_unit']):
        raise ValueError('finite-unit checkpoint does not match this batch')
    with cancellation() as stop:
        for index in range(state['next_unit'],len(units)):
            stop.checkpoint()
            result = perform(units[index])
            # Check serializability before acknowledging the unit in a handoff.
            json.dumps(result)
            state['results'].append(result)
            state['next_unit'] = index+1
            stop.checkpoint()
            if index+1 < len(units):
                yield_if_requested(save_checkpoint=lambda directory:state,quiesce=quiesce,
                    continuation=continuation,on_submitted=on_submitted)
    return state['results']


def _context():
    path=os.environ.get('GPU_GREENROOM_CONTEXT')
    if not path:
        return None
    context=json.loads(Path(path).read_text())
    if context.get('schema')!='gpu-greenroom.job-context.v1':
        raise ValueError('unsupported managed checkpoint context')
    descriptor=os.environ.pop('GPU_GREENROOM_READY_FD',None)
    if descriptor is not None:
        try:
            fd=int(descriptor)
            info=os.fstat(fd)
            if stat.S_ISFIFO(info.st_mode) and info.st_ino==context['ready_inode'] and info.st_dev==context['ready_device']:
                os.read(fd,1)
                os.close(fd)
        except OSError:
            pass
    root=Path(context['queue_dir']).resolve()
    job=root/'running'/context['job_id']
    request_bytes=(job/'request.json').read_bytes()
    state=json.loads((job/'status.json').read_text())
    request=JobRequest.from_json(request_bytes.decode())
    checkpoint_owner(request)
    if (context['job_id']!=job.name or state.get('job_id')!=job.name or state.get('status')!='running'
            or hashlib.sha256(request_bytes).hexdigest()!=context['request_sha256']
            or state.get('child_process_group')!=os.getpgrp()
            or not state.get('child_pid') or GPUQueue._process_start_identity(state['child_pid'])!=state.get('child_start_identity')
            or not request.cooperative_checkpoint):
        raise ValueError('managed checkpoint ownership or request identity is unverified')
    return GPUQueue(root),job,request,state


def load_checkpoint():
    context=_context()
    path=os.environ.get('GPU_GREENROOM_RESUME_CHECKPOINT')
    if context is None or not path:
        return None
    queue,job,request,_=context
    raw=Path(path).read_bytes()
    value=json.loads(raw)
    if (value.get('schema')!='gpu-greenroom.checkpoint.v1' or value.get('owner')!=checkpoint_owner(request)
            or value.get('queue_dir')!=str(queue.queue_dir.resolve())
            or value.get('job_id')!=request.params.get('continuation_of')
            or value.get('route_identity')!=request.route_identity):
        raise ValueError('checkpoint does not belong to this continuation')
    if hashlib.sha256(raw).hexdigest()!=request.params.get('checkpoint_sha256'):
        raise ValueError('checkpoint bytes changed after continuation submission')
    return value['payload']


def yield_if_requested(*,save_checkpoint,quiesce,continuation,on_submitted=None):
    context=_context()
    if context is None:
        return False
    queue,job,request,state=context
    if read_cancellation(job,JobState.from_json(json.dumps(state))):
        return False
    if list(queue.control_receipts_dir.glob('*-'+request.job_id+'-signal-*.json')):
        return False
    from .performance_admission import ordered
    with queue._coordination_lock():
        config=dispatch.policy(queue.queue_dir)
        pending=ordered(queue.queue_dir,config)
        pending_request, pending_digest = dispatch.read_request(pending[0][0]/'request.json') if pending else (None, None)
    quick_waiting=bool(pending and dispatch.classify(pending_request,config,request_digest=pending_digest,queue_dir=queue.queue_dir)[0]=='quick')
    hold = config.get('job_holds', {}).get(request.job_id)
    if hold and hold['request_digest'] != hashlib.sha256((job/'request.json').read_bytes()).hexdigest():
        raise ValueError('pause request identity changed')
    if not hold and not queue.is_paused() and (state.get('dispatch',{}).get('service_class')!='normal' or not quick_waiting):
        return False
    directory=queue.queue_dir/'outputs'/request.job_id/'checkpoints'
    pins=RetentionPins(queue.queue_dir)
    existing=pins.entries().get(request.job_id)
    owner = checkpoint_owner(request)
    if existing and existing.get('owner') not in (None,owner):
        raise ValueError('checkpoint output pin is owned by a different producer')
    if not existing or existing.get('until') is not None:
        pins.pin(request.job_id,owner=owner,
                 reason='Checkpoint recovery state; release explicitly after it is no longer needed')
    directory.mkdir(parents=True,exist_ok=True)
    payload=save_checkpoint(directory)
    if not isinstance(payload,dict):
        raise ValueError('save_checkpoint must return a JSON descriptor of durable saved state')
    checkpoint=directory/'checkpoint.json'
    dispatch.atomic_write(checkpoint,{'schema':'gpu-greenroom.checkpoint.v1','job_id':request.job_id,
        'queue_dir':str(queue.queue_dir.resolve()),'owner':owner,'route_identity':request.route_identity,
        'saved_at':time.time(),'payload':payload})
    if quiesce() is not True:
        return False
    next_request=continuation(checkpoint)
    if next_request is None:
        if hold:
            raise ValueError('operator pause requires a resumable continuation')
        raise SystemExit(0)
    if (not isinstance(next_request,JobRequest) or next_request.job_id==request.job_id
            or next_request.agent_id!=request.agent_id or checkpoint_owner(next_request)!=owner or next_request.repo_root!=request.repo_root
            or next_request.route_identity!=request.route_identity or next_request.command_cwd!=request.command_cwd
            or not next_request.command_argv or next_request.command_argv[0]!=request.command_argv[0]):
        raise ValueError('continuation must preserve owner, repo, route and executable identity')
    next_request.cooperative_checkpoint=True
    if next_request.command_timeout is None:
        next_request.command_timeout=request.command_timeout
    next_request.params={**next_request.params,'continuation_of':request.job_id,
                         'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    overlay=request.command_env if next_request.command_env is None else next_request.command_env
    next_request.command_env={**(overlay or {}),'GPU_GREENROOM_RESUME_CHECKPOINT':str(checkpoint.resolve())}
    validation = None
    from . import admission
    if admission.CAPABILITY in request.required_worker_capabilities:
        parent_validation = json.loads((job/'validation.json').read_text())
        admission.assert_current(request, parent_validation)
        if parent_validation.get('preflight') and 'preflight_spec' not in parent_validation:
            raise ValueError('prepared checkpoint lacks the original successor preflight specification')
        validation = admission.validate(queue, next_request, parent_validation.get('preflight_spec'))
        next_request.params[admission.DIGEST_PARAM] = admission.digest(validation)
    with queue._coordination_lock():
        if read_cancellation(job,JobState.from_json(json.dumps(state))):
            return False
        if queue.get_job(next_request.job_id) is not None:
            raise ValueError('continuation job identity is already in use')
        stage=queue.submit(next_request,_staged=True,validation=validation)
    prepared_request_sha=hashlib.sha256((stage/'request.json').read_bytes()).hexdigest()
    prepared_state_sha=hashlib.sha256((stage/'status.json').read_bytes()).hexdigest()
    try:
        if on_submitted:
            on_submitted(next_request)
    except BaseException as error:
        dispatch.atomic_write(stage/'registration-failure.json',{'status':'failed','error':repr(error),'at':time.time()})
        raise
    commit={'schema':'gpu-greenroom.checkpoint-handoff.v2','status':'committed',
        'job_id':request.job_id,'next_job_id':next_request.job_id,'checkpoint':str(checkpoint.resolve()),
        'next_request_sha256':prepared_request_sha,'next_state_sha256':prepared_state_sha,
        'registration':'callback-returned' if on_submitted else 'not-requested',
        'quiescence_authority':'producer-confirmed; worker verifies process-group exit','submitted_at':time.time()}
    dispatch.atomic_write(stage/'checkpoint-handoff.json',commit)
    dispatch.atomic_write(job/'checkpoint-handoff.json',commit)
    queue.publish_continuation(stage)
    raise SystemExit(0)
