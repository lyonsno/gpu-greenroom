"""Persistent operator attention and advisory runtime escalation, never a mutex."""

from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import threading
import time
import uuid
from urllib.parse import urlparse

from . import dispatch, lease_controls, performance_admission, performance_window

SCHEMA = 'gpu-greenroom.operator-attention.v1'
FRESH_SECONDS = performance_admission.DECISION_FRESH_SECONDS
OWNER_GRACE_SECONDS = 300


def stamp(value):
    return datetime.fromtimestamp(value,timezone.utc).isoformat().replace('+00:00','Z')


def number(value):
    return type(value) in (int,float) and math.isfinite(value) and value >= 0


def validate(value):
    if not isinstance(value,dict) or value.get('schema') != SCHEMA:
        raise ValueError('attention snapshot must be a supported object')
    def date(field):
        raw=value.get(field)
        if not isinstance(raw,str):
            raise ValueError('attention observation/deadline missing')
        parsed=datetime.fromisoformat(raw.replace('Z','+00:00'))
        if parsed.tzinfo is None:
            raise ValueError('attention timestamps require an explicit timezone')
        return parsed.timestamp()
    if date('valid_until') < date('observed_at'):
        raise ValueError('attention deadline predates observation')
    def url(raw):
        if not isinstance(raw,str):
            raise ValueError('attention URL missing')
        parsed=urlparse(raw)
        if (parsed.scheme not in {'http','https'} or not parsed.hostname or parsed.username or parsed.password
                or any(c.isspace() for c in raw)):
            raise ValueError('attention URL must be an absolute HTTP(S) address')
        parsed.port  # Validate explicit port syntax as well.
    url(value.get('monitor_url'))
    if not isinstance(value.get('queue_dir'),str) or not Path(value['queue_dir']).is_absolute():
        raise ValueError('attention queue identity missing')
    queue=value.get('queue')
    if not isinstance(queue,dict) or any(type(queue.get(k)) is not int or queue[k]<0 for k in ('running','waiting')):
        raise ValueError('attention queue counts missing or invalid')
    if not isinstance(value.get('items'),list):
        raise ValueError('attention items missing')
    ids=set()
    for item in value['items']:
        if not isinstance(item,dict) or any(not isinstance(item.get(k),str) or not item[k] for k in ('id','title','status')):
            raise ValueError('invalid attention item')
        if item['id'] in ids:
            raise ValueError('duplicate attention identity')
        ids.add(item['id'])
        url(item.get('target_url'))
    if not isinstance(value.get('errors',[]),list) or any(not isinstance(e,str) for e in value.get('errors',[])):
        raise ValueError('invalid attention diagnostics')
    return value


def attempt_key(row):
    return hashlib.sha256(json.dumps([row['job_id'],row['request_digest'],row['started_at']],
                                     separators=(',',':')).encode()).hexdigest()


def load(path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def progress(root, *, job_id, request_digest, started_at, note, remaining_seconds):
    """Source-linked owner report, not proof of progress or quiescence."""
    from .queue import GPUQueue
    if (not isinstance(job_id,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',job_id)
            or not isinstance(note,str) or not note.strip() or not number(remaining_seconds)):
        raise ValueError('progress requires job identity, a note and finite remaining seconds')
    queue = GPUQueue(root)
    with queue._coordination_lock():
        path = queue.queue_dir/'running'/job_id
        request,digest = dispatch.read_request(path/'request.json')
        state = load(path/'status.json')
        if (digest != request_digest or state.get('status') != 'running'
                or state.get('started_at') != started_at or state.get('job_id') != job_id):
            raise ValueError('progress attempt changed; refresh')
        value = {'schema':'gpu-greenroom.runtime-progress.v1','job_id':job_id,
                 'request_digest':digest,'started_at':started_at,'owner':request.get('agent_id'),
                 'reported_at':time.time(),'remaining_seconds':remaining_seconds,'note':note,
                 'authority':'owner-reported; not verified progress'}
        dispatch.atomic_write(path/'runtime-progress.json',value)
        return value


def snapshot(root, state, monitor_url, *, now=None):
    root = Path(root)
    now = time.time() if now is None else now
    items = []
    errors = []
    directory = root/'operator-attention'
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'update.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rows=list(state['jobs'])
        observed_ids={row['job_id'] for row in rows}
        for job_id in state.get('running_job_ids',[]):
            if job_id not in observed_ids:
                rows.append({'job_id':job_id,'containment_status':'running','consistent':False,
                             'record_error':'Running containment omitted from job observations'})
        for row in rows:
            diagnostics=[str(row[k]) for k in ('record_error','performance_window_error','runtime_hint_error') if row.get(k)]
            if row.get('containment_status')=='running' and not row.get('consistent'):
                diagnostics.append('running containment has inconsistent state')
            if (row.get('containment_status') or row.get('status'))=='running' and not row.get('request_digest'):
                diagnostics.append('required running request identity missing or unreadable')
            if (row.get('status')=='running' and row.get('performance_window_reason')
                    and not row.get('performance_window') and not row.get('performance_window_error')
                    and not number(row.get('performance_start_accepted_at'))):
                diagnostics.append('required performance receipt missing')
            if diagnostics:
                errors.extend(f'{row["job_id"]}: {message}' for message in diagnostics)
                items.append({'id':'unverified-'+row['job_id'],'job_id':row['job_id'],
                              'kind':'unverified','status':'unverified','title':'Job state unverified',
                              'summary':'; '.join(diagnostics),'target_url':monitor_url+'#job-'+row['job_id']})
                continue
            if not row.get('consistent') or not row.get('request_digest'):
                continue
            job_id = row['job_id']
            perf = row.get('performance_window')
            base = {'job_id':job_id,'agent_id':row.get('agent_id'),
                    'target_url':monitor_url+'#job-'+job_id}
            offer = row.get('performance_offer') or {}
            if row.get('status') == 'pending' and offer.get('status') == 'waiting':
                attempt = offer['attempt_id']
                items.append({**base,'id':'performance-offer-'+attempt,'title':'Confirm performance window',
                    'summary':(row.get('performance_window_reason') or '') + (
                        ' Start runs a runtime check before measurement.' if offer.get('runtime_probe') else '')
                        + f' Worker pickup within {FRESH_SECONDS}s of Start or a new confirmation is required.',
                    'missed_pickup':offer.get('missed_pickup', False),
                    'route':row.get('requested_route'),
                    'kind':'performance-confirmation','status':'waiting','attempt_id':attempt,
                    'request_digest':row['request_digest'],'decision_protocol':'parked.v1',
                    'offered_at':offer['offered_at'],'web_action':True})
                continue
            if row.get('status') != 'running':
                continue
            if perf and perf.get('status') == 'waiting' and perf.get('decision_protocol') != 'parked.v1':
                # Older runners cannot consume a web decision. Still surface their wait honestly.
                items.append({**base,'id':'performance-'+job_id,'title':'Confirm performance window',
                              'summary':row.get('performance_window_reason'), 'kind':'performance-confirmation',
                              'status':'waiting','attempt_id':perf.get('attempt_id'),
                              'web_action':perf.get('decision_protocol') == 'shared.v1'})
                continue
            accepted = row.get('performance_start_accepted_at')
            preparing = number(accepted) and (not perf or (
                perf.get('status') in {'waiting', 'confirmed'} and perf.get('workload_started') is False))
            probe = (perf and perf.get('status') == 'confirmed'
                     and perf.get('phase') == 'runtime_identity' and perf.get('workload_started') is False)
            startup = preparing or probe
            if not startup and row.get('performance_window_reason') and (not perf or perf.get('status') != 'running'):
                continue
            if startup:
                start = accepted if preparing else perf.get('probe_started_at')
            else:
                start = perf.get('workload_started_at') if perf else row.get('started_at')
            if not number(start) or now < start:
                continue
            expected = None if startup else (row.get('runtime_hint') or {}).get('expected_seconds')
            if not startup and (not number(expected) or expected <= 0):
                continue
            key = attempt_key(row)
            if startup:
                # Acknowledging startup must not silence a later execution overrun.
                key = hashlib.sha256(('startup:' + key).encode()).hexdigest()
            path = directory/(key+'.json')
            record = load(path,{})
            try:
                report = load(root/'running'/job_id/'runtime-progress.json',{})
                if not isinstance(report,dict):
                    raise ValueError('progress report is not an object')
            except (ValueError,OSError) as error:
                report = {}
                errors.append(f'{job_id}: progress unverified: {error}')
            valid_report = (report.get('schema') == 'gpu-greenroom.runtime-progress.v1'
                and report.get('request_digest') == row['request_digest']
                and report.get('job_id') == job_id and report.get('started_at') == row.get('started_at')
                and number(report.get('reported_at')) and start <= report['reported_at'] <= now
                and number(report.get('remaining_seconds')) and isinstance(report.get('note'),str))
            # The usual 120s reporting allowance, not a deadline to terminate.
            deadline = start + (120 if startup else max(expected*3, expected+120))
            if valid_report:
                deadline = max(deadline, report['reported_at']+report['remaining_seconds']+120)
            if now <= deadline:
                continue
            summary = (f'{now-start:.0f}s in startup; no measurement receipt yet.' if preparing and not perf else
                       f'{now-start:.0f}s in startup; measurement has not started.' if startup else
                       f'{now-start:.0f}s execution; {expected:g}s estimate. Progress unverified.')
            if not record:
                event_id = hashlib.sha256(('runtime-overrun'+key).encode()).hexdigest()
                record = {'schema':'gpu-greenroom.runtime-attention.v1',**base,'id':key,
                          'first_detected_at':now,'expected_seconds':expected,'started_at':row['started_at'],
                          'request_digest':row['request_digest'],'event_id':event_id}
                dispatch.atomic_write(path,record)
            event_path = root/'job-feedback'/(record['event_id']+'.json')
            if not event_path.exists():
                dispatch.atomic_write(event_path,{'schema':'gpu-greenroom.job-feedback.v1',
                    'event_id':record['event_id'],'job_id':job_id,'request_digest':row['request_digest'],
                    'target_diaulos':row.get('agent_id'),'kind':'runtime-overrun','status':'saved','created_at':now,
                    'text':(f'Greenroom runtime check: {job_id}. {summary} Excludes performance confirmation wait. '
                            'Please inspect progress or failure, then report a revised remaining time with '
                            f'gpu-greenroom --queue-dir {shlex.quote(str(root))} attention-report --job-id {job_id} '
                            f'--request-digest {row["request_digest"]} --started-at {row["started_at"]} '
                            '--remaining-seconds SECONDS --note "what is happening". '
                            'This is advisory, not a stop request. No acknowledgement-only reply is needed.')})
            event = load(event_path,{})
            if now - record['first_detected_at'] < OWNER_GRACE_SECONDS:
                continue
            items.append({**base,'id':key,'kind':'runtime-overrun',
                          'title':'Check measurement startup' if startup else 'Job exceeded its estimate',
                          'status':'watching' if record.get('acknowledged_at') else 'waiting',
                          'summary':summary,
                          'owner_delivery':event.get('status','unavailable'),
                          'owner_report':report if valid_report else None})
    # Smoke request records remain their own action authority; links lead to those existing controls.
    from .smoke_requests import SmokeRequests
    smoke_snapshot = SmokeRequests(root/'smoke-requests').snapshot()
    errors.extend(smoke_snapshot.get('errors',[]))
    for item in smoke_snapshot['items']:
        phase = item.get('display',{}).get('phase')
        if phase in {'awaiting-start','operator-needed','awaiting-response'} and not item.get('response'):
            request = item['request']
            items.append({'id':'smoke-'+request['id'],'title':request.get('title') or 'Operator smoke',
                          'kind':'smoke','status':'waiting','target_url':monitor_url+'#smoke-'+request['id']})
    return {'schema':SCHEMA,'observed_at':stamp(now),'valid_until':stamp(now if errors else now+FRESH_SECONDS),
            'monitor_url':monitor_url,'queue_dir':str(root.resolve()),
            'measurement_window':state.get('measurement_window'),
            'queue':{'running':sum((j.get('containment_status') or j.get('status'))=='running' for j in rows),
                     'waiting':sum((j.get('containment_status') or j.get('status')) in {'pending','deferred'} for j in rows),
                     'paused':state.get('paused')},'items':items,'errors':errors}


def acknowledge(root, item_id):
    if not isinstance(item_id,str) or not re.fullmatch(r'[a-f0-9]{64}',item_id):
        raise ValueError('invalid runtime attention identity')
    path = Path(root)/'operator-attention'/(item_id+'.json')
    with (path.parent/'update.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        record = load(path)
        if not record or record.get('id') != item_id:
            raise ValueError('runtime attention no longer exists')
        record.setdefault('acknowledged_at',time.time())
        dispatch.atomic_write(path,record)
        return record


def start(root, monitor_url, *, notices=True):
    """One inexpensive service loop, also running while every browser is closed."""
    from .operator_server import queue_snapshot
    from .queue import GPUQueue
    root = Path(root)
    stop = threading.Event()
    popups = set()
    def popup(item):
        path = root/'operator-attention'/(item['id']+'.json')
        def settled():
            record = load(path,{})
            active = load(root/'operator-attention.json',{}).get('items',[])
            return bool(record.get('acknowledged_at') or not any(i['id']==item['id'] for i in active) or stop.is_set())
        try:
            result = performance_window._native_prompt({
                'job_id':item['job_id'],'owner':item.get('agent_id'),'route':'Runtime attention',
                'reason':item['summary'],'attention_url':item['target_url']},check_answer=settled)
            if result is True and not settled():
                import subprocess
                subprocess.run(['open',item['target_url']],check=True)
        except Exception as error:
            dispatch.atomic_write(path.with_suffix('.notice.json'),{'error':str(error),'at':time.time()})
    def parked_popup(item):
        path = root/'pending'/item['job_id']
        marker = root/'operator-attention'/(item['id']+'.notice.json')
        withdrawn = False

        def matches(offer):
            return (offer and offer.get('attempt_id') == item['attempt_id']
                    and offer.get('request_digest') == item['request_digest']
                    and offer.get('job_id') == item['job_id'])

        def shared_answer():
            # A web answer may have dispatched, finished or been retired while
            # the native response was returning. Match the displayed attempt.
            with GPUQueue(root)._coordination_lock():
                for state in ('pending', 'running', 'done', 'failed', 'cancelled'):
                    job = root/state/item['job_id']
                    for candidate in (job/performance_admission.OFFER,
                                      job/'performance-offers'/(item['attempt_id']+'.json')):
                        offer = load(candidate)
                        if matches(offer):
                            return offer.get('decision', {}).get('action')
            return None

        def current():
            if stop.is_set() or dispatch.policy(root)['schema'] != dispatch.PERFORMANCE_SCHEMA:
                return False
            offer = load(path/performance_admission.OFFER)
            return matches(offer) and 'decision' not in offer

        def rejection_settled():
            if stop.is_set() or shared_answer() == 'start':
                return True
            # A rejection is local to the displayed attempt. Do not hold
            # the native prompt slot against a successor or its execution.
            if performance_admission.measurement_window(root)['phase'] != 'idle':
                return True
            _, next_offer = performance_admission.plan(root, dispatch.policy(root))
            return next_offer is not None and (next_offer != path or not current())

        def settled(*, already_open=True):
            nonlocal withdrawn
            if withdrawn:
                return True
            if current():
                _, actionable = performance_admission.plan(root, dispatch.policy(root))
                if actionable == path and performance_admission.can_prompt(
                        root, running=any((root/'running').iterdir()), paused=(root/'paused').exists(),
                        lease_blocker=lease_controls.observe(root)[1], already_open=already_open):
                    return False
            if not shared_answer():
                withdrawn = True
                spec['withdrawn'] = True
            return True

        spec = {'job_id':item['job_id'], 'owner':item.get('agent_id'),
                'route':item.get('route') or 'Measurement', 'reason':item['summary'], 'parked':True}
        message = None
        try:
            while not settled(already_open=False):
                reply = performance_window._native_prompt(spec, message, check_answer=settled)
                # Programmatic dismissal can return False; an actual Start
                # must get a result even when the offer has just disappeared.
                if withdrawn or (reply is not True and not current()):
                    return
                defer = isinstance(reply, dict) and 'defer_minutes' in reply
                if not defer and reply is not True:
                    dispatch.atomic_write(marker, {**load(marker), 'dismissed_at':time.time()})
                    return
                action = 'defer' if defer else 'start'
                try:
                    performance_admission.answer(GPUQueue(root), job_id=item['job_id'],
                        request_digest=item['request_digest'], attempt_id=item['attempt_id'],
                        request_id=uuid.uuid4().hex, source='native', action=action,
                        defer_minutes=reply['defer_minutes'] if defer else 5)
                except (ValueError, OSError) as error:
                    if shared_answer() == 'start':
                        return
                    message = str(error)
                    if action == 'start':
                        message += ' This Start was not accepted.'
                    rejection = {'action':action, 'reason':message, 'at':time.time()}
                    dispatch.atomic_write(marker, {**load(marker), 'rejected_answer':rejection})
                    if not defer:
                        if rejection_settled():
                            return
                        performance_window._native_prompt(
                            {**spec, 'admission_error':True}, message,
                            check_answer=rejection_settled)
                        return
                    continue
                return
        except Exception as error:
            withdrawn = False
            dispatch.write_background_health(marker,{'error':str(error),'at':time.time()})
        finally:
            if withdrawn:
                dispatch.atomic_write(marker, {**load(marker), 'withdrawn_at':time.time()})
    def work():
        parked_dialog = None
        while not stop.is_set():
            try:
                state = queue_snapshot(root,'active',read_only=True)
                if notices and any((row.get('performance_offer') or {}).get('pickup_due')
                                   for row in state['jobs']):
                    # Only the local, writing service runs this. Read APIs never
                    # change a decision and a late worker enforces the same rule.
                    performance_admission.release_missed_pickups(GPUQueue(root))
                    state = queue_snapshot(root,'active',read_only=True)
                value = snapshot(root,state,monitor_url)
                dispatch.atomic_write(root/'operator-attention.json',validate(value))
                for item in value['items']:
                    if notices and item['kind']=='runtime-overrun' and item['status']=='waiting' and item['id'] not in popups:
                        record_path = root/'operator-attention'/(item['id']+'.json')
                        with (record_path.parent/'update.lock').open('a') as lock:
                            fcntl.flock(lock,fcntl.LOCK_EX)
                            record = load(record_path)
                            if record.get('notice_attempted_at') or record.get('acknowledged_at'):
                                popups.add(item['id'])
                                continue
                            # A crash after this receipt is unknown delivery, never an automatic resend.
                            dispatch.atomic_write(record_path,{**record,'notice_attempted_at':time.time()})
                            popups.add(item['id'])
                        threading.Thread(target=popup,args=(item,),daemon=True,name='runtime-attention-popup').start()
                if notices and (parked_dialog is None or not parked_dialog.is_alive()):
                    waiting = sorted((item for item in value['items']
                                      if item.get('decision_protocol') == 'parked.v1'),
                                     key=lambda item: (item['offered_at'],item['id']))
                    # An attempted notice never authorizes skipping to another measurement.
                    if waiting and not waiting[0].get('missed_pickup'):
                        item = waiting[0]
                        marker = root/'operator-attention'/(item['id']+'.notice.json')
                        with (marker.parent/'update.lock').open('a') as lock:
                            fcntl.flock(lock,fcntl.LOCK_EX)
                            notify = not marker.exists() or 'withdrawn_at' in load(marker)
                            if notify:
                                dispatch.atomic_write(marker,{'notice_attempted_at':time.time()})
                        if notify:
                            parked_dialog = threading.Thread(target=parked_popup,args=(item,),
                                daemon=True,name='parked-performance-prompt')
                            parked_dialog.start()
            except Exception as error:
                dispatch.write_background_health(root/'operator-attention-health.json',{'error':str(error),'at':time.time()})
            stop.wait(5)
    threading.Thread(target=work,daemon=True,name='operator-attention').start()
    return stop
