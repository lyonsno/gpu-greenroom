import json
import threading
import subprocess
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import pytest

from gpu_queue.operator_server import make_handler, queue_snapshot
from gpu_queue.queue import GPUQueue


def _render_console(actions):
    from gpu_queue.operator_server import PAGE
    script = PAGE.split('<script>', 1)[1].split('</script>', 1)[0]
    harness = '''const vm=require('node:vm'); const nodes={};
const context={URLSearchParams, location:{hash:'',pathname:'/'},history:{replaceState(){}},
sessionStorage:{getItem(){return ''}},fetch(){return new Promise(()=>{})},setInterval(){},setTimeout(){},
document:{body:{dataset:{}},createElement(){return {}},addEventListener(){},querySelector(s){return nodes[s]??=( {style:{},dataset:{},prepend(){},contains(){return false},querySelectorAll(){return []}} )},querySelectorAll(){return []}}};
vm.createContext(context);
'''
    harness += 'vm.runInContext('+json.dumps(script)+',context);\n'
    harness += 'vm.runInContext('+json.dumps(actions)+',context);\n'
    harness += "console.log(JSON.stringify(nodes));"
    result = subprocess.run(['node', '-e', harness], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def test_window_follows_worker_across_filters_and_response_orders(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import sys
    from unittest.mock import Mock
    from gpu_queue import performance_admission, performance_window
    from gpu_queue.operator_attention import snapshot
    from gpu_queue.models import JobRequest
    from tests.test_cancellation import wait_until
    from tests.test_performance_parking import answer_args, enabled

    queue = enabled(tmp_path)
    monkeypatch.setattr(performance_window, 'native_notice', Mock())
    job = JobRequest(job_type='command', input_path='', command_cwd=str(tmp_path),
        command_argv=[sys.executable, '-c', 'from pathlib import Path;import time;Path("entered").touch()\n'
                      'while not Path("release").exists():time.sleep(.02)'],
        route_identity='test/measurement', performance_window='Measure frame timing')
    path = queue.submit(job)
    assert not queue.run_one({})

    def observe():
        active = queue_snapshot(queue, 'active')
        return snapshot(queue.queue_dir, active, 'http://127.0.0.1:8765/')

    def banner(rows, attention):
        actions = 'readStamp("queue",Date.now()/1000);queueAvailable=true;'
        actions += 'attention='+json.dumps(old)+';render('+json.dumps(waiting)+');'
        actions += 'attention='+json.dumps(attention)+';'
        actions += 'render('+json.dumps(rows)+');'
        return _render_console(actions)['#operatorAttention']['innerHTML']

    waiting = queue_snapshot(queue, 'all')
    previous_done = queue_snapshot(queue, 'done')
    old = observe()
    publisher = queue.queue_dir/'operator-attention.json'
    publisher.write_text(json.dumps(old))
    assert old['measurement_window']['phase'] == 'idle'
    performance_admission.answer(queue, **answer_args(performance_admission.read_offer(path)), source='native')
    pickup = _attention_http(queue)
    assert pickup['measurement_window']['phase'] == 'pickup'
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(queue.run_one, {})
        try:
            wait_until(lambda: (tmp_path/'entered').exists() or worker.done())
            assert (tmp_path/'entered').exists() and not worker.done()
            # The child can enter before its parent publishes the launch.
            assert performance_admission.measurement_window(queue.queue_dir)['phase'] in ('starting', 'measuring')
            receipt = queue.queue_dir/'running'/job.job_id/'performance-window.json'
            wait_until(lambda: worker.done() or json.loads(receipt.read_text())['workload_started'])
            # No new attention publication since native Start. Test both
            # initial paint and the previously loaded Done filter.
            active = _attention_http(queue)
            assert json.loads(publisher.read_text()) == old
            assert active['observed_at'] == old['observed_at']
            assert active['measurement_window']['phase'] == 'measuring'
            for prior in ('', 'render('+json.dumps(previous_done)+');'):
                actions = prior+'attention='+json.dumps(active)+';renderAttention();'
                markup = _render_console(actions)['#operatorAttention']['innerHTML']
                assert 'No active measurement' not in markup and 'Measuring' in markup and job.job_id in markup
            filtered = queue_snapshot(queue, 'done')
            assert not filtered['jobs']
            displays = [banner(waiting, active), banner(filtered, old)]
            assert all('keep using Chrome' not in text and 'data-performance="start"' not in text
                       and job.job_id in text and 'Measuring' in text for text in displays), displays
            assert 'Waiting for worker pickup' in banner(waiting, pickup)
            for view in ('active', 'pending', 'all', 'running', 'done', 'failed', 'cancelled'):
                window = queue_snapshot(queue, view)['measurement_window']
                assert window['phase'] == 'measuring' and window['job_id'] == job.job_id
        finally:
            (tmp_path/'release').touch()
        assert worker.result()
    assert 'No active measurement' in banner(filtered, _attention_http(queue))
    assert 'No active measurement' in banner(queue_snapshot(queue, 'pending'), active)


def _attention_http(queue):
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(queue, 'secret', local_operator=True))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        request = Request(f'http://127.0.0.1:{server.server_port}/api/attention',
                          headers={'Authorization': 'Bearer secret'})
        with urlopen(request) as response:
            return json.load(response)
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_click_hides_previous_idle_while_confirmation_is_in_flight(tmp_path):
    from gpu_queue.operator_attention import snapshot
    from tests.test_performance_parking import enabled, submit

    queue = enabled(tmp_path)
    job, _ = submit(queue, tmp_path/'measure', performance=True)
    assert not queue.run_one({})
    waiting = queue_snapshot(queue, 'active')
    notice = snapshot(queue.queue_dir, waiting, 'http://127.0.0.1:8765/')
    actions = 'attention='+json.dumps(notice)+';readStamp("queue",Date.now()/1000);queueAvailable=true;'
    actions += 'render({...'+json.dumps(waiting)+',job_control:true});'
    actions += 'post=async()=>new Promise(()=>{});answerPerformance('+json.dumps(job.job_id)+',"start");'
    controls = _render_console(actions)['#operatorAttention']['innerHTML']
    assert 'No active measurement' not in controls and 'Checking Start' in controls


@pytest.mark.parametrize('error', ['503 Service Unavailable', 'inconsistent job', 'expired'])
def test_attention_failure_cannot_release_measurement(error):
    actions = """
filter='done';
const now=Date.now();
const problem=""" + json.dumps(error) + """;
attentionError=problem==='expired'?null:problem;
attention={items:[],valid_until:new Date(now+(problem.startsWith('503')?5000:-1)).toISOString(),
           measurement_window:{phase:'idle',observed_at:now/1000}};
render({jobs:[],paused:false,measurement_window:{phase:'idle',observed_at:now/1000-1}});
"""
    markup = _render_console(actions)['#operatorAttention']['innerHTML']
    assert 'Measurement window unverified' in markup and 'No active measurement' not in markup


def test_worker_window_does_not_release_on_broken_running_identity(tmp_path):
    from tests.test_performance_parking import enabled
    queue = enabled(tmp_path)
    (queue.queue_dir/'running'/'missing').mkdir()
    assert queue_snapshot(queue, 'done')['measurement_window']['phase'] == 'unverified'


@pytest.mark.parametrize('phase', ['preparing', 'runtime_identity', 'execution', 'other-view'])
def test_missed_pickup_does_not_release_another_measurement(tmp_path, monkeypatch, phase):
    from unittest.mock import Mock
    from gpu_queue import performance_admission, performance_window
    from gpu_queue.operator_attention import snapshot
    from tests.test_performance_parking import answer_args, enabled, submit

    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'first', performance=True)
    assert not queue.run_one({})
    offer = performance_admission.read_offer(path)
    started = performance_admission.answer(queue, **answer_args(offer), source='native')
    monkeypatch.setattr(performance_window, 'native_notice', Mock())
    clock = Mock(wraps=performance_admission.time)
    clock.time.return_value = started['decided_at'] + 16
    with monkeypatch.context() as expiry:
        expiry.setattr(performance_admission, 'time', clock)
        performance_admission.release_missed_pickups(queue)
    state = queue_snapshot(queue, 'active')
    attention = snapshot(queue.queue_dir, state, 'http://127.0.0.1:8765/')
    state['running_job_ids'] = ['other']
    # The worker observation covers other jobs even if the table omits them.
    state['measurement_window'] = {
        'phase': 'starting' if phase in ('preparing', 'runtime_identity') else 'measuring',
        'observed_at': state['observed_at'] + .001, 'job_id':'other', 'attempt_id':'a'*32}
    if phase != 'other-view':
        state['jobs'].append(dict(state['jobs'][0], job_id='other', status='running',
            containment_status='running', performance_offer=None, performance_start_accepted_at=started['decided_at'],
            performance_window=None if phase == 'preparing' else {
                'phase':phase, 'status':'running' if phase == 'execution' else 'confirmed'}))
    actions = 'attention='+json.dumps(attention)+';readStamp("queue",Date.now()/1000);queueAvailable=true;'
    actions += 'render('+json.dumps(state)+');'
    banner = _render_console(actions)['#operatorAttention']['innerHTML']
    assert 'keep using Chrome' not in banner
    assert 'data-performance="start"' not in banner
    assert 'other' in banner


def test_monitor_exposes_pending_pickup_and_missed_handoff(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from gpu_queue import performance_admission, performance_window
    from gpu_queue.operator_attention import snapshot
    from tests.test_performance_parking import answer_args, enabled, submit

    queue = enabled(tmp_path)
    job, path = submit(queue, tmp_path/'first', performance=True)
    assert not queue.run_one({})
    before = queue_snapshot(queue.queue_dir, 'active', read_only=True)
    attention = snapshot(queue.queue_dir, before, 'http://127.0.0.1:8765/')
    offer = performance_admission.read_offer(path)
    decision = performance_admission.answer(queue, **answer_args(offer), source='operator-console')
    def banner():
        after = queue_snapshot(queue.queue_dir, 'active', read_only=True)
        actions = 'attention='+json.dumps(attention)+';readStamp("queue",Date.now()/1000);queueAvailable=true;'
        actions += 'render('+json.dumps(after)+');'
        return _render_console(actions)['#operatorAttention']['innerHTML']
    pending = banner()
    assert 'Waiting for worker pickup' in pending and job.job_id in pending
    monkeypatch.setattr(performance_window, 'native_notice', Mock())
    clock = Mock(wraps=performance_admission.time)
    clock.time.return_value = decision['decided_at'] + 1675
    with monkeypatch.context() as expiry:
        expiry.setattr(performance_admission, 'time', clock)
        assert queue.run_one({})
    released = banner()
    assert 'did not start' in released and 'keep using Chrome' not in released
    assert 'No active measurement' in released
    assert 'data-performance="start"' not in released


@pytest.mark.parametrize('value', [
    None, {'phase':'idle','observed_at':1}, {'phase':'idle','observed_at':'now'},
    {'phase':'idle','observed_at':1e12}, {'phase':'starting','job_id':None},
    {'phase':'unverified'}, {'phase':'idle','job_id':'lost'},
])
def test_untrusted_window_is_not_an_all_clear(value):
    payload = json.dumps(value)
    result = _render_console("""
const info=""" + payload + """;
if(info&&!('observed_at' in info))info.observed_at=Date.now()/1000;
attention={items:[],valid_until:new Date(Date.now()+15000).toISOString(),measurement_window:info};
readStamp('queue',Date.now()/1000);queueAvailable=true;
render({paused:false,jobs:[],measurement_window:info});
""")
    markup = result['#operatorAttention']['innerHTML']
    assert 'Measurement window unverified' in markup and 'No active measurement' not in markup


@pytest.mark.parametrize('receipted', [False, True])
def test_page_observes_panic_before_releasing_it(tmp_path, receipted):
    queue = GPUQueue(tmp_path)
    def state():
        return {**queue_snapshot(queue.queue_dir, 'active', read_only=True), 'admission_control':receipted}

    queue.pause(owner='operator', contention_class='manual')
    ordinary = state()
    queue.panic(owner='operator')
    emergency = state()
    queue.panic(owner='operator')
    latest = state()
    result = _render_console('const [first,panic,latest]='+json.dumps([ordinary, emergency, latest])+""";
readStamp('queue', Date.now()/1000); queueAvailable=true;
const meta=document.querySelector('#pauseMeta'), play=document.querySelector('#resume');
const release=document.querySelector('#releaseEmergency');
const sent=meta.sent=[];post=async(path,body)=>{sent.push(body.expected_pause)};
render(first);const previous=play.onclick;
render(panic);
meta.warning=meta.textContent;
previous();
play.onclick();meta.requested=!release.hidden;
render(latest);meta.changed=!!release.hidden;
play.onclick();
if(release.onclick)release.onclick();
""")
    meta = result['#pauseMeta']
    assert 'Emergency stop' in meta['warning']
    assert meta['requested'] and meta['changed']
    assert meta['sent'] == [latest['pause_state']]


def test_pause_hides_measurement_on_queue_refresh_before_attention_refresh(tmp_path):
    from gpu_queue.operator_attention import snapshot
    from tests.test_performance_parking import enabled, submit
    queue = enabled(tmp_path)
    job, _ = submit(queue, tmp_path/'measurement', performance=True)
    assert not queue.run_one({})
    before = queue_snapshot(queue.queue_dir, 'active', read_only=True)
    notice = snapshot(queue.queue_dir, before, 'http://127.0.0.1:8765/')
    queue.pause(owner='operator-console')
    paused = queue_snapshot(queue.queue_dir, 'active', read_only=True)
    assert paused['jobs'][0]['performance_offer']['status'] == 'queued'
    result = _render_console("""
readStamp('queue', Date.now()/1000); queueAvailable=true;
attention=NOTICE;
const first=BEFORE;
render({...first, job_control:true}); renderAttention();
""".replace('NOTICE', json.dumps(notice)).replace('BEFORE', json.dumps(before)) + """
const card=document.querySelector('#operatorAttention');
card.previous=card.innerHTML;
Object.defineProperty(card,'innerHTML',{get(){return this.current??this.previous},set(v){
  this.writes=(this.writes||0)+1;this.current=v;
},enumerable:true});
render({...first, job_control:true});
render({...PAUSED, job_control:true});
""".replace('PAUSED', json.dumps(paused)))
    card = result['#operatorAttention']
    assert job.job_id in card['previous'] and 'data-performance="start"' in card['previous']
    assert 'data-performance="start"' not in card['innerHTML']
    assert 'No action needed' in card['innerHTML']
    assert card['writes'] == 1  # A repeated observation must not replace an in-progress click.


def test_shared_page_preserves_actions_and_explains_legacy_pause():
    fixture = {'paused': True, 'pause_state': None, 'admission_control': True,
               'observed_at': 100, 'jobs': [
                   {'job_id': 'pending', 'status': 'pending', 'consistent': True},
                   {'job_id': 'running', 'status': 'running', 'consistent': True},
               ]}
    nodes = _render_console("readStamp('queue',Date.now()/1000);render("+json.dumps(fixture)+")")
    assert 'pending' in nodes['#jobs']['innerHTML'] and 'running' in nodes['#jobs']['innerHTML']
    assert "act('" not in nodes['#jobs']['innerHTML']
    assert 'native queue CLI' in nodes['#pauseMeta']['textContent']
    assert nodes['#queueState']['textContent'] == 'Paused; no queued job running'
    assert nodes['#resume']['disabled'] is True


def test_timings_do_not_invent_queue_wait_without_start(tmp_path):
    GPUQueue(tmp_path)
    job = tmp_path / 'done' / 'job'
    job.mkdir()
    (job/'status.json').write_text(json.dumps({
        'job_id': 'job', 'status': 'done', 'submitted_at': 100, 'finished_at': 200,
    }))
    (job/'request.json').write_text(json.dumps({'agent_id': 'fixture-owner'}))
    row = queue_snapshot(tmp_path, read_only=True)['jobs'][0]
    assert row['queue_wait_seconds'] is None
    assert row['execution_wall_seconds'] is None
    assert row['agent_id'] == 'fixture-owner'
    (job/'status.json').write_text(json.dumps({
        'job_id': 'job', 'status': 'done', 'submitted_at': 100,
        'started_at': 140, 'finished_at': 200,
    }))
    row = queue_snapshot(tmp_path, read_only=True)['jobs'][0]
    assert row['queue_wait_seconds'] == 40
    assert row['execution_wall_seconds'] == 60


def test_admission_only_http_pause_resume_receipts(tmp_path):
    queue = GPUQueue(tmp_path)
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(tmp_path, 'secret', admission_control=True))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def post(action, **body):
        return json.load(urlopen(Request(f'http://127.0.0.1:{server.server_port}/api/{action}',
            data=json.dumps(body).encode(), headers={'Authorization':'Bearer secret'})))
    try:
        first = post('pause', request_id='pause-1', requested_by='operator')
        assert queue.is_paused()
        receipt = tmp_path / 'operator-actions' / 'pause-1.json'
        initial = receipt.read_bytes()
        assert json.loads(initial)['phase'] == 'completed'
        assert post('pause', request_id='pause-1', requested_by='operator') == first
        assert receipt.read_bytes() == initial
        with pytest.raises(HTTPError) as error:
            post('resume', request_id='wrong', requested_by='operator', epoch='stale')
        assert error.value.code == 409
        assert queue.is_paused()
        for action in ['cancel', 'terminate']:
            with pytest.raises(HTTPError) as error:
                post(action, job_id='not-a-job')
            assert error.value.code == 403
        result = post('resume', request_id='resume-1', requested_by='operator', epoch=first['epoch'])
        assert not queue.is_paused()
        assert result['previous_pause']['epoch'] == first['epoch']
        assert json.loads((tmp_path/'operator-actions/resume-1.json').read_text())['phase'] == 'completed'
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_paused_snapshot_never_claims_running_work_is_clear(tmp_path):
    queue = GPUQueue(tmp_path)
    queue.pause(owner='operator')
    running = tmp_path / 'running' / 'job'
    running.mkdir()
    (running/'status.json').write_text(json.dumps({'job_id':'job','status':'running'}))
    snapshot = queue_snapshot(tmp_path, 'done', read_only=True)
    assert snapshot['admission_state'] == 'paused_running'
    assert snapshot['running_job_ids'] == ['job']


def test_prepare_failure_cannot_pause(tmp_path, monkeypatch):
    from gpu_queue import admission_control
    queue = GPUQueue(tmp_path)
    monkeypatch.setattr(admission_control, 'write_durable', lambda *args: (_ for _ in ()).throw(OSError('disk full')))
    with pytest.raises(OSError, match='disk full'):
        admission_control.transition(queue, action='pause', request_id='p', owner='operator')
    assert not queue.is_paused()


def test_incomplete_receipt_is_visible_and_not_replayed(tmp_path, monkeypatch):
    from gpu_queue import admission_control
    queue = GPUQueue(tmp_path)
    original = admission_control.write_durable
    def write(path, payload):
        if payload.get('phase') == 'completed':
            raise OSError('completion receipt failure')
        original(path, payload)
    monkeypatch.setattr(admission_control, 'write_durable', write)
    with pytest.raises(OSError):
        admission_control.transition(queue, action='pause', request_id='p', owner='operator')
    assert queue.is_paused()
    assert json.loads((tmp_path/'operator-actions/p.json').read_text())['phase'] == 'prepared'
    with pytest.raises(RuntimeError, match='incomplete'):
        admission_control.transition(queue, action='pause', request_id='p', owner='operator')
