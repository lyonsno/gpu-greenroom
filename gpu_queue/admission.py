"""CPU command admission and input-bound preflight, without GPU execution."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from . import dispatch, gc, performance_window, runtime_hints
from .models import JobRequest

CAPABILITY = 'command-preflight.v1'
SCHEMA = 'gpu-greenroom.command-validation.v1'
PLAN_SCHEMA = 'gpu-greenroom.prepared-command.v1'
DIGEST_PARAM = '_greenroom_validation_digest'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()


def request_identity(request):
    value = asdict(request)
    value.pop('submitted_at')
    # Preserve hashes of jobs prepared before the optional performance contract.
    if value.get('performance_window') is None:
        value.pop('performance_window', None)
    if value.get('runtime_profile') is None:
        value.pop('runtime_profile', None)
    if value.get('runtime_hint') is None:
        value.pop('runtime_hint', None)
    value['params'].pop(DIGEST_PARAM, None)
    return digest(value)


def same_request(left, right):
    return (request_identity(left) == request_identity(right)
            and left.params.get(DIGEST_PARAM) == right.params.get(DIGEST_PARAM))


def file_binding(path):
    path = Path(path).expanduser().absolute()
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(data)
    return {'path': str(path), 'sha256': sha.hexdigest(), 'size': path.stat().st_size}


def executable(argv, cwd, env):
    if not isinstance(argv, list) or not argv or not all(isinstance(v, str) and '\0' not in v for v in argv):
        raise ValueError('command argv must be a non-empty list of strings without NUL bytes')
    if not argv[0]:
        raise ValueError('command executable must be nonblank')
    name = argv[0]
    if '/' in name:
        path = Path(name) if Path(name).is_absolute() else Path(cwd) / name
        resolved = str(path.absolute())
    else:
        resolved = shutil.which(name, path=env.get('PATH', os.environ.get('PATH')))
    if not resolved or not Path(resolved).is_file() or not os.access(resolved, os.X_OK):
        raise ValueError(f'command executable is missing or not executable: {name}')
    return resolved


def entry_script(argv, cwd):
    name = Path(argv[0]).name
    python = re.fullmatch(r'python(?:\d+(?:\.\d+)*)?', name) is not None
    node = name in {'node', 'nodejs'}
    shell = name in {'sh', 'bash', 'zsh'}
    if not (python or node or shell):
        return []
    index = 1
    simple_flags = {'-u', '-B', '-E', '-I', '-O', '-OO', '-q', '-s', '-S', '-v', '-b', '-bb'} if python else {'--no-warnings'}
    while index < len(argv):
        value = argv[index]
        if value in ({'-c'} if python or shell else {'-e', '--eval', '-p', '--print'}):
            if index + 1 >= len(argv):
                raise ValueError('inline interpreter invocation is missing its source')
            return []
        if python and value == '-m':
            raise ValueError('prevalidated module entry is unsupported; use a direct script and declare imported inputs')
        if value == '--':
            index += 1
            break
        if value in simple_flags or node and value.startswith('--input-type='):
            index += 1
            continue
        if python and value in {'-W', '-X'}:
            index += 2
            continue
        if value.startswith('-'):
            raise ValueError('unsupported prevalidated interpreter option; use a direct script or inline wrapper')
        break
    if index >= len(argv):
        raise ValueError('prevalidated interpreter invocation requires a script or inline source')
    # argv is passed without a shell, so '~' is a literal directory. Node
    # resolves its entry argument lexically from process.cwd() before open.
    path = Path(argv[index])
    if not path.is_absolute():
        path = (Path(os.path.realpath(cwd, strict=True)) if node else Path(cwd)) / path
    if node:
        path = Path(os.path.normpath(path))
    if not path.is_file():
        raise ValueError(f'entry script is missing: {path}')
    return [str(path.absolute())]


def normalize_manifest(value):
    if not isinstance(value, dict):
        raise ValueError('command manifest must be a JSON object')
    payload = deepcopy(value)
    unsupported = {'job_id', 'params', 'required_worker_capabilities', 'stdin'} & payload.keys()
    if unsupported:
        raise ValueError('unsupported command authority fields: ' + ', '.join(sorted(unsupported)))
    schema = payload.get('schema')
    if schema not in {'gpu-greenroom.command.v1', 'gpu-greenroom.command.v2', 'gpu-greenroom.command.v3','gpu-greenroom.command.v4','gpu-greenroom.command.v5'}:
        raise ValueError('command manifest schema must be gpu-greenroom.command.v1, v2, v3, v4 or v5')
    performance = payload.get('performance_window')
    if performance is not None and (schema == 'gpu-greenroom.command.v1'
            or not isinstance(performance, str) or not performance.strip()):
        raise ValueError('performance_window requires command.v2 or v3 and a nonblank reason')
    preflight = payload.get('preflight')
    if 'preflight' in payload and schema not in ('gpu-greenroom.command.v3','gpu-greenroom.command.v4','gpu-greenroom.command.v5'):
        raise ValueError('preflight requires gpu-greenroom.command.v3 or v4')
    service_class = payload.get('service_class')
    if service_class is not None and (schema == 'gpu-greenroom.command.v1' or service_class not in {'normal', 'quick'}):
        raise ValueError('service_class requires command.v2 or v3 and must be normal or quick')
    cooperative = payload.get('cooperative_checkpoint', False)
    if type(cooperative) is not bool or cooperative and schema == 'gpu-greenroom.command.v1':
        raise ValueError('cooperative_checkpoint requires command.v2 or v3 and a boolean')
    owner = payload.get('agent_id')
    if owner is not None and (not isinstance(owner, str) or not owner.strip()):
        raise ValueError('agent_id must be a non-empty string when supplied')
    for key in ('repo_root', 'cwd', 'route_identity'):
        if not isinstance(payload.get(key), str) or not payload[key].strip():
            raise ValueError(f'command manifest {key} must be a non-empty string')
    for key in ('repo_root', 'cwd'):
        payload[key] = str(Path(payload[key]).expanduser().resolve())
        if not Path(payload[key]).is_dir():
            raise ValueError(f'command {key} is not a directory: {payload[key]}')
    env = payload.get('env')
    if env is None:
        env = {}
    if not isinstance(env, dict) or not all(isinstance(k, str) and k and '=' not in k and '\0' not in k
                                           and isinstance(v, str) and '\0' not in v for k, v in env.items()):
        raise ValueError('command manifest env must map valid environment keys to strings')
    payload['env'] = env
    timeout = payload.get('timeout')
    if timeout is not None and (type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError('command manifest timeout must be null or a positive finite number')
    output = payload.get('output_dir')
    if output is None:
        output = ''
    if not isinstance(output, str) or '\0' in output:
        raise ValueError('command manifest output_dir must be a string without NUL bytes')
    if output and Path(output).exists() and not Path(output).is_dir():
        raise ValueError('command output_dir must not be an existing non-directory')
    if payload.get('output_class') is not None and payload['output_class'] not in gc.CLASSES:
        raise ValueError('invalid command output_class')
    if not isinstance(payload.get('argv'), list):
        raise ValueError('command manifest argv must be a non-empty list of strings')
    payload['argv'] = list(payload['argv'])
    payload['argv'][0:1] = [executable(payload['argv'], payload['cwd'], env)]
    if preflight is not None:
        if not isinstance(preflight, dict) or not isinstance(preflight.get('inputs'), list):
            raise ValueError('preflight must provide argv and an explicit inputs list')
        if not all(isinstance(path, str) and Path(path).is_absolute() for path in preflight['inputs']):
            raise ValueError('preflight inputs must be absolute file paths')
        if not isinstance(preflight.get('argv'), list):
            raise ValueError('preflight argv must be a non-empty list of strings')
        preflight['argv'] = list(preflight['argv'])
        preflight['argv'][0:1] = [executable(preflight['argv'], payload['cwd'], env)]
        for path in preflight['inputs']:
            if not Path(path).is_file():
                raise ValueError(f'preflight input is missing or not a file: {path}')
    if payload.get('runtime_profile') is not None:
        if schema not in ('gpu-greenroom.command.v4','gpu-greenroom.command.v5'):
            raise ValueError('runtime_profile requires command.v4; old CLIs must reject rather than discard it')
        if not isinstance(payload['runtime_profile'],dict):
            raise ValueError('runtime_profile must be an object')
    if payload.get('runtime_hint') is not None:
        if schema != 'gpu-greenroom.command.v5':
            raise ValueError('runtime_hint requires command.v5; old CLIs must reject rather than discard it')
        runtime_hints.validate(payload['runtime_hint'])
    return {**payload, 'output_dir': output, 'timeout': timeout,
            'service_class': service_class, 'cooperative_checkpoint': cooperative, 'preflight': preflight}


def command_request(payload, *, prepared=False):
    """One manifest-to-request mapping for submission, preparation and forecasts."""
    schema = payload.get('schema',payload.get('command_schema'))
    capabilities = ['structured-command.v1']
    if schema != 'gpu-greenroom.command.v1':
        capabilities.append('structured-command.v2')
    if prepared:
        capabilities.append(CAPABILITY)
    if payload.get('service_class') == 'quick':
        capabilities.append(dispatch.CAPABILITY)
    if payload.get('cooperative_checkpoint'):
        capabilities.append('checkpoint-continuation.v1')
    if payload.get('runtime_profile') is not None:
        from .runtime_history import CAPABILITY as PROFILE_CAPABILITY
        capabilities.append(PROFILE_CAPABILITY)
    if payload.get('performance_window') is not None:
        capabilities.append('performance-window.v1')
    if payload.get('runtime_hint') is not None:
        capabilities.append(runtime_hints.CAPABILITY)
    request = JobRequest(job_type='command',input_path='',agent_id=payload.get('agent_id'),
        repo_root=payload['repo_root'],command_cwd=payload['cwd'],command_argv=payload['argv'],
        command_env=payload.get('env'),command_timeout=payload.get('timeout'),output_dir=payload.get('output_dir',''),
        output_class=payload.get('output_class'),route_identity=payload['route_identity'],
        service_class=payload.get('service_class'),cooperative_checkpoint=payload.get('cooperative_checkpoint',False),
        performance_window=payload.get('performance_window'),runtime_profile=payload.get('runtime_profile'),
        runtime_hint=payload.get('runtime_hint'),
        required_worker_capabilities=capabilities)
    from .producer_checkpoints import bind
    bind(request)
    if prepared and request.cooperative_checkpoint and 'prepared-checkpoint-continuation.v1' not in request.required_worker_capabilities:
        request.required_worker_capabilities.append('prepared-checkpoint-continuation.v1')
    return request


def prepare(queue, manifest):
    try:
        payload = normalize_manifest(manifest)
    except (OSError, ValueError, TypeError) as error:
        directory = Path(tempfile.mkdtemp(prefix='rejected-', dir=_report_root(queue)))
        receipt = directory / 'validation.json'
        dispatch.atomic_write(receipt, {'schema': SCHEMA, 'valid': False, 'phase': 'input-normalization',
            'validated_at': time.time(), 'gpu_execution_authority': False, 'error': str(error)})
        raise ValueError(f'{error}; validation receipt: {receipt}') from error
    if payload['schema'] not in ('gpu-greenroom.command.v3','gpu-greenroom.command.v4','gpu-greenroom.command.v5'):
        raise ValueError('prepared commands require gpu-greenroom.command.v3 or v4')
    request = command_request(payload,prepared=True)
    if not request.output_dir:
        request.output_dir = str(queue.queue_dir / 'outputs' / request.job_id)
    dispatch.classify(json.loads(request.to_json()), dispatch.policy(queue.queue_dir),queue_dir=queue.queue_dir)
    report = validate(queue, request, payload['preflight'])
    request.params[DIGEST_PARAM] = digest(report)
    return {'schema': PLAN_SCHEMA, 'prepared_at': time.time(),
            'job_request': json.loads(request.to_json()), 'validation': report}


def _binding_paths(argv, cwd, preflight):
    paths = [argv[0]]
    paths += entry_script(argv, cwd)
    if preflight:
        paths += [preflight['argv'][0], *preflight['inputs']]
        paths += entry_script(preflight['argv'], cwd)
    return dict.fromkeys(str(Path(p).absolute()) for p in paths).keys()


def _require_coverage(argv, cwd, report):
    # Plans survive upgrades. Recompute which paths the current interpreters
    # consume, even when every file in the old report is unchanged.
    try:
        required = _binding_paths(argv, cwd, report.get('preflight_spec'))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        raise ValueError(f'validated input unavailable: {error}; prepare again') from error
    if required - {item['path'] for item in report['bindings']}:
        raise ValueError('validation does not cover current command entry paths; prepare again')


def validate(queue, request, preflight):
    directory = Path(tempfile.mkdtemp(prefix=request.job_id + '-', dir=_report_root(queue)))
    report = {'schema': SCHEMA, 'valid': False, 'phase': 'input-binding', 'validated_at': time.time(),
              'request_digest': request_identity(request), 'bound_scope': 'command-and-declared-inputs',
              'gpu_execution_authority': False, 'bindings': [], 'report_path': str(directory / 'validation.json')}
    report['preflight_spec'] = deepcopy(preflight)
    try:
        paths = _binding_paths(request.command_argv, request.command_cwd, preflight)
        report['bindings'] = [file_binding(path) for path in paths]
        if preflight:
            report['phase'] = 'application-preflight'
            result_path = directory / 'result.json'
            env = {k: v for k, v in os.environ.items() if not k.startswith('GPU_GREENROOM_')}
            env.update(request.command_env or {})
            env = {k: v for k, v in env.items() if not k.startswith('GPU_GREENROOM_')}
            env.update(GPU_GREENROOM_VALIDATION_MODE='cpu-only', GPU_GREENROOM_VALIDATION_OUTPUT=str(result_path))
            performance_window.inherit_ui_isolation(env)
            stdin = json.dumps({'schema': 'gpu-greenroom.preflight-input.v1',
                                'request_digest': report['request_digest'], 'request': json.loads(request.to_json())})
            with (directory / 'stdout.log').open('wb') as stdout, (directory / 'stderr.log').open('wb') as stderr:
                result = subprocess.run(preflight['argv'], input=stdin.encode(), cwd=request.command_cwd,
                                        env=env, stdout=stdout, stderr=stderr)
            report['preflight'] = {'argv': preflight['argv'], 'cwd': request.command_cwd,
                                   'exit_code': result.returncode, 'result_path': str(result_path),
                                   'stdout_path': str(directory / 'stdout.log'), 'stderr_path': str(directory / 'stderr.log'),
                                   'mode_authority': 'declared-cpu-contract-not-hardware-observation'}
            response = json.loads(result_path.read_text())
            if not isinstance(response, dict) or response.get('schema') != 'gpu-greenroom.preflight-result.v1':
                raise ValueError('preflight did not return a typed validation result')
            if response.get('request_digest') != report['request_digest'] or response.get('mode') != 'cpu-only':
                raise ValueError('preflight result has wrong command identity or mode')
            report['preflight']['result'] = response
            if result.returncode != 0 or response.get('valid') is not True:
                raise ValueError(response.get('error') or 'application preflight failed')
        for previous in report['bindings']:
            if file_binding(previous['path']) != previous:
                raise ValueError('validation input changed during preflight')
        report.update(valid=True, phase='complete')
    except (OSError, ValueError, TypeError) as error:
        report['error'] = str(error)
        dispatch.atomic_write(directory / 'validation.json', report)
        raise ValueError(f"{error}; validation receipt: {directory / 'validation.json'}") from error
    dispatch.atomic_write(directory / 'validation.json', report)
    return report


def _report_root(queue):
    directory = queue.queue_dir / 'validation-reports'
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    return directory


def assert_current(request, report):
    if not isinstance(report, dict) or report.get('schema') != SCHEMA or report.get('valid') is not True:
        raise ValueError('command validation is missing or invalid')
    if request.params.get(DIGEST_PARAM) != digest(report) or report.get('request_digest') != request_identity(request):
        raise ValueError('validated command identity changed')
    if not isinstance(report.get('bindings'), list) or not report['bindings']:
        raise ValueError('validated command input bindings are missing')
    for previous in report['bindings']:
        try:
            current = file_binding(previous['path'])
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise ValueError('validated input changed or disappeared') from error
        if current != previous:
            raise ValueError(f"validated input changed: {previous['path']}")
    _require_coverage(request.command_argv, request.command_cwd, report)


@dataclass
class Launch:
    argv: list
    cwd: str | None
    env: dict | None
    timeout: float | None
    defaults: dict
    ignored: dict
    substitutions: dict
    config: dict


def resolve_launch(request, job_types):
    """One interpretation of a submitted command, used for admission and execution."""
    from .queue import _safe_substitute

    if request.command_argv is not None:
        if not request.command_argv:
            raise ValueError("Structured command argv must not be empty")
        return Launch(list(request.command_argv), request.command_cwd, request.command_env,
                      request.command_timeout, {}, {}, {}, {})

    definition = job_types.get(request.job_type)
    if definition is None:
        raise ValueError(f'Unknown job type: {request.job_type}')
    config = {'cmd': definition} if isinstance(definition, list) else definition
    if not isinstance(config, dict):
        raise ValueError('invalid registered command definition')
    template = config.get('cmd')
    defaults = config.get('defaults', {})
    if (not isinstance(template, list) or not template or not all(isinstance(s, str) for s in template)
            or not isinstance(defaults, dict)):
        raise ValueError('invalid registered command template or defaults')
    params = {k:v for k,v in request.params.items() if k not in {'cwd','env','input_path','output_dir'}}
    subs = {**defaults, **params, 'input_path':request.input_path, 'output_dir':request.output_dir}
    ignored = {k:v for k,v in params.items() if '{' + k + '}' not in ' '.join(template)}
    argv = [_safe_substitute(part, subs) for part in template]
    probe = config.get('runtime_identity_cmd')
    if probe is not None:
        if not isinstance(probe, list) or not probe or not all(isinstance(s, str) for s in probe):
            raise ValueError('invalid runtime identity command')
        config = {**config, 'runtime_identity_cmd': [_safe_substitute(part, subs) for part in probe]}
    env = config.get('env')
    if isinstance(request.params.get('env'), dict):
        env = {**(env or {}), **request.params['env']}
    return Launch(argv, request.params.get('cwd', config.get('cwd')), env, config.get('timeout'),
                  defaults, ignored, subs, config)


def program_identity(program):
    # Follow aliases for comparison, not invocation (e.g. a venv's python).
    info = Path(program).stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def directory_identity(path):
    # Directory contents can change; the actual directory may not.
    info = Path(path).stat()
    return [info.st_dev, info.st_ino]


def check_program(argv, binding):
    program = binding['executable']
    if argv[0] != program or program_identity(program) != binding['program_identity']:
        raise ValueError('confirmed executable changed before launch')


def launch_binding(path, request, job_types, launch):
    """Record the worker's concrete paths and a digest, never its environment."""
    if launch.cwd is not None and (not isinstance(launch.cwd, str) or not launch.cwd):
        raise ValueError('invalid command directory')
    env = launch.env if launch.env is not None else {}
    if not isinstance(env, dict) or not all(isinstance(k,str) and k and '=' not in k and '\0' not in k
                                            and isinstance(v,str) and '\0' not in v for k,v in env.items()):
        raise ValueError('invalid command environment')
    if launch.timeout is not None and (type(launch.timeout) not in (int,float)
                                       or not math.isfinite(launch.timeout) or launch.timeout <= 0):
        raise ValueError('invalid command timeout')
    cwd = Path(launch.cwd or os.getcwd()).absolute()
    search = os.pathsep.join(str(cwd / p) for p in os.get_exec_path({**os.environ, **env}))
    program = executable(launch.argv, cwd, {'PATH': search})
    # Do not search PATH again after the probe (which may change the result).
    launch.argv[0] = program
    binding = {'cwd':str(cwd), 'directory_identity':directory_identity(cwd),
               'executable':program, 'program_identity':program_identity(program)}
    probe = launch.config.get('runtime_identity_cmd')
    if probe is not None:
        probe[0] = executable(probe, cwd, {'PATH': search})
        binding['probe_executable'] = probe[0]
        binding['probe_identity'] = program_identity(probe[0])
    if request.command_argv is None:
        binding.update(job_type=request.job_type, definition=digest(job_types[request.job_type]),
                       from_registry=getattr(job_types, 'from_registry', False))
    check_launch(path, binding)
    return binding


def check_launch(path, binding):
    cwd = Path(binding['cwd'])
    program = Path(binding['executable'])
    if not cwd.is_dir() or not os.access(cwd, os.X_OK):
        raise ValueError(f'validated input directory is unavailable: {cwd}')
    if directory_identity(cwd) != binding.get('directory_identity'):
        raise ValueError('confirmed working directory changed before launch')
    if not program.is_file() or not os.access(program, os.X_OK):
        raise ValueError(f'validated input is not executable: {program}')
    check_program([binding['executable']], binding)
    if 'probe_executable' in binding:
        probe = Path(binding['probe_executable'])
        if (not probe.is_file() or not os.access(probe, os.X_OK)
                or program_identity(probe) != binding['probe_identity']):
            raise ValueError(f'validated identity probe is not executable: {probe}')
    if binding.get('from_registry'):
        from .cli import _load_job_types
        current = _load_job_types(path.parent.parent, strict=True)
        if digest(current.get(binding['job_type'])) != binding['definition']:
            raise ValueError('registered command changed since worker validation')


class InvalidPendingInput(ValueError):
    def __init__(self, path, request, error):
        super().__init__(str(error))
        self.path = path
        self.request = request


def input_stamp(path):
    """Cheap invalidation hint only. Never authorizes a launch."""
    from . import producer_checkpoints
    prepared = _prepared_stamp(path)
    request, _ = dispatch.read_request(path / 'request.json')
    producer = request.get('params', {}).get(producer_checkpoints.PARAM)
    if not request.get('performance_window') or producer is None:
        return prepared
    # Stored paths may be the original targets of links. Check that the
    # submitted spelling and the manifest still point at those targets.
    paths = producer_checkpoints.declared_paths(
        request.get('repo_root'), request.get('command_argv'), request.get('command_cwd'))
    if not paths or tuple(map(str, paths)) != (producer['declaration']['path'], producer['entrypoint']['path']):
        raise ValueError('producer checkpoint binding does not name this command')
    stamps = [prepared]
    for key in ('declaration', 'entrypoint'):
        info = Path(producer[key]['path']).stat()
        stamps.append((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    return digest(stamps)


def _prepared_stamp(path):
    report = path / 'validation.json'
    if not report.exists():
        return None
    request, _ = dispatch.read_request(path / 'request.json')
    cwd = Path(request['command_cwd'])
    program = Path(request['command_argv'][0])
    if not cwd.is_dir() or not os.access(cwd, os.X_OK):
        raise ValueError(f'validated input directory is unavailable: {cwd}')
    if not program.is_file() or not os.access(program, os.X_OK):
        raise ValueError(f'validated input is not executable: {program}')
    validation = json.loads(report.read_text())
    bindings = validation['bindings']
    _require_coverage(request['command_argv'], cwd, validation)
    # Output writes in the same directory do not invalidate the command.
    directory = cwd.stat()
    stamps = [(directory.st_dev, directory.st_ino, directory.st_mode)]
    for item in [report, *(Path(entry['path']) for entry in bindings)]:
        s = item.stat()
        stamps.append((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns))
    return digest(stamps)


def assert_pending(path, request):
    from . import producer_checkpoints
    report = path / 'validation.json'
    prepared = CAPABILITY in request.required_worker_capabilities or report.exists()
    producer = request.performance_window and producer_checkpoints.PARAM in request.params
    if prepared or producer:
        try:
            before = input_stamp(path)
            if producer:
                producer_checkpoints.assert_current(request)
                producer_checkpoints.typed_command_metadata(request)
            if prepared:
                assert_current(request, json.loads(report.read_text()))
            if before != input_stamp(path):
                raise ValueError('validated input changed during verification')
            return before
        except OSError as error:
            raise InvalidPendingInput(path, request, f'validated input unavailable: {error}') from error
        except (ValueError, TypeError, KeyError, IndexError) as error:
            raise InvalidPendingInput(path, request, error) from error


def submit_prepared(queue, plan):
    if not isinstance(plan, dict) or plan.get('schema') != PLAN_SCHEMA:
        raise ValueError('invalid prepared-command plan')
    request = JobRequest.from_json(json.dumps(plan['job_request']))
    assert_current(request, plan.get('validation'))
    request.submitted_at = time.time()
    return queue.submit(request, validation=plan['validation'])
