"""Small, scientific-library-free diagnostics for the standalone CRC runner."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, default=str)
        handle.write('\n')
        handle.flush()
    temporary.replace(path)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def resource_limits():
    """Record accessible limits, not just the host's installed RAM."""
    info = {'captured_utc': utc_now(), 'scheduler': {
        key: os.environ.get(key) for key in (
            'SLURM_JOB_ID', 'SLURM_CPUS_PER_TASK', 'SLURM_MEM_PER_NODE',
            'SLURM_MEM_PER_CPU', 'PBS_JOBID', 'PBS_NP', 'JOB_ID', 'NSLOTS')},
        'note': 'Missing fields mean unavailable, not unlimited. Shared cgroup OOM events do not identify a victim.'}
    if hasattr(os, 'sched_getaffinity'):
        info['cpu_affinity'] = sorted(os.sched_getaffinity(0))
    try:
        import resource
        info['rlimits'] = {name: list(resource.getrlimit(getattr(resource, name)))
                           for name in ('RLIMIT_AS', 'RLIMIT_DATA', 'RLIMIT_CPU')}
    except ImportError:
        pass
    try:
        membership = Path('/proc/self/cgroup').read_text()
        info['proc_self_cgroup'] = membership
        relative = next(line[3:] for line in membership.splitlines() if line.startswith('0::'))
        root = Path('/sys/fs/cgroup')
        current = root / relative.lstrip('/')
        levels = []
        # Ancestor limits can be tighter than the immediate job cgroup.
        while current == root or root in current.parents:
            values = {'path': str(current)}
            for name in ('memory.max', 'memory.high', 'memory.peak', 'memory.events',
                         'memory.events.local', 'cpu.max', 'cpuset.cpus.effective'):
                try:
                    values[name] = (current / name).read_text().strip()
                except OSError:
                    pass
            levels.append(values)
            if current == root:
                break
            current = current.parent
        info['cgroup_v2'] = levels
    except (OSError, StopIteration):
        info['cgroup_v2'] = None
    return info


class StageRecorder:
    def __init__(self, output):
        self.output = Path(output)
        self.started = time.perf_counter()
        self.sequence = 0

    @contextmanager
    def stage(self, label):
        self.sequence += 1
        event = dict(event=self.sequence, stage=label, status='started',
                     started_utc=utc_now(), elapsed_seconds=time.perf_counter() - self.started)
        self.write(event)
        started = time.perf_counter()
        print('Starting:', label, flush=True)
        try:
            yield
        except BaseException as exc:
            event.update(status='error', error=repr(exc))
            raise
        else:
            event['status'] = 'completed'
        finally:
            event.update(finished_utc=utc_now(), duration_seconds=time.perf_counter() - started)
            self.write(event)

    def write(self, event):
        with (self.output / 'stages.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(event) + '\n')
        atomic_json(self.output / 'stage.json', event)
        if event['status'] == 'error' and not (self.output / 'failure_stage.json').exists():
            atomic_json(self.output / 'failure_stage.json', event)


def classify_exit(returncode, state, stopped_by=None):
    if stopped_by:
        return stopped_by
    if returncode is not None and returncode < 0:
        if -returncode == getattr(signal, 'SIGKILL', 9):
            return 'killed_unknown_cause'
        return 'native_crash' if -returncode in (
            signal.SIGSEGV, signal.SIGABRT, signal.SIGILL, signal.SIGFPE,
            getattr(signal, 'SIGBUS', signal.SIGSEGV)) else 'terminated_by_signal'
    if state.get('error_kind') == 'allocation_failure':
        return 'allocation_failure'
    if returncode == 0 and state.get('status') == 'ok':
        return 'completed'
    return 'python_error' if state.get('error') else 'unknown_exit'


def stop_process(process):
    if process.poll() is not None:
        return
    try:
        if os.name == 'posix':
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if os.name == 'posix':
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()
    except ProcessLookupError:
        process.wait()
    finally:
        # A child may ignore SIGTERM after its parent has already exited.
        if os.name == 'posix':
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


class _SupervisorTerminated(BaseException):
    pass


def supervise(command, output, time_limit_seconds=None, rss_limit_bytes=None, poll_seconds=1.0):
    """Wait outside the scientific worker; persist peaks, not an RSS time series."""
    import psutil
    output = Path(output)
    started = time.perf_counter()
    report = dict(status='running', started_utc=utc_now(), command=command,
                  supervisor_pid=os.getpid(), time_limit_seconds=time_limit_seconds,
                  rss_limit_bytes=rss_limit_bytes, resource_limits_before=resource_limits(),
                  limit_scope='entire worker including imports, preprocessing and output',
                  memory_limit_kind='sampled process-tree RSS guard, not a hard reservation',
                  note='SIGKILL alone is not OOM evidence. If the whole job dies, consult scheduler accounting.')
    atomic_json(output / 'supervisor.json', report)
    peak = 0
    samples = 0
    stopped_by = None
    process = None
    old_term_handler = None
    if os.name == 'posix':
        def terminated(signum, frame):
            raise _SupervisorTerminated(signum)
        old_term_handler = signal.signal(signal.SIGTERM, terminated)
    try:
        with (output / 'console.log').open('a', encoding='utf-8') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=(os.name == 'posix'))
            report['worker_pid'] = process.pid
            atomic_json(output / 'supervisor.json', report)
            observed = None
            while process.poll() is None:
                rss = 0
                try:
                    if observed is None:
                        observed = psutil.Process(process.pid)
                    members = [observed] + observed.children(recursive=True)
                    for member in members:
                        try:
                            rss += member.memory_info().rss
                        except psutil.Error:
                            pass
                    samples += 1
                except psutil.Error as exc:
                    report['sampling_error'] = repr(exc)
                if rss > peak:
                    peak = rss
                    atomic_json(output / 'supervisor_peak.json', {
                        'peak_process_tree_rss_bytes': peak, 'updated_utc': utc_now(),
                        'sampling_interval_seconds': poll_seconds,
                        'definition': 'sampled sum of worker and child RSS; shared pages may be counted twice'})
                elapsed = time.perf_counter() - started
                if rss_limit_bytes is not None and rss > rss_limit_bytes:
                    stopped_by = 'rss_guard_reached'
                elif time_limit_seconds is not None and elapsed >= time_limit_seconds:
                    stopped_by = 'time_limit_reached'
                if stopped_by:
                    stop_process(process)
                    break
                try:
                    process.wait(timeout=poll_seconds)
                except subprocess.TimeoutExpired:
                    pass
    except (KeyboardInterrupt, _SupervisorTerminated) as exc:
        stopped_by = 'user_interrupted' if isinstance(exc, KeyboardInterrupt) else 'supervisor_terminated'
        if isinstance(exc, _SupervisorTerminated):
            report['supervisor_signal'] = exc.args[0]
        if process is not None:
            stop_process(process)
    except BaseException as exc:
        report['supervisor_error'] = repr(exc)
        stopped_by = 'supervisor_error'
        if process is not None:
            stop_process(process)
        raise
    finally:
        if old_term_handler is not None:
            signal.signal(signal.SIGTERM, old_term_handler)
        state = read_json(output / 'run.json')
        code = process.returncode if process is not None else None
        epoch_progress = [dict(path=str(path), **read_json(path))
                          for path in output.glob('epochs/*/*/progress.json')]
        report.update(status='finished', outcome=classify_exit(code, state, stopped_by),
                      finished_utc=utc_now(), elapsed_seconds=time.perf_counter() - started,
                      returncode=code, exit_signal=(-code if code is not None and code < 0 else None),
                      peak_process_tree_rss_bytes=peak, memory_samples=samples,
                      worker_state=state, last_stage=read_json(output / 'stage.json'),
                      failure_stage=read_json(output / 'failure_stage.json'),
                      iterations_started=(sum(p.get('epochs_started', 0) for p in epoch_progress)
                                          if epoch_progress else None),
                      iterations_completed=(sum(p.get('iterations_completed', 0) for p in epoch_progress)
                                            if epoch_progress else None),
                      epoch_progress=epoch_progress, resource_limits_after=resource_limits())
        atomic_json(output / 'supervisor.json', report)
        atomic_json(output / 'outcome.json', report)
    return report
