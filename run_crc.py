"""Run one CRC gene-comparison method without a Jupyter kernel.

The named CRC cells in demo.ipynb are the workflow source, not an executed
notebook. Only the selected method's cells are compiled as ordinary Python.
"""
import argparse
import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import faulthandler
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import uuid
from crc_diagnostics import StageRecorder, atomic_json, resource_limits, supervise


METHODS = {'sparseaeh': 'sparse', 'spatialde': 'aeh', 'rsf': 'rsf',
           'mefisto': 'mefisto', 'full-covariance': 'full'}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', required=True, choices=METHODS)
    parser.add_argument('--output-dir', type=Path, default=Path('/nobackup2/users/jacky/crc_results'))
    parser.add_argument('--rctd-csv', type=Path, default=Path('/nobackup2/users/jacky/RCTD_weights_all_celltypes.csv'))
    parser.add_argument('--no-reference', action='store_true', help='Skip RCTD scoring.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--length-scale-um', type=float, default=None,
                        help='Fixed RBF length scale in micrometers for SparseAEH, full GEM and SpatialDE; default: notebook reference.')
    parser.add_argument('--time-limit-hours', type=float, default=None,
                        help='Whole-worker wall-time limit; default: no runner limit.')
    parser.add_argument('--rss-limit-gib', type=float, default=None,
                        help='Sampled worker-tree RSS stop threshold, not a hard memory reservation.')
    parser.add_argument('--traceback-interval-minutes', type=float, default=10,
                        help='Periodic Python stack dump interval; 0 disables periodic dumps.')
    parser.add_argument('--preflight-only', action='store_true',
                        help='Test small BLAS/LAPACK operations and full GEM; do not load CRC.')
    parser.add_argument('--worker-output', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--notebook', type=Path, default=Path(__file__).with_name('demo.ipynb'))
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error('--threads must be positive')
    if args.length_scale_um is not None:
        if not math.isfinite(args.length_scale_um) or args.length_scale_um <= 0:
            parser.error('--length-scale-um must be positive and finite')
        if args.method in ('rsf', 'mefisto') or args.preflight_only:
            parser.error('--length-scale-um applies only to actual SparseAEH, full-covariance or SpatialDE fits')
    for name in ('time_limit_hours', 'rss_limit_gib', 'traceback_interval_minutes'):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value < 0 or
                                 (value == 0 and name != 'traceback_interval_minutes')):
            parser.error('--' + name.replace('_', '-') + ' must be finite and positive')
    return args


@contextmanager
def console_log(path):
    """Capture Python and native-library stdout/stderr, flushing Python writes."""
    sys.stdout.flush()
    sys.stderr.flush()
    descriptors = [os.dup(1), os.dup(2)]
    with path.open('a', buffering=1, encoding='utf-8') as handle:
        try:
            os.dup2(handle.fileno(), 1)
            os.dup2(handle.fileno(), 2)
            for stream in (sys.stdout, sys.stderr):
                if hasattr(stream, 'reconfigure'):
                    stream.reconfigure(line_buffering=True, write_through=True)
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            for target, saved in zip((1, 2), descriptors):
                os.dup2(saved, target)
                os.close(saved)


def load_cells(notebook):
    document = json.loads(notebook.read_text(encoding='utf-8'))
    return {cell['id']: ''.join(cell['source']) for cell in document['cells']
            if cell['cell_type'] == 'code' and cell.get('id', '').startswith('crc-')}


def compile_cell(source, cell_id, overrides=None, initialize_only=False, need_anndata=True,
                 trace_stages=False):
    tree = ast.parse(source)
    if cell_id == 'crc-config':
        tree.body = [node for node in tree.body if not (
            isinstance(node, ast.ImportFrom) and node.module == 'IPython.display')]
    if overrides:
        found = set()
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id in overrides:
                    node.value = ast.Subscript(value=ast.Name(id='_crc_script_overrides', ctx=ast.Load()),
                                               slice=ast.Constant(target.id), ctx=ast.Load())
                    found.add(target.id)
        if found != set(overrides):
            raise ValueError('CRC configuration changed; missing assignments: ' + str(set(overrides) - found))
    if initialize_only:
        # Retain the shared initialization, but never fit SparseAEH as a hidden
        # prerequisite of the independently requested full-covariance method.
        boundaries = [i for i, node in enumerate(tree.body) if isinstance(node, ast.With)
                      and any(isinstance(item.context_expr, ast.Call)
                              and any(k.arg == 'method' and isinstance(k.value, ast.Constant)
                                      and k.value.value == 'SparseAEH' for k in item.context_expr.keywords)
                              for item in node.items)]
        if len(boundaries) != 1:
            raise ValueError('Cannot identify the shared GEM initialization in demo.ipynb.')
        tree.body = tree.body[:boundaries[0]]
    if not need_anndata:
        def target_root(target):
            while isinstance(target, (ast.Attribute, ast.Subscript)):
                target = target.value
            return target.id if isinstance(target, ast.Name) else None
        tree.body = [node for node in tree.body if not (
            isinstance(node, ast.Assign) and any(target_root(t) == 'crc_gene_adata' for t in node.targets))]
    if trace_stages:
        class Stages(ast.NodeTransformer):
            def visit_FunctionDef(self, node):
                return node

            def visit_ClassDef(self, node):
                return node

            def wrap(self, node):
                if not any(isinstance(item, ast.Call) for item in ast.walk(node)):
                    return node
                label = cell_id + ':' + str(node.lineno) + ' ' + ast.unparse(node).splitlines()[0][:180]
                wrapper = ast.parse('with _crc_stage(' + repr(label) + '): pass').body[0]
                wrapper.body = [node]
                return ast.copy_location(wrapper, node)

            visit_Assign = wrap
            visit_Expr = wrap
        tree = Stages().visit(tree)
    ast.fix_missing_locations(tree)
    return compile(tree, 'demo.ipynb:' + cell_id, 'exec')


def load_namespace(method, seed):
    import random
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from SparseAEH import MixedGaussian, plot_clusters
    from SparseAEH.benchmark_logging import sparseaeh_details

    namespace = dict(np=np, pd=pd, plt=plt, SEED=seed, MixedGaussian=MixedGaussian,
                     plot_clusters=plot_clusters, sparseaeh_details=sparseaeh_details)
    if method in ('rsf', 'mefisto'):
        import anndata as ad
        namespace['ad'] = ad
    if method == 'spatialde':
        import SpatialDE
        namespace['SpatialDE'] = SpatialDE
    if method == 'rsf':
        import tensorflow as tf
        from tensorflow_probability import math as tm
        from nsf_paper.models import sf
        from nsf_paper.utils import misc, preprocess, training, postprocess
        tf.config.set_visible_devices([], 'GPU')
        namespace.update(tf=tf, tfk=tm.psd_kernels, sf=sf, misc=misc,
                         preprocess=preprocess, training=training, postprocess=postprocess)
    if method == 'mefisto':
        from mofapy2.run.entry_point import entry_point
        namespace['entry_point'] = entry_point

    def reset_seed():
        random.seed(seed)
        np.random.seed(seed)
        if method == 'rsf':
            tf.random.set_seed(seed)
            sf.rng = np.random.default_rng(seed)

    namespace['reset_seed'] = reset_seed
    reset_seed()
    plt.show = lambda: None
    return namespace


def save_full_result(ns, output):
    """Standalone full GEM has no sparse fit with which to compute agreement."""
    np, pd = ns['np'], ns['pd']
    model = ns['gaussian_crc_full']
    data = ns['crc_gene_standardized']
    pd.DataFrame({'gene': data.columns, 'cluster': model.labels}).to_csv(
        output / 'full_covariance_gem_genes.csv', index=False)
    pd.DataFrame(model.mean, index=data.index).to_csv(output / 'full_covariance_gem_means.csv')
    np.savez_compressed(output / 'full_covariance_gem_fit.npz', mean=model.mean,
                        labels=model.labels, omega=model.omega, pi=model.pi,
                        sigma_sq=model.sigma_sq, delta=model.delta,
                        log_likelihood_history=model.log_likelihood_history)
    np.savez_compressed(output / 'gem_initialization.npz', sampled_gene_indices=ns['crc_gem_sample'],
                        **ns['crc_gem_initial'])
    ns['plot_clusters'](model, s=2, invert_y=False,
                        save=str(output / 'full_covariance_gem.png'))


def execute_workflow(args, output, status, update):
    update('benchmark_imports')
    from SparseAEH.benchmark_logging import BenchmarkRecorder
    from threadpoolctl import threadpool_limits

    cells = load_cells(args.notebook)
    prefix = METHODS[args.method]
    selected = ['crc-config', 'crc-input', 'crc-preprocess', 'crc-shared',
                'crc-reference', 'crc-metric-functions']
    if args.method == 'full-covariance':
        selected.append('crc-sparse-fit')
    selected += ['crc-' + prefix + '-fit']
    if args.method != 'full-covariance':
        selected.append('crc-' + prefix + '-output')
    selected.append('crc-' + prefix + '-score')
    atomic_json(output / 'workflow_sources.json', {key: cells[key] for key in selected})
    recorder = BenchmarkRecorder('run_crc.py:' + args.method, output_dir=output / 'logs',
                                 seed=args.seed, persist_peak=True)
    status.update(environment_file=str(recorder.environment_path), run_log=str(recorder.runs_path))
    with recorder.run(args.method + ' whole script', 'CRC_genes',
                      'imports, loading, preprocessing, fitting, epoch output, final output and scoring',
                      parameters={'selected_method': args.method, 'seed': args.seed,
                                  'threads': args.threads}, device='cpu') as workflow:
        status['whole_run_peak_file'] = str(workflow.peak_path)
        update('imports')
        stages = StageRecorder(output)
        with stages.stage('comparison_imports'):
            ns = load_namespace(args.method, args.seed)
        ns['display'] = print
        ns['_crc_stage'] = stages.stage
        recorder._write_environment()
        overrides = {
            'CRC_RESULTS_ROOT': args.output_dir, 'crc_bench': recorder, 'crc_gene_output': output,
            'CRC_RCTD_CSV': None if args.no_reference else args.rctd_csv,
            'CRC_RUN_SPATIALDE': args.method == 'spatialde', 'CRC_RUN_RSF': args.method == 'rsf',
            'CRC_RUN_MEFISTO': args.method == 'mefisto',
            'CRC_RUN_FULL_COVARIANCE': args.method == 'full-covariance',
        }
        ns['_crc_script_overrides'] = overrides
        if args.length_scale_um is not None:
            overrides['CRC_LENGTH_SCALE_UM'] = args.length_scale_um

        def execute(cell_id, initialize_only=False):
            update(cell_id)
            print('Stage:', cell_id, flush=True)
            with stages.stage(cell_id + (':initialization_only' if initialize_only else '')):
                exec(compile_cell(cells[cell_id], cell_id,
                                  overrides=overrides if cell_id == 'crc-config' else None,
                                  initialize_only=initialize_only,
                                  need_anndata=not (cell_id == 'crc-shared' and args.method not in ('rsf', 'mefisto')),
                                  trace_stages=cell_id.endswith('-fit') or cell_id == 'crc-config'), ns)
            if cell_id == 'crc-config':
                ns['display'] = print
                status['input_shape'] = list(ns['adata_crc_genes'].X.shape)
            if cell_id == 'crc-preprocess':
                status['retained_shape'] = list(ns['crc_gene_input'].shape)
            update(cell_id + ':completed')

        with threadpool_limits(limits=args.threads):
            from threadpoolctl import threadpool_info
            atomic_json(output / 'numerical_environment.json', {
                'python_executable': sys.executable, 'requested_threads': args.threads,
                'threadpools': threadpool_info(), 'resource_limits': resource_limits(),
                'packages': {name: getattr(sys.modules.get(name), '__version__', None)
                             for name in ('numpy', 'scipy', 'tensorflow', 'sklearn')},
            })
            for cell_id in selected[:6]:
                execute(cell_id)
            # These raw inputs have already been summarized in the saved tables.
            for name in ('adata_crc_genes', 'adata_impt_all', 'crc_gene_expr'):
                ns.pop(name, None)
            gc.collect()
            # Persist effective pools immediately before fitting, not just at exit.
            atomic_json(output / 'threadpools_before_fit.json', threadpool_info())
            if args.method == 'full-covariance':
                execute('crc-sparse-fit', initialize_only=True)
            execute('crc-' + prefix + '-fit')
            staging = output / 'final.partial'
            staging.mkdir()
            ns['crc_gene_output'] = staging
            update('saving_final_results')
            if args.method == 'full-covariance':
                save_full_result(ns, staging)
            else:
                execute('crc-' + prefix + '-output')
            atomic_json(staging / 'COMPLETE.json', {'method': args.method,
                        'files': sorted(p.name for p in staging.iterdir())})
            staging.rename(output / 'final')
            ns['crc_gene_output'] = output
            status['final_results'] = str(output / 'final')
            execute('crc-' + prefix + '-score')
            workflow.details.update(selected_method=args.method,
                                    input_shape=status['input_shape'], retained_shape=status['retained_shape'])


def new_output(args):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    kind = 'preflight_' if args.preflight_only else ''
    output = args.output_dir.expanduser().resolve() / (
        'crc_' + kind + args.method + '_' + stamp + '_' + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    return output


def preflight(args, output, update):
    """Small numerical smoke test; not evidence that HD-sized operations are safe."""
    update('preflight_imports')
    import numpy as np
    import scipy
    from scipy.linalg import cho_factor, cho_solve, eigh
    from threadpoolctl import threadpool_info, threadpool_limits
    from SparseAEH import MixedGaussian
    stages = StageRecorder(output)
    with threadpool_limits(limits=args.threads):
        atomic_json(output / 'numerical_environment.json', {
            'numpy': np.__version__, 'scipy': scipy.__version__,
            'threadpools': threadpool_info(), 'python_executable': sys.executable})
        rng = np.random.default_rng(args.seed)
        with stages.stage('preflight:matrix_multiply_cholesky_eigendecomposition'):
            a = rng.normal(size=(256, 256))
            covariance = a @ a.T + np.eye(256)
            b = rng.normal(size=(256, 3))
            solution = cho_solve(cho_factor(covariance), b)
            np.testing.assert_allclose(covariance @ solution, b, atol=1e-10)
            assert np.isfinite(eigh(covariance, eigvals_only=True)).all()
        with stages.stage('preflight:small_full_covariance_gem'):
            import random
            random.seed(args.seed)
            np.random.seed(args.seed)
            model = MixedGaussian(rng.uniform(size=(32, 2)), group_size=32, d=0, kernel='rbf', l=1.0)
            model.run_cluster(rng.normal(size=(32, 30)), 3, iter=2, covariance_update='line_search')
            assert np.isfinite(model.mean).all()
        atomic_json(output / 'preflight.json', {
            'status': 'ok', 'scope': 'small NumPy/SciPy operations and 2 full GEM iterations',
            'note': 'Does not rule out size-dependent BLAS faults or insufficient CRC memory.'})


def run(args, redirect_console=True):
    args.output_dir = args.output_dir.expanduser().resolve()
    args.notebook = args.notebook.expanduser().resolve()
    args.rctd_csv = args.rctd_csv.expanduser().resolve()
    output = args.worker_output.resolve() if args.worker_output else new_output(args)
    started = time.perf_counter()
    status = dict(status='running', pid=os.getpid(), method=args.method, arguments=vars(args).copy(),
                  started_utc=datetime.now(timezone.utc).isoformat(), stage='startup',
                  python_executable=sys.executable, command=sys.argv,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  diagnostics_sha256=hashlib.sha256(Path(__file__).with_name('crc_diagnostics.py').read_bytes()).hexdigest(),
                  resource_limits=resource_limits(),
                  note='If killed, status may remain running. This is not proof of OOM. Ignore .partial directories.')

    def update(stage):
        status.update(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.perf_counter() - started)
        atomic_json(output / 'run.json', status)

    update('startup')
    print('CRC results:', output, flush=True)
    print('Console log:', output / 'console.log', flush=True)
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['MPLBACKEND'] = 'Agg'
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS'):
        os.environ[key] = str(args.threads)

    def work():
        try:
            if args.preflight_only:
                preflight(args, output, update)
            else:
                status['notebook_sha256'] = hashlib.sha256(args.notebook.read_bytes()).hexdigest()
                execute_workflow(args, output, status, update)
        except BaseException as exc:
            status.update(status='error', error=repr(exc), error_message=str(exc),
                          exception_type=type(exc).__module__ + '.' + type(exc).__name__,
                          error_kind='allocation_failure' if isinstance(exc, MemoryError) else 'python_error')
            update(status['stage'])
            traceback.print_exc()
            raise
        else:
            status['status'] = 'ok'
            update('completed')
            atomic_json(output / 'COMPLETE.json', {'method': args.method, 'status': 'ok'})
            print('Completed:', output, flush=True)

    was_enabled = faulthandler.is_enabled()
    with (output / 'fault_tracebacks.log').open('a') as fault_log:
        faulthandler.enable(file=fault_log, all_threads=True)
        if args.traceback_interval_minutes:
            faulthandler.dump_traceback_later(args.traceback_interval_minutes * 60,
                                            repeat=True, file=fault_log)
        try:
            if redirect_console:
                with console_log(output / 'console.log'):
                    work()
            else:
                work()
        finally:
            faulthandler.cancel_dump_traceback_later()
            faulthandler.disable()
            if was_enabled:
                faulthandler.enable()
    return output


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parse_args(argv)
    if args.worker_output:
        run(args, redirect_console=False)
        return 0
    output = new_output(args)
    print('CRC results:', output, flush=True)
    command = [sys.executable, '-u', str(Path(__file__).resolve()), *argv,
               '--worker-output', str(output)]
    report = supervise(command, output,
                       time_limit_seconds=args.time_limit_hours * 3600 if args.time_limit_hours else None,
                       rss_limit_bytes=args.rss_limit_gib * 2**30 if args.rss_limit_gib else None)
    print('Outcome:', report['outcome'], '->', output / 'outcome.json', flush=True)
    return 0 if report['outcome'] == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())
