import argparse
import json
import tomllib
import zipfile
from dataclasses import asdict
from pathlib import Path

from .bm25 import BM25
from .corpus import prepare_corpus
from .evaluation import evaluate, export_pool, merge_grades, select_queries, validate_references
from .formats import load_corpus, load_qrels, load_queries, load_runs
from .labeling import serve_labels


def read_config(path):
    with Path(path).open('rb') as file:
        return tomllib.load(file)


def print_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def reproduce(args):
    config = read_config(args.config)
    if 'dense' in config:
        from .experiments import reproduce_full

        print_json(reproduce_full(args.config, prepare_only=args.prepare_only))
        return

    corpus = config['corpus']
    options = config['evaluation']
    output = Path(options['output'])
    manifest = output / 'corpus/corpus.jsonl'
    prepare_corpus(corpus['archive'], manifest.parent, corpus['md5'], corpus['minimum'], corpus.get('sample_size'))
    documents = load_corpus(manifest)
    queries = load_queries(options['queries'])
    if 'query_ids' in options:
        queries = {key: queries[key] for key in options['query_ids']}
    selected = select_queries(queries, 'test')
    run_path = output / 'run.tsv'
    BM25(documents, **config['bm25']).write_run(run_path, queries, options['run_depth'])
    runs = load_runs([run_path])
    grades = {} if args.prepare_only else load_qrels(options['qrels'])
    validate_references(runs, grades, queries, documents)
    pending = export_pool(output / 'pool_pending.tsv', runs, selected, grades, options['seed'])
    if args.prepare_only:
        print_json({'documents': len(documents), 'test_queries': len(selected), 'pairs_to_judge': pending})
        return
    print_json(evaluate(runs, grades, selected, ['bm25'], options['run_depth'], output))


def search(args):
    if args.mode == 'bm25' and not args.use_config:
        documents = load_corpus(args.corpus)
        index = BM25(documents, args.k1, args.b)
        hits = index.search(args.query, args.limit)
    else:
        from .engine import SearchEngine

        engine = SearchEngine.from_config(args.config, corpus_path=args.corpus if args.corpus_explicit else None)
        documents = engine.documents
        hits = engine.search(args.query, mode=args.mode, limit=args.limit)
    print_json([
        asdict(hit) | {'text': documents[hit.meme_id].text, 'image_path': documents[hit.meme_id].image_path}
        for hit in hits
    ])


def evaluation_inputs(args):
    queries = load_queries(args.queries)
    documents = load_corpus(args.corpus)
    runs = load_runs(args.run)
    grades = load_qrels(args.qrels) if args.qrels else {}
    validate_references(runs, grades, queries, documents)
    return runs, grades, select_queries(queries, args.split)


def pool(args):
    runs, grades, queries = evaluation_inputs(args)
    print_json({'pairs_to_judge': export_pool(args.output, runs, queries, grades, args.seed)})


def measure(args):
    runs, grades, queries = evaluation_inputs(args)
    systems = args.systems or sorted({system for system, query_id in runs if query_id in queries})
    print_json(evaluate(runs, grades, queries, systems, args.depth, args.output))


def label(args):
    documents = load_corpus(args.corpus)
    queries = load_queries(args.queries)
    sheet = load_qrels(args.pool, allow_blank=True)
    grades = load_qrels(args.qrels) if args.qrels else {}
    validate_references({}, sheet, queries, documents)
    validate_references({}, grades, queries, documents)
    grades.update({key: grade for key, grade in sheet.items() if grade is not None})
    serve_labels(list(sheet), grades, queries, documents, args.corpus, args.output, args.port)


def merge(args):
    grades = [load_qrels(source, allow_blank=True) for source in args.inputs]
    print_json({'judged_pairs': merge_grades(grades, args.output)})


def compare(args):
    from .significance import compare as run_comparisons

    count = run_comparisons(args.metrics, read_config(args.config), args.split, args.output)
    print_json({'comparisons': count})


def cmd_build_indexes(args):
    from .experiments import build_all_indexes

    print_json(build_all_indexes(args.config, force=args.force))


def cmd_ivf_bench(args):
    from .experiments import benchmark_ivf

    nprobes = tuple(int(x) for x in args.nprobes.split(','))
    print_json(benchmark_ivf(args.config, args.output, nprobes=nprobes, passes=args.passes, warmups=args.warmups, seed=args.seed))


def cmd_latency_bench(args):
    from .experiments import benchmark_latency

    print_json(benchmark_latency(args.config, args.output, passes=args.passes, warmups=args.warmups, seed=args.seed))


def cmd_run_dev(args):
    from .experiments import run_dev_suite

    print_json(run_dev_suite(args.config, args.output))


def cmd_run_test(args):
    from .experiments import run_test_suite

    print_json(run_test_suite(args.config, args.output))


def cmd_select_dev(args):
    from .experiments import select_dev_params

    print_json(select_dev_params(args.runs, args.queries, args.qrels, args.output, split=args.split))


def cmd_finalize(args):
    from .experiments import finalize_evaluation

    print_json(finalize_evaluation(
        args.run, args.queries, args.qrels, args.comparisons, args.traces, args.output,
        split=args.split, clip_focus_mode=args.clip_focus,
    ))


def cmd_serve(args):
    from .web import serve_search

    serve_search(args.config, args.corpus, args.port, explorer=args.command == 'serve-explorer')


def cmd_optimize_bench(args):
    from .optimization import run_optimization_suite

    print_json(run_optimization_suite(args.config, args.output, seed=args.seed))


def cmd_plot_figures(args):
    from .charts import generate_all_figures

    print_json({'figures': generate_all_figures(args.final_dir, args.opt_dir, args.latency, args.output)})


def parser():
    root = argparse.ArgumentParser(prog='meme_search')
    commands = root.add_subparsers(dest='command', required=True)

    cp2 = commands.add_parser('reproduce', help='rebuild corpus, indexes, runs and metrics from config')
    cp2.add_argument('--config', default='configs/cp2.toml')
    cp2.add_argument('--prepare-only', action='store_true')
    cp2.set_defaults(handler=reproduce)

    retrieve = commands.add_parser('search', help='search the corpus in any supported mode')
    retrieve.add_argument('query')
    retrieve.add_argument('--mode', default='bm25')
    retrieve.add_argument('--config', default='configs/final.toml')
    retrieve.add_argument('--use-config', action='store_true')
    retrieve.add_argument('--corpus', default='artifacts/cp2/corpus/corpus.jsonl')
    retrieve.add_argument('--limit', type=int, default=10)
    retrieve.add_argument('--k1', type=float, default=1.2)
    retrieve.add_argument('--b', type=float, default=0.75)
    retrieve.set_defaults(handler=search)

    web = commands.add_parser('serve', help='start the local Meme Search website')
    web.add_argument('--config', default='configs/final.toml')
    web.add_argument('--corpus', help='override the corpus manifest in the config')
    web.add_argument('--port', type=int, default=8000)
    web.set_defaults(handler=cmd_serve)

    explorer = commands.add_parser('serve-explorer', help='start the separate Meme Ranking Explorer website')
    explorer.add_argument('--config', default='configs/final.toml')
    explorer.add_argument('--corpus', help='override the corpus manifest in the config')
    explorer.add_argument('--port', type=int, default=8001)
    explorer.set_defaults(handler=cmd_serve)

    evaluator = argparse.ArgumentParser(add_help=False)
    evaluator.add_argument('--run', action='append', required=True)
    evaluator.add_argument('--queries', default='data/eval/queries.tsv')
    evaluator.add_argument('--corpus', default='artifacts/cp2/corpus/corpus.jsonl')
    evaluator.add_argument('--split', default='test')
    evaluator.add_argument('--output', required=True)

    pooling = commands.add_parser('pool', parents=[evaluator], help='export new pairs from the pooled top 10')
    pooling.add_argument('--qrels')
    pooling.add_argument('--seed', type=int, default=20260605)
    pooling.set_defaults(handler=pool)

    metrics = commands.add_parser('evaluate', parents=[evaluator], help='score runs on a common set of qrels')
    metrics.add_argument('--qrels', required=True)
    metrics.add_argument('--systems', nargs='+')
    metrics.add_argument('--depth', type=int, default=50)
    metrics.set_defaults(handler=measure)

    judging = commands.add_parser('label', help='open the local relevance judging interface')
    judging.add_argument('--queries', default='data/eval/queries.tsv')
    judging.add_argument('--corpus', default='artifacts/cp2/corpus/corpus.jsonl')
    judging.add_argument('--pool', required=True)
    judging.add_argument('--qrels')
    judging.add_argument('--output', required=True)
    judging.add_argument('--port', type=int, default=8000)
    judging.set_defaults(handler=label)

    merging = commands.add_parser('merge-qrels', help='combine judgments and report conflicts')
    merging.add_argument('inputs', nargs='+')
    merging.add_argument('--output', required=True)
    merging.set_defaults(handler=merge)

    stats = commands.add_parser('compare', help='run planned paired significance tests')
    stats.add_argument('--metrics', required=True)
    stats.add_argument('--config', default='configs/comparisons.toml')
    stats.add_argument('--split', default='test')
    stats.add_argument('--output', required=True)
    stats.set_defaults(handler=compare)

    build_idx = commands.add_parser('build-indexes', help='build and validate MiniLM, IVF, and CLIP A/B artifacts')
    build_idx.add_argument('--config', default='configs/final.toml')
    build_idx.add_argument('--force', action='store_true')
    build_idx.set_defaults(handler=cmd_build_indexes)

    ivf_b = commands.add_parser('ivf-bench', help='sweep IVF nprobe vs exact search on dev and test')
    ivf_b.add_argument('--config', default='configs/dev.toml')
    ivf_b.add_argument('--output', default='artifacts/benchmarks/ivf')
    ivf_b.add_argument('--nprobes', default='1,2,4,8,16,32,64')
    ivf_b.add_argument('--passes', type=int, default=12)
    ivf_b.add_argument('--warmups', type=int, default=2)
    ivf_b.add_argument('--seed', type=int, default=20260605)
    ivf_b.set_defaults(handler=cmd_ivf_bench)

    lat_b = commands.add_parser('latency-bench', help='measure cold-start and steady-state per-stage CPU latencies')
    lat_b.add_argument('--config', default='configs/final.toml')
    lat_b.add_argument('--output', default='artifacts/benchmarks/latency')
    lat_b.add_argument('--passes', type=int, default=12)
    lat_b.add_argument('--warmups', type=int, default=2)
    lat_b.add_argument('--seed', type=int, default=20260605)
    lat_b.set_defaults(handler=cmd_latency_bench)

    r_dev = commands.add_parser('run-dev', help='run dev tuning/ablation suite and export pool_dev.tsv')
    r_dev.add_argument('--config', default='configs/dev.toml')
    r_dev.add_argument('--output', default='artifacts/dev')
    r_dev.set_defaults(handler=cmd_run_dev)

    r_test = commands.add_parser('run-test', help='run all 9 test systems and export team pooling files')
    r_test.add_argument('--config', default='configs/final.toml')
    r_test.add_argument('--output', default='artifacts/final')
    r_test.set_defaults(handler=cmd_run_test)

    s_dev = commands.add_parser('select-dev', help='choose dev hyperparameters from labeled dev qrels')
    s_dev.add_argument('--runs', default='artifacts/dev/runs_dev.tsv')
    s_dev.add_argument('--queries', default='data/eval/queries.tsv')
    s_dev.add_argument('--qrels', required=True)
    s_dev.add_argument('--split', default='dev')
    s_dev.add_argument('--output', default='artifacts/dev/selection')
    s_dev.set_defaults(handler=cmd_select_dev)

    fin = commands.add_parser('finalize', help='evaluate, run paired tests, and extract 5-failure trace analysis')
    fin.add_argument('--run', action='append', required=True)
    fin.add_argument('--queries', default='data/eval/queries.tsv')
    fin.add_argument('--qrels', required=True)
    fin.add_argument('--comparisons', default='configs/comparisons.toml')
    fin.add_argument('--traces', default='artifacts/final/stage_traces.jsonl')
    fin.add_argument('--split', default='test')
    fin.add_argument('--clip-focus', default='clip_rerank')
    fin.add_argument('--output', default='artifacts/final')
    fin.set_defaults(handler=cmd_finalize)

    opt_b = commands.add_parser('optimize-bench', help='run vector analytics, PCA/SQ8/IVF-PQ compression, model optimization, and hardware profile')
    opt_b.add_argument('--config', default='configs/final.toml')
    opt_b.add_argument('--output', default='artifacts/benchmarks/optimization')
    opt_b.add_argument('--seed', type=int, default=20260605)
    opt_b.set_defaults(handler=cmd_optimize_bench)

    plots = commands.add_parser('plot-figures', help='render PNG summary figures from evaluation and optimization artifacts')
    plots.add_argument('--final-dir', default='artifacts/final')
    plots.add_argument('--opt-dir', default='artifacts/benchmarks/optimization')
    plots.add_argument('--latency', default='artifacts/benchmarks/latency/latency.tsv')
    plots.add_argument('--output', default='artifacts/figures')
    plots.set_defaults(handler=cmd_plot_figures)

    return root


def main():
    root = parser()
    args = root.parse_args()
    if args.command == 'search':
        import sys
        args.corpus_explicit = '--corpus' in sys.argv
    try:
        args.handler(args)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        root.exit(2, f'{root.prog}: {error}\n')
    except KeyboardInterrupt:
        root.exit()


if __name__ == '__main__':
    main()
