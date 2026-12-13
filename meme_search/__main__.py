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
    documents = load_corpus(args.corpus)
    index = BM25(documents, args.k1, args.b)
    print_json([
        asdict(hit) | {'text': documents[hit.meme_id].text, 'image_path': documents[hit.meme_id].image_path}
        for hit in index.search(args.query, args.limit)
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


def parser():
    root = argparse.ArgumentParser(prog='meme_search')
    commands = root.add_subparsers(dest='command', required=True)

    cp2 = commands.add_parser('reproduce', help='rebuild the Memotion BM25 package')
    cp2.add_argument('--config', default='configs/cp2.toml')
    cp2.add_argument('--prepare-only', action='store_true')
    cp2.set_defaults(handler=reproduce)

    retrieve = commands.add_parser('search', help='search the corpus with BM25')
    retrieve.add_argument('query')
    retrieve.add_argument('--corpus', default='artifacts/cp2/corpus/corpus.jsonl')
    retrieve.add_argument('--limit', type=int, default=10)
    retrieve.add_argument('--k1', type=float, default=1.2)
    retrieve.add_argument('--b', type=float, default=0.75)
    retrieve.set_defaults(handler=search)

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
    return root


def main():
    root = parser()
    args = root.parse_args()
    try:
        args.handler(args)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        root.exit(2, f'{root.prog}: {error}\n')
    except KeyboardInterrupt:
        root.exit()


if __name__ == '__main__':
    main()
