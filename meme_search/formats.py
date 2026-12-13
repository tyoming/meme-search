import csv
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile


QUERY_FIELDS = ('query_id', 'query', 'query_type', 'split')
RUN_FIELDS = ('system', 'query_id', 'meme_id', 'rank', 'score')
QREL_FIELDS = ('query_id', 'meme_id', 'relevance')


@dataclass(frozen=True)
class Document:
    meme_id: str
    image_path: str
    text: str
    source_url: str | None = None


@dataclass(frozen=True)
class Query:
    query_id: str
    query: str
    query_type: str
    split: str


@dataclass(frozen=True)
class RunRow:
    system: str
    query_id: str
    meme_id: str
    rank: int
    score: float


def read_tsv(path, fields):
    with Path(path).open(encoding='utf-8-sig', newline='') as file:
        reader = csv.reader(file, delimiter='\t')
        if tuple(next(reader, [])) != fields:
            raise ValueError(f'{path}: expected header {fields}')
        for number, values in enumerate(reader, 2):
            if len(values) != len(fields):
                raise ValueError(f'{path}:{number}: expected {len(fields)} columns')
            yield values


def write_tsv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            writer = csv.writer(file, delimiter='\t', lineterminator='\n')
            writer.writerow(fields)
            writer.writerows(rows)
            file.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_corpus(path):
    documents = {}
    with Path(path).open(encoding='utf-8') as file:
        for line in file:
            document = Document(**json.loads(line))
            if (not document.meme_id or not document.image_path or not document.text.strip()
                    or document.meme_id in documents):
                raise ValueError(f'{path}: invalid or duplicate document {document.meme_id!r}')
            documents[document.meme_id] = document
    return documents


def load_queries(path):
    queries = {}
    for query_id, query, query_type, split in read_tsv(path, QUERY_FIELDS):
        if not all((query_id, query.strip(), query_type, split)) or query_id in queries:
            raise ValueError(f'{path}: invalid or duplicate query {query_id!r}')
        queries[query_id] = Query(query_id, query, query_type, split)
    return queries


def load_runs(paths):
    groups = defaultdict(list)
    for path in paths:
        for system, query_id, meme_id, rank, score in read_tsv(path, RUN_FIELDS):
            row = RunRow(system, query_id, meme_id, int(rank), float(score))
            if not all((system, query_id, meme_id)) or row.rank < 1 or not math.isfinite(row.score):
                raise ValueError(f'{path}: invalid run entry {row}')
            groups[system, query_id].append(row)

    for key, rows in groups.items():
        rows.sort(key=lambda row: row.rank)
        if [row.rank for row in rows] != list(range(1, len(rows) + 1)):
            raise ValueError(f'{key}: ranks must be consecutive and start at 1')
        if len({row.meme_id for row in rows}) != len(rows):
            raise ValueError(f'{key}: duplicate document in the same ranking')
    return groups


def load_qrels(path, allow_blank=False):
    grades = {}
    for query_id, meme_id, grade in read_tsv(path, QREL_FIELDS):
        key = query_id, meme_id
        if not query_id or not meme_id or key in grades:
            raise ValueError(f'{path}: invalid or duplicate qrel {key}')
        if grade in ('0', '1', '2'):
            grades[key] = int(grade)
        elif allow_blank and grade == '':
            grades[key] = None
        else:
            raise ValueError(f'{path}: invalid relevance for {key}: {grade!r}')
    return grades


def save_qrels(path, grades):
    write_tsv(path, QREL_FIELDS, ((q, m, grades[q, m]) for q, m in sorted(grades)))
