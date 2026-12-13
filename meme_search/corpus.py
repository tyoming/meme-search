import csv
import hashlib
import io
import json
import os
import shutil
import warnings
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, TemporaryFile

from PIL import Image, ImageOps

from .formats import write_tsv
from .bm25 import tokenize


ZENODO_MD5 = '6ef0ae702a87b3b3526eae1cd61ab98c'
VERSION = 'Memotion Analysis, SemEval-2020 Task 8, Zenodo v1 (3960165), training_data.zip'
NULL_TEXT = {'', 'nan', 'none', 'null'}
LABELS = 'memotion_dataset_7k/labels.csv'
SOURCES = 'memotion_dataset_7k/reference.csv'


def read_archive_csv(archive, path):
    with archive.open(path) as file:
        return list(csv.DictReader(io.TextIOWrapper(file, encoding='utf-8-sig', newline='')))


def archive_digests(path):
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            md5.update(block)
            sha256.update(block)
    return md5.hexdigest(), sha256.hexdigest()


def extract_text(row):
    for field in ('text_corrected', 'text_ocr'):
        text = ' '.join((row[field] or '').split())
        if text.casefold() not in NULL_TEXT and tokenize(text):
            return field, text
    return None, None


def make_thumbnail(payload, destination):
    with warnings.catch_warnings():
        warnings.simplefilter('error', Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(payload)) as source:
            source.load()
            image = ImageOps.exif_transpose(source)
            image.thumbnail((320, 320), Image.Resampling.LANCZOS)
            if 'A' in image.getbands() or 'transparency' in image.info:
                background = Image.new('RGBA', image.size, 'white')
                image = Image.alpha_composite(background, image.convert('RGBA'))
            image = image.convert('RGB')
    image.save(destination, 'JPEG', quality=88)


def collect_documents(archive, target, sample_size):
    paths = defaultdict(list)
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if not info.is_dir() and path.parts[:2] == ('memotion_dataset_7k', 'images'):
            paths[path.name].append(info)

    source_urls = {}
    if SOURCES in archive.namelist():
        for row in read_archive_csv(archive, SOURCES):
            name = (row['image_name'] or '').strip()
            url = (row['image_url'] or '').strip()
            if name and url.startswith(('https://', 'http://')):
                source_urls.setdefault(name, url)

    rows = sorted(read_archive_csv(archive, LABELS), key=lambda row: (row['image_name'] or '').strip())
    seen = {}
    used_names = set()
    exclusions = []
    sources = Counter()
    with (target / 'corpus.jsonl').open('w', encoding='utf-8', newline='\n') as manifest:
        for position, row in enumerate(rows, 1):
            if sample_size is not None and len(seen) >= sample_size:
                break
            name = (row['image_name'] or '').strip()
            if len(paths[name]) != 1 or '/' in name or '\\' in name:
                reason = 'missing_image' if not paths[name] else 'ambiguous_image'
                exclusions.append((position, name, reason, ''))
                continue
            field, text = extract_text(row)
            if text is None:
                exclusions.append((position, name, 'unusable_text', ''))
                continue
            try:
                payload = archive.read(paths[name][0])
            except (zipfile.BadZipFile, OSError):
                exclusions.append((position, name, 'broken_image_entry', ''))
                continue
            digest = hashlib.sha256(payload).digest()
            if digest in seen:
                exclusions.append((position, name, 'exact_duplicate', seen[digest]))
                continue
            if name in used_names:
                exclusions.append((position, name, 'duplicate_meme_id', ''))
                continue
            image_path = f'thumbnails/{name}.jpg'
            try:
                make_thumbnail(payload, target / image_path)
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning):
                exclusions.append((position, name, 'decode_error', ''))
                continue
            seen[digest] = name
            used_names.add(name)
            sources[field] += 1
            record = {'meme_id': name, 'image_path': image_path, 'text': text}
            if name in source_urls:
                record['source_url'] = source_urls[name]
            manifest.write(json.dumps(record, ensure_ascii=False) + '\n')
    return len(rows), sources, exclusions


def prepare_corpus(archive_path, output, expected_md5=ZENODO_MD5, minimum=5000, sample_size=None):
    if minimum < 1 or (sample_size is not None and sample_size < 1):
        raise ValueError('corpus sizes must be positive')
    md5, sha256 = archive_digests(archive_path)
    if md5 != expected_md5:
        raise ValueError(f'archive MD5: expected {expected_md5}, got {md5}')

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging, TemporaryFile() as inner_file:
        target = Path(staging)
        (target / 'thumbnails').mkdir()
        with zipfile.ZipFile(archive_path) as outer, outer.open('training_data.zip') as inner_source:
            shutil.copyfileobj(inner_source, inner_file)
        with zipfile.ZipFile(inner_file) as archive:
            row_count, text_sources, exclusions = collect_documents(archive, target, sample_size)

        count = sum(text_sources.values())
        reports = {
            'dataset': VERSION,
            'archive_md5': md5,
            'archive_sha256': sha256,
            'manifest_sha256': hashlib.sha256((target / 'corpus.jsonl').read_bytes()).hexdigest(),
            'archive_label_rows': row_count,
            'processed_label_rows': count + len(exclusions),
            'documents': count,
            'text_sources': dict(sorted(text_sources.items())),
            'exclusions': dict(sorted(Counter(row[2] for row in exclusions).items())),
            'sample_size': sample_size,
        }
        (target / 'corpus_report.json').write_text(json.dumps(reports, indent=2) + '\n', encoding='utf-8')
        write_tsv(target / 'corpus_exclusions.tsv', ('processing_order', 'image_name', 'reason', 'kept_meme_id'), exclusions)

        required = minimum if sample_size is None else sample_size
        if count < required:
            for filename in ('corpus_report.json', 'corpus_exclusions.tsv'):
                os.replace(target / filename, output / filename)
            raise ValueError(f'corpus has {count} documents; expected at least {required}; see {output / "corpus_report.json"}')

        (output / 'thumbnails').mkdir(exist_ok=True)
        for image_path in (target / 'thumbnails').iterdir():
            os.replace(image_path, output / 'thumbnails' / image_path.name)
        for filename in ('corpus_report.json', 'corpus_exclusions.tsv', 'corpus.jsonl'):
            os.replace(target / filename, output / filename)
    return reports
