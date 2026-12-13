import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode('utf-8'))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_text_atomic(path: str | Path, content: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', encoding='utf-8', newline='\n', dir=target.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return target


def write_json(path: str | Path, payload: object) -> Path:
    return write_text_atomic(path, json.dumps(payload, ensure_ascii=False, indent=2) + '\n')


def save_npy_atomic(path: str | Path, array: np.ndarray) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('wb', dir=target.parent, delete=False, suffix='.npy') as handle:
        temporary = Path(handle.name)
        try:
            np.save(handle, array)
            handle.close()
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return target


def save_meme_ids(path: str | Path, meme_ids: list[str]) -> Path:
    lines = ['meme_id', *meme_ids]
    return write_text_atomic(path, '\n'.join(lines) + '\n')


def load_meme_ids(path: str | Path) -> list[str]:
    lines = Path(path).read_text(encoding='utf-8').splitlines()
    if not lines or lines[0] != 'meme_id':
        raise ValueError(f'{path}: expected meme_id header')
    ids = lines[1:]
    if len(ids) != len(set(ids)) or any(not item for item in ids):
        raise ValueError(f'{path}: invalid or duplicate meme_id entries')
    return ids


def cache_matches(meta_path: str | Path, expected: dict) -> bool:
    meta_path = Path(meta_path)
    if not meta_path.is_file():
        return False
    try:
        actual = json.loads(meta_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return False
    return all(actual.get(key) == value for key, value in expected.items())


def _git_info() -> dict:
    info = {'commit': None, 'dirty': None}
    try:
        commit = subprocess.run(
            ['git', 'rev-parse', 'HEAD'], check=True, capture_output=True, text=True,
        ).stdout.strip()
        status = subprocess.run(
            ['git', 'status', '--porcelain'], check=True, capture_output=True, text=True,
        ).stdout.strip()
        info['commit'] = commit
        info['dirty'] = bool(status)
        info['status_lines'] = status.splitlines() if status else []
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def _package_versions() -> dict[str, str]:
    packages = (
        'numpy', 'scipy', 'Pillow', 'torch', 'sentence-transformers',
        'transformers', 'scikit-learn', 'onnxruntime', 'huggingface-hub', 'tokenizers',
    )
    versions = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def _cpu_model() -> str:
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding='utf-8', errors='ignore').splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    return platform.processor() or platform.machine()


def collect_manifest(command: str, config_path: str | Path | None = None, **extra) -> dict:
    manifest = {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'command': command,
        'config_path': str(config_path) if config_path else None,
        'config_sha256': sha256_file(config_path) if config_path and Path(config_path).is_file() else None,
        'git': _git_info(),
        'python': platform.python_version(),
        'platform': platform.platform(),
        'cpu_model': _cpu_model(),
        'cpu_count': os.cpu_count(),
        'thread_env': {
            key: os.environ.get(key)
            for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'TORCH_NUM_THREADS')
        },
        'packages': _package_versions(),
    }
    manifest.update(extra)
    return manifest
