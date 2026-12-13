import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .cache import cache_matches, load_meme_ids, save_meme_ids, save_npy_atomic, sha256_file, write_json
from .dense import normalize_rows, validate_query_vector, validate_unit_vectors

CLIP_REPO_ID = 'Xenova/clip-vit-base-patch32'
CLIP_REVISION = '6b7c523703ae26e39be4b03774966f8571c7f523'
CLIP_VISION_FILE = 'onnx/vision_model_int8.onnx'
CLIP_VISION_INT8_SHA256 = '0ab0c1b3ace708e539633af1744d5a95247fe4e14d3e08ff197ef82a6cb9bd93'
CLIP_TEXT_FILE = 'onnx/text_model.onnx'
CLIP_TEXT_INT8_FILE = 'onnx/text_model_int8.onnx'
CLIP_DIM = 512
CLIP_MAX_TOKENS = 77
CLIP_EOS_TOKEN_ID = 49407
CLIP_BOS_TOKEN_ID = 49406

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
CLIP_PAD_RGB = (123, 117, 104)  # round(255 * CLIP_MEAN)


def preprocess_image(image_path: str | Path, variant: str = 'A') -> np.ndarray:
    """Prepare a 224x224 CHW float32 tensor using Variant A (center crop) or B (aspect-preserving pad)."""
    if variant not in ('A', 'B'):
        raise ValueError(f'unknown CLIP preprocessing variant {variant!r}; expected A or B')
    with Image.open(image_path) as source:
        rgb = source.convert('RGB')
        if variant == 'A':
            fitted = ImageOps.fit(rgb, (224, 224), Image.Resampling.BICUBIC)
        else:
            fitted = ImageOps.pad(rgb, (224, 224), Image.Resampling.BICUBIC, color=CLIP_PAD_RGB)
        array = np.asarray(fitted, dtype=np.float32) / 255.0
    return ((array - CLIP_MEAN) / CLIP_STD).transpose(2, 0, 1).astype(np.float32, copy=False)


class CLIPOnnxEncoder:
    """CLIP ViT-B/32 ONNX Runtime encoder using matched vision and text weights from one HF revision."""

    def __init__(
        self,
        model_dir: str | Path = 'artifacts/clip/models',
        repo_id: str = CLIP_REPO_ID,
        revision: str = CLIP_REVISION,
        vision_file: str = CLIP_VISION_FILE,
        text_file: str = CLIP_TEXT_FILE,
        threads: int = 8,
        batch_size: int = 16,
        local_files_only: bool = False,
    ):
        self.model_dir = Path(model_dir)
        self.repo_id = repo_id
        self.revision = revision
        self.vision_file = vision_file
        self.text_file = text_file
        self.threads = int(threads)
        self.batch_size = int(batch_size)
        self.local_files_only = local_files_only
        self._vision_session = None
        self._text_session = None
        self._tokenizer = None

    def ensure_files(self, include_files: tuple[str, ...] | None = None) -> dict[str, Path]:
        from huggingface_hub import hf_hub_download

        wanted = include_files or (
            'config.json',
            'preprocessor_config.json',
            'tokenizer.json',
            'tokenizer_config.json',
            self.vision_file,
            self.text_file,
        )
        resolved = {}
        for filename in wanted:
            local_candidate = self.model_dir / filename
            if local_candidate.is_file():
                resolved[filename] = local_candidate
            else:
                self.model_dir.mkdir(parents=True, exist_ok=True)
                path = Path(hf_hub_download(
                    repo_id=self.repo_id,
                    revision=self.revision,
                    filename=filename,
                    local_dir=self.model_dir,
                    local_files_only=self.local_files_only,
                ))
                resolved[filename] = path
        if self.vision_file == CLIP_VISION_FILE and self.vision_file in resolved:
            digest = sha256_file(resolved[self.vision_file])
            if digest != CLIP_VISION_INT8_SHA256:
                raise ValueError(
                    f'{self.vision_file} SHA-256 mismatch: expected {CLIP_VISION_INT8_SHA256}, got {digest}'
                )
        return resolved

    def _session_options(self):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        return options

    def _load_vision(self):
        if self._vision_session is not None:
            return self._vision_session
        import onnxruntime as ort

        files = self.ensure_files((self.vision_file,))
        self._vision_session = ort.InferenceSession(
            str(files[self.vision_file]),
            sess_options=self._session_options(),
            providers=['CPUExecutionProvider'],
        )
        return self._vision_session

    def _load_text(self):
        if self._text_session is not None and self._tokenizer is not None:
            return self._text_session, self._tokenizer
        import onnxruntime as ort
        from tokenizers import Tokenizer

        files = self.ensure_files(('tokenizer.json', 'tokenizer_config.json', self.text_file))
        self._tokenizer = Tokenizer.from_file(str(files['tokenizer.json']))
        self._text_session = ort.InferenceSession(
            str(files[self.text_file]),
            sess_options=self._session_options(),
            providers=['CPUExecutionProvider'],
        )
        return self._text_session, self._tokenizer

    def tokenize_text(self, text: str) -> np.ndarray:
        _, tokenizer = self._load_text()
        ids = tokenizer.encode(text).ids
        if not ids:
            ids = [CLIP_BOS_TOKEN_ID, CLIP_EOS_TOKEN_ID]
        if len(ids) > CLIP_MAX_TOKENS:
            ids = ids[:CLIP_MAX_TOKENS]
        if ids[-1] != CLIP_EOS_TOKEN_ID:
            ids = [*ids[:-1], CLIP_EOS_TOKEN_ID]
        return np.array([ids], dtype=np.int64)

    def encode_query(self, query: str) -> np.ndarray | None:
        if not query or not query.strip():
            return None
        session, _ = self._load_text()
        input_ids = self.tokenize_text(query)
        input_name = session.get_inputs()[0].name
        outputs = [out.name for out in session.get_outputs()]
        output_name = 'text_embeds' if 'text_embeds' in outputs else outputs[0]
        raw = session.run([output_name], {input_name: input_ids})[0][0]
        return validate_query_vector(normalize_rows(raw), CLIP_DIM)

    def encode_image_paths(self, paths: list[Path], variant: str = 'A') -> tuple[np.ndarray, float, float]:
        session = self._load_vision()
        input_name = session.get_inputs()[0].name
        outputs = [out.name for out in session.get_outputs()]
        output_name = 'image_embeds' if 'image_embeds' in outputs else outputs[0]

        chunks = []
        read_prep_seconds = 0.0
        infer_seconds = 0.0
        for start in range(0, len(paths), self.batch_size):
            t0 = time.perf_counter()
            batch = np.stack([preprocess_image(path, variant=variant) for path in paths[start:start + self.batch_size]])
            t1 = time.perf_counter()
            embeds = session.run([output_name], {input_name: batch})[0]
            t2 = time.perf_counter()
            read_prep_seconds += t1 - t0
            infer_seconds += t2 - t1
            chunks.append(np.asarray(embeds, dtype=np.float32))

        stacked = np.vstack(chunks) if chunks else np.empty((0, CLIP_DIM), dtype=np.float32)
        normalized = validate_unit_vectors(normalize_rows(stacked), expected_dim=CLIP_DIM, expected_count=len(paths))
        return normalized, read_prep_seconds, infer_seconds

    def inspect_models(self, sample_queries: list[str] | None = None) -> dict:
        import onnxruntime as ort

        files = self.ensure_files((
            'config.json', 'preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json',
            self.vision_file, CLIP_TEXT_FILE, CLIP_TEXT_INT8_FILE,
        ))
        vision = self._load_vision()
        text_sess, _ = self._load_text()
        info = {
            'repo_id': self.repo_id,
            'revision': self.revision,
            'vision_file': self.vision_file,
            'vision_sha256': sha256_file(files[self.vision_file]),
            'text_file': self.text_file,
            'text_sha256': sha256_file(files[self.text_file]),
            'text_int8_sha256': sha256_file(files[CLIP_TEXT_INT8_FILE]),
            'vision_inputs': [(i.name, i.shape, i.type) for i in vision.get_inputs()],
            'vision_outputs': [(o.name, o.shape, o.type) for o in vision.get_outputs()],
            'text_inputs': [(i.name, i.shape, i.type) for i in text_sess.get_inputs()],
            'text_outputs': [(o.name, o.shape, o.type) for o in text_sess.get_outputs()],
            'threads': self.threads,
            'batch_size': self.batch_size,
        }
        if sample_queries:
            fp32_sess = ort.InferenceSession(
                str(files[CLIP_TEXT_FILE]), sess_options=self._session_options(), providers=['CPUExecutionProvider'],
            )
            int8_sess = ort.InferenceSession(
                str(files[CLIP_TEXT_INT8_FILE]), sess_options=self._session_options(), providers=['CPUExecutionProvider'],
            )
            agreements = []
            for q in sample_queries:
                ids = self.tokenize_text(q)
                v_fp = normalize_rows(fp32_sess.run(['text_embeds'], {'input_ids': ids})[0][0])
                v_i8 = normalize_rows(int8_sess.run(['text_embeds'], {'input_ids': ids})[0][0])
                agreements.append({
                    'query': q,
                    'token_count': int(ids.shape[1]),
                    'bos_id': int(ids[0, 0]),
                    'eos_id': int(ids[0, -1]),
                    'cos_int8_vs_fp32': float(np.dot(v_fp, v_i8)),
                })
            info['text_int8_vs_fp32'] = agreements
        return info


def build_or_load_clip_embeddings(
    documents: dict,
    corpus_manifest_path: str | Path,
    variant: str,
    output_dir: str | Path,
    encoder: CLIPOnnxEncoder | None = None,
    force: bool = False,
) -> tuple[np.ndarray, list[str], dict]:
    """Encode or load L2-normalized 512d CLIP image embeddings for all corpus documents."""
    if variant not in ('A', 'B'):
        raise ValueError(f'unknown CLIP variant {variant!r}')
    output_dir = Path(output_dir)
    corpus_manifest_path = Path(corpus_manifest_path)
    corpus_dir = corpus_manifest_path.resolve().parent
    meme_ids = list(documents.keys())
    paths = [corpus_dir / documents[meme_id].image_path for meme_id in meme_ids]
    missing = [meme_id for meme_id, path in zip(meme_ids, paths) if not path.is_file()]
    if missing:
        raise ValueError(f'{len(missing)} thumbnails missing for CLIP encoding (first: {missing[0]})')

    encoder = encoder or CLIPOnnxEncoder()
    files = encoder.ensure_files((encoder.vision_file,))
    vision_sha = sha256_file(files[encoder.vision_file])
    corpus_sha = sha256_file(corpus_manifest_path)
    expected_meta = {
        'repo_id': encoder.repo_id,
        'revision': encoder.revision,
        'vision_file': encoder.vision_file,
        'vision_sha256': vision_sha,
        'variant': variant,
        'corpus_sha256': corpus_sha,
        'count': len(meme_ids),
        'dim': CLIP_DIM,
        'dtype': 'float32',
        'normalized': True,
    }
    vec_path = output_dir / 'vectors.npy'
    ids_path = output_dir / 'meme_ids.tsv'
    meta_path = output_dir / 'meta.json'

    if not force and vec_path.is_file() and ids_path.is_file() and cache_matches(meta_path, expected_meta):
        loaded_ids = load_meme_ids(ids_path)
        if loaded_ids == meme_ids:
            vectors = validate_unit_vectors(np.load(vec_path), expected_dim=CLIP_DIM, expected_count=len(meme_ids))
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            meta['cache_hit'] = True
            return vectors, loaded_ids, meta

    vectors, read_prep_s, infer_s = encoder.encode_image_paths(paths, variant=variant)
    t_save0 = time.perf_counter()
    save_npy_atomic(vec_path, vectors)
    save_meme_ids(ids_path, meme_ids)
    save_s = time.perf_counter() - t_save0
    total_s = read_prep_s + infer_s + save_s

    meta = dict(expected_meta)
    meta.update({
        'read_prep_seconds': round(read_prep_s, 4),
        'infer_seconds': round(infer_s, 4),
        'save_seconds': round(save_s, 4),
        'total_seconds': round(total_s, 4),
        'images_per_second': round(len(paths) / max(read_prep_s + infer_s, 1e-9), 2),
        'vectors_bytes': vec_path.stat().st_size,
        'vectors_sha256': sha256_file(vec_path),
        'meme_ids_sha256': sha256_file(ids_path),
        'threads': encoder.threads,
        'batch_size': encoder.batch_size,
        'pad_rgb': list(CLIP_PAD_RGB) if variant == 'B' else None,
    })
    write_json(meta_path, meta)
    meta['cache_hit'] = False
    return vectors, meme_ids, meta


def find_extreme_aspect_examples(documents: dict, corpus_manifest_path: str | Path, top_n: int = 5) -> dict:
    """Inspect thumbnail dimensions and return the widest and tallest aspect-ratio memes."""
    corpus_dir = Path(corpus_manifest_path).resolve().parent
    records = []
    for meme_id, doc in documents.items():
        with Image.open(corpus_dir / doc.image_path) as img:
            w, h = img.size
        records.append({
            'meme_id': meme_id,
            'width': w,
            'height': h,
            'aspect_ratio': round(w / max(h, 1), 3),
            'text': doc.text,
        })
    widest = sorted(records, key=lambda r: (-r['aspect_ratio'], r['meme_id']))[:top_n]
    tallest = sorted(records, key=lambda r: (r['aspect_ratio'], r['meme_id']))[:top_n]
    ratios = np.array([r['aspect_ratio'] for r in records], dtype=np.float32)
    extreme_count = int(np.count_nonzero((ratios > 1.8) | (ratios < 0.55)))
    return {
        'total': len(records),
        'extreme_count_outside_0.55_1.8': extreme_count,
        'aspect_p05': float(np.percentile(ratios, 5)),
        'aspect_p50': float(np.percentile(ratios, 50)),
        'aspect_p95': float(np.percentile(ratios, 95)),
        'widest': widest,
        'tallest': tallest,
    }
