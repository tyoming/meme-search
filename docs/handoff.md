# Передача проекта после этапа участника 2

Базовый снимок CP2 `4c38da3`, ветка `main`. [Отчёт участника 2](participant-2-report.md) · [Инструкция разметчику](labeling-guide.md) · [Команды проекта](../README.md).

## Актуальный статус (участник 2)

- **CP2 воспроизведён:** `6 962` документа, `24 test` + `8 dev` запросов, `240` предварительных оценок, `nDCG@10 = 0.780395`, `MAP = 0.427083`, `MRR = 0.432292`. Все 40 контрольных строк совпадают побайтово; `run.tsv` повторяется с SHA-256 `4390e3bc3faeb34ae29d9101fa5c257242262f3ce04ee82f526fb5050587d840`.
- **Нейронный каскад, IVF и CLIP реализованы и проверены (16/16 юнит-тестов проходят):**
  - Векторы `sentence-transformers/all-MiniLM-L6-v2` (384d, `14.82 с`), `IVFIndex` (64 кластера, `0.50 с`), `CLIP ViT-B/32` Вариант A (`49.49 с`, `140.69 img/s`) и Вариант B (`49.86 с`, `139.63 img/s`).
  - По правилу `dev ANN Recall@10 ≥ 0.90` в [`configs/final.toml`](../configs/final.toml) зафиксирован `nprobe = 64` (полное совпадение с точным поиском; на малом корпусе точный NumPy быстрее: `0.175 мс` против `1.421 мс` при `nprobe=64`).
  - Сквозная задержка онлайн на CPU (`8` потоков, кэш cross-encoder выключен, `N=96`): `bm25` `3.70 мс` p50, `dense_exact` `8.02 мс`, `hybrid_rrf` `15.03 мс`, `final` `89.25 мс` (`p95 = 147.81 мс`), `clip_rerank` `133.16 мс`, `clip_candidates` `139.47 мс`, `clip_both` `145.04 мс`.
- **Выгрузки и пулы, которые осталось разметить ([`data/eval/pools/`](../data/eval/pools/)):**
  - `dev` (`17` вариантов × `8` запросов): [`artifacts/dev/runs_dev.tsv`](../artifacts/dev/runs_dev.tsv), пул [`pool_dev.tsv`](../data/eval/pools/pool_dev.tsv) (`301` пара).
  - `test` (`9` систем × `24` запроса): [`artifacts/final/runs.tsv`](../artifacts/final/runs.tsv) (`bm25` включён один раз), пулы: `485` новых пар ([`pool_test_new.tsv`](../data/eval/pools/pool_test_new.tsv)), `725` пар полного слепого пула ([`pool_test_blind_all.tsv`](../data/eval/pools/pool_test_blind_all.tsv)) и `72` пары стратифицированной 10% сверки ([`pool_test_recheck_10pct.tsv`](../data/eval/pools/pool_test_recheck_10pct.tsv)).
  - Визуальная диагностика (`8` сцен): [`pool_visual_diag.tsv`](../data/eval/pools/pool_visual_diag.tsv) (`265` пар).

Подробные правила шкалы 0–2, требования к агентской разметке и команды запуска смотри в [инструкции разметчику](labeling-guide.md).

## Контракт для UI участника 3

Участнику 3 достаточно вызывать [`meme_search/engine.py`](../meme_search/engine.py):

```python
from meme_search.engine import SearchEngine, UI_MODES

engine = SearchEngine.from_config('configs/final.toml')
# UI_MODES = ('bm25', 'dense_exact', 'hybrid_rrf', 'final')
hits = engine.search(query, mode='final', limit=10)
# Каждый элемент: Match(meme_id=..., rank=1..10, score=...)
# Текст и image_path доступны в engine.documents[hit.meme_id]
```

- Вызов `mode='bm25'` не импортирует `torch`/`onnxruntime`/`sklearn` и работает даже при базовом `requirements.txt`.
- Для 4 основных и всех CLIP-режимов установите `pip install -r requirements-neural.txt`.
- Первые 10 результатов `engine.search(q, mode, 10)` гарантированно совпадают с пакетным `runs.tsv` (`limit=50`).

## Что осталось сделать

1. Разметить выгруженные пулы (мультимодальным агентом + выборочная проверка глазами): `pool_dev.tsv` (301 пара), `pool_test_recheck_10pct.tsv` (72 пары) и `pool_test_new.tsv` (485 пар) / `pool_test_blind_all.tsv` (725 пар), при желании также `pool_visual_diag.tsv` (265 пар).
2. Выполнить `python -m meme_search select-dev --runs artifacts/dev/runs_dev.tsv --qrels data/eval/qrels_dev.tsv --output artifacts/dev/selection` для выбора веса `final_weighted`, варианта CLIP `A/B` и решения о включении CLIP в демо.
3. Слить итоговый `data/eval/qrels.tsv` через `merge-qrels` и запустить `python -m meme_search finalize --run artifacts/final/runs.tsv --qrels data/eval/qrels.tsv --output artifacts/final` (метрики 9 систем, тесты значимости `compare`, трассы 5 провалов `error_analysis.json`).
4. Участник 3 собирает UI поверх `SearchEngine`, проверяет чистый запуск `reproduce --config configs/final.toml` и сводит итоговый отчёт и демо.
