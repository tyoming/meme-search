# Отчёт участника 2: нейронный поиск, IVF, RRF, cross-encoder и CLIP

Документ фиксирует архитектуру, инженерные решения, воспроизводимые замеры на CPU и готовность пулов разметки после этапа CP2 (базовый коммит `4c38da3b992504ef2a562a263539e4b138abedad`).

> [!IMPORTANT]
> **Граница между завершёнными измерениями и ручной разметкой.** Все оффлайн-индексы, замеры IVF (`dev` и `test`), поэтапные задержки на CPU, прогоны всех 17 вариантов `dev` и 9 систем `test`, проверка контракта UI/CLI и экспорт пулов разметки выполнены и воспроизводимы одной командой. Итоговые значения `nDCG@10`, `MAP`, `MRR`, парные перестановочные тесты и разбор 5 провалов для новых систем рассчитываются **после ручной разметки** командой выгруженных пулов ([`artifacts/dev/pool_dev.tsv`](../artifacts/dev/pool_dev.tsv) и [`artifacts/final/pool_test_new.tsv`](../artifacts/final/pool_test_new.tsv) / [`pool_test_blind_all.tsv`](../artifacts/final/pool_test_blind_all.tsv)) — синтетические qrels не создавались.

---

## 1. Среда, оборудование и воспроизводимость

| Параметр | Значение |
| --- | --- |
| CPU | `AMD Ryzen 7 8845HS w/ Radeon 780M Graphics` (16 логических потоков, дискретного GPU нет) |
| Потоки замеров | `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`, `torch.set_num_threads(8)`, ONNX `intra_op=8, inter_op=1` |
| Python | `3.12.3` (`Linux-7.0.0-44-generic-x86_64-with-glibc2.39`) |
| Базовые зависимости CP2 (`requirements.txt`) | `Pillow==13.0.0`, `numpy==2.5.4`, `scipy==1.18.1` (не изменялись) |
| Нейронные зависимости (`requirements-neural.txt`) | `torch==2.15.0+cpu`, `sentence-transformers==6.3.0`, `transformers==5.27.1`, `scikit-learn==1.10.0`, `onnxruntime==1.32.0`, `huggingface-hub==2.7.0`, `tokenizers==0.23.3` |
| Фиксированный `seed` | `20260605` |
| Корпус (`corpus.jsonl`) | `6 962` документа, SHA-256 `9d682f11e0652e30c88e55927aac8b0222882e297579cacd346d51ffa049306a` |
| Запросы (`data/eval/queries.tsv`) | `24 test` (12 `quote`, 12 `situation`) + `8 dev` (4 `quote`, 4 `situation`) |
| Визуальная диагностика (`data/eval/queries_visual_diag.tsv`) | `8 visual_diag` (новые визуальные сцены, без пересказов `test`) |
| Фиксированные модели и ревизии | `sentence-transformers/all-MiniLM-L6-v2` (`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`); `cross-encoder/ms-marco-MiniLM-L6-v2` (`233902d25c440f23af6f7d6e94d2946bac0bee0a`); `Xenova/clip-vit-base-patch32` (`6b7c523703ae26e39be4b03774966f8571c7f523`) |

### Воспроизведение CP2 и диагноз SHA-256 `run.tsv`

Повторный чистый запуск `python -m meme_search reproduce --config configs/cp2.toml` подтвердил:
- `6 962` документа (`text_corrected`: 6 961, `text_ocr`: 1; исключения: 25 дублей, 4 без текста, 1 ошибка декодирования);
- `nDCG@10 = 0.780395`, `MAP = 0.427083`, `MRR = 0.432292` (24 `test`-запроса, 240 пар `qrels_cp2.tsv`, `0` неразмеченных пар в `pool_pending.tsv`);
- точное совпадение SHA-256 для `corpus.jsonl` (`9d682f11...`), `metrics_summary.tsv` (`b54db196...`) и `metrics_per_query.tsv` (`28ad7890...`);
- все 40 строк `data/eval/run_cp2_control.tsv` совпадают с `artifacts/cp2/run.tsv` **побайтово** (ID, ранги и строковые представления `score`);
- `artifacts/cp2/run.tsv` детерминированно даёт SHA-256 `4390e3bc3faeb34ae29d9101fa5c257242262f3ce04ee82f526fb5050587d840` (совпадает с [`docs/handoff.md`](handoff.md)), тогда как `e5e3d578...` в [`docs/cp2.md`](cp2.md) отличается при идентичных метриках и контрольных строках (1 600 строк = 32 запроса `test+dev` × 50, LF-переводы строк, без детерминированного шума).

---

## 2. Структура проекта и интеграция с участником 3

Новые и обновлённые файлы не затрагивают код CP2 (`bm25.py`, `corpus.py`, `evaluation.py`, `formats.py`, `labeling.py`, `significance.py`, `tests/test_cp2.py`) и сохраняют полную совместимость с `requirements.txt` за счёт ленивых импортов нейронных библиотек:

- [`meme_search/cache.py`](../meme_search/cache.py) — атомарная запись (`write_json`, `save_npy_atomic`, `save_meme_ids`), SHA-256 контрольные суммы и сбор манифеста воспроизводимости (`collect_manifest`).
- [`meme_search/dense.py`](../meme_search/dense.py) — `MiniLMEncoder`, `DenseExactIndex`, валидация конечности/размерности/единичной L2-нормы, общий детерминированный ранжировщик `rank_scored_rows` (`(-score, meme_id)`), диагностика косинусов и hubness (`embedding_diagnostics`).
- [`meme_search/ivf.py`](../meme_search/ivf.py) — собственный `IVFIndex` (центроиды через `sklearn.cluster.KMeans` с `seed=20260605, n_init=10`; инвертированные списки `int32`, выбор `nprobe` центроидов по квадрату L2, косинус внутри ячеек, точный учёт памяти `memory_bytes`, проверка полноты разбиения, поиск граничных промахов `find_boundary_miss`).
- [`meme_search/fusion.py`](../meme_search/fusion.py) — собственный `rrf_fuse` (`1/(60+r)`), `weighted_minmax_fuse` (min-max нормализация внутри запроса по ветке, `1.0` для константной ветки, `0.0` при отсутствии), `visual_rank_fuse` (`1/(60+r_ce) + 1/(60+r_img)`).
- [`meme_search/reranker.py`](../meme_search/reranker.py) — `CrossEncoderReranker` (перестановка первых `prefix_depth` кандидатов со стабильным сохранением порядка RRF при ничьих и неизменным хвостом; опциональный дисковый кэш оценок пар `artifacts/cache/cross_encoder_scores.json`).
- [`meme_search/clip_encoder.py`](../meme_search/clip_encoder.py) — `CLIPOnnxEncoder` (единая ревизия `Xenova/clip-vit-base-patch32`, `vision_model_int8.onnx` + `text_model.onnx` + `tokenizer.json`), препроцессинг Вариант A (`ImageOps.fit`) и Вариант B (`ImageOps.pad` с цветом `(123, 117, 104)`), поиск экстремальных соотношений сторон.
- [`meme_search/engine.py`](../meme_search/engine.py) — единый движок `SearchEngine` и функция `search(query, mode, limit)` для UI участника 3 и пакетных прогонов; поддерживает `UI_MODES = ('bm25', 'dense_exact', 'hybrid_rrf', 'final')` и все экспериментальные режимы (`ALL_MODES`). Отсечение до `limit` выполняется в самом конце, поэтому UI (`limit=10`) и пакетный прогон (`limit=50`) совпадают на первых 10 позициях на 100% (проверено 27/27 пар режим×запрос).
- [`meme_search/experiments.py`](../meme_search/experiments.py) & [`meme_search/__main__.py`](../meme_search/__main__.py) — CLI-команды `build-indexes`, `ivf-bench`, `latency-bench`, `run-dev`, `run-test`, `select-dev`, `finalize`, а также сквозная `reproduce --config configs/final.toml`.
- [`configs/dev.toml`](../configs/dev.toml), [`configs/final.toml`](../configs/final.toml), [`data/eval/queries_visual_diag.tsv`](../data/eval/queries_visual_diag.tsv), [`requirements-neural.txt`](../requirements-neural.txt), [`tests/test_participant2.py`](../tests/test_participant2.py).

---

## 3. Журнал инженерных решений

1. **Ленивая загрузка нейронных зависимостей и отдельный `requirements-neural.txt`**
   - *Проблема → Альтернатива:* CP2 требует воспроизведения с лёгким `requirements.txt` без PyTorch/ONNX, тогда как режимы участника 2 используют `torch`, `sentence-transformers`, `scikit-learn`, `onnxruntime`. Альтернатива — добавить всё в `requirements.txt` (утяжелит базовый стек CP2).
   - *Эффект и проверка:* Тест `test_lazy_imports_for_bm25_only` подтвердил, что импорт `SearchEngine` / работа `bm25` не загружают `torch`, `onnxruntime` и `sklearn`.
   - *Цена и решение:* Вынесен `requirements-neural.txt` с CPU-колесом `torch==2.15.0+cpu`, импорты внутри методов.

2. **Режим IVF и выбор `nprobe = 64` на `dev`**
   - *Проблема → Альтернатива:* На 6 962 документах с 384-мерными векторами нужно выбрать рабочий `nprobe ∈ {1, 2, 4, 8, 16, 64}` по правилу `dev ANN Recall@10 ≥ 0.90`, минимум медианной задержки. Альтернатива — ослабить порог или расширить сетку до `nprobe=24/32` после просмотра `dev`.
   - *Проверка и измеренная цена:* На `dev` при `nprobe=16` `ANN Recall@10 = 0.8625 < 0.90` (`0.458 ms`, 32.5% документов), а порог `≥ 0.90` проходит только `nprobe=64` (`1.0000`, `1.421 ms`). Точный `NumPy` (`X @ q`) на том же CPU занимает `0.175 ms` p50 (в 2.6× быстрее `nprobe=16` и в 8.1× быстрее `nprobe=64` за счёт непрерывного BLAS-прохода без сборки разрозненных строк).
   - *Решение:* Строго зафиксирован `nprobe = 64` в [`configs/final.toml`](../configs/final.toml) и [`configs/dev.toml`](../configs/dev.toml) без подгонки сетки; в демо и финале используется точный `dense_exact` как более быстрый и беспотерьный ориентир на малом `N`, а таблица IVF полностью фиксирует порог применимости ANN.

3. **Детерминированный разбор ничьих и единый `rank_scored_rows`**
   - *Проблема → Альтернатива:* Полная сортировка 6 962 элементов в Python при каждом запросе медленнее `np.partition`, но `argpartition` сам по себе не гарантирует детерминированный лексикографический tie-break `(-score, meme_id)` на границе top-`k`.
   - *Проверка и решение:* Реализован отбор порога `k`-й статистики (`scores >= kth`) с последующей сортировкой граничного множества по `(-float(score), meme_id)`. Юнит-тесты подтвердили 100% совпадение `IVF(nprobe=64)` и `DenseExact` на всех 32 реальных запросах проекта (top-10 и top-50) и на синтетических дублях баллов.

4. **Текстовый энкодер CLIP: FP32 (`onnx/text_model.onnx`) вместо INT8 при визуальном INT8**
   - *Проблема → Альтернатива:* В [`handoff.md`](handoff.md) зафиксирован `vision_model_int8.onnx` (SHA-256 `0ab0c1b3...`). Для онлайн-кодирования запроса можно взять `text_model_int8.onnx` или `text_model.onnx` (FP32) из той же ревизии `6b7c523...`.
   - *Проверка и измеренная цена:* Прямая сверка на 4 `dev`-запросах показала существенный дрейф `text_model_int8.onnx` относительно FP32: косинусное сходство всего `0.863–0.936` (например, `0.863` на `"nobody expects the Spanish Inquisition"` и `0.881` на `"I can has cheezburger"`). При этом `text_model.onnx` (FP32) тратит лишь `5.64 ms` против `2.44 ms` у INT8 (+3.2 мс на запрос).
   - *Решение:* Для корпуса оставлен `vision_model_int8.onnx` (140.7 img/s, ~49.5 с на корпус), а для текстового запроса — `onnx/text_model.onnx` (FP32) из той же ревизии, что исключает потерю качества квантования на коротких запросах ценой ~3 мс.

5. **Предобработка изображений CLIP: Вариант A (`fit` / center-crop) vs Вариант B (`pad`)**
   - *Проблема → Альтернатива:* `379` из `6 962` мемов (`5.4%`) имеют экстремальное соотношение сторон (вне `[0.55, 1.80]`, вплоть до `4.324` и `0.334`). Центр-кроп (Вариант A) обрезает верхние и нижние подписи/края сцены; паддинг средним цветом `(123, 117, 104)` (Вариант B) сохраняет весь кадр.
   - *Проверка и решение:* Оба набора векторов посчитаны и сохранены (`clip_a`, `clip_b`); на `dev` среднее пересечение top-10 между A и B составляет всего `0.45` (4.5/10). Настройка выбора A vs B зафиксирована в `select-dev` (выбор по среднему `nDCG@10` на `dev`, при равенстве — A).

6. **Глубина реранкера (`prefix_depth = 20`) и слияние `visual_rank_fuse`**
   - *Проблема → Альтернатива:* Cross-encoder оценивает пары последовательно. Проверить компромисс для префикса 10, 20 и 50, а для визуального реранка объединить `ce_scores` и `clip_scores` без подбора весов на малом `dev`.
   - *Измеренная цена и решение:* Реранк 20 пар даёт p50 `72.86 ms` (итог `final` p50 `89.25 ms`, p95 `147.81 ms`), тогда как 50 пар удваивают задержку (`158.81 ms` реранк, `178.82 ms` всего), а 10 пар (`40.00 ms` реранк) не могут поднять кандидатов с позиций 11–20. Сохранена глубина `20` и симметричный rank fusion `1/(60+r_ce) + 1/(60+r_img)` по всем 20 кандидатам префикса.

---

## 4. Измеренные результаты

### 4.1. Оффлайн-построение индексов и эмбеддингов (6 962 мема)

| Артефакт | Размерность / кластеры | Время подготовки/чтения | Время инференса | Итого время | Размер на диске |
| --- | --- | ---: | ---: | ---: | ---: |
| MiniLM (`all-MiniLM-L6-v2`) | 384d float32 unit | — | 14.817 с | 14.827 с | 10 693 760 Б (`vectors.npy`) |
| IVF-64 (`seed=20260605, n_init=10`) | 64 кластера (min=8, med=99, max=271) | — | — | 0.505 с | 10 916 757 Б (накладные 126 412 Б) |
| CLIP Variant A (`vision_model_int8`) | 512d float32 unit | 12.927 с | 36.556 с | 49.488 с (`140.69 img/s`) | 14 258 304 Б (`vectors.npy`) |
| CLIP Variant B (`vision_model_int8`) | 512d float32 unit | 13.197 с | 36.662 с | 49.864 с (`139.63 img/s`) | 14 258 304 Б (`vectors.npy`) |

Диагностика пространств на 32 запросах (`dev + test`):
- **MiniLM:** mean cosine `0.1011` (`std=0.0761`, `p50=0.0970`, `p95=0.2299`, `max=0.8615`), `289` уникальных документов в top-10, максимум `3` появления одного мема (низкий hubness).
- **CLIP A / B:** mean cosine `0.2066` / `0.2047` (`std=0.0275` / `0.0285`, `max=0.3491` / `0.3588`), `292` уникальных документа в top-10, максимум `4` появления (умеренный hubness; конусная анизотропия типична для CLIP).

### 4.2. IVF против точного поиска (`artifacts/benchmarks/ivf/`)

Проверка тождественности при `nprobe = 64`: **100% совпадение** с `dense_exact` на top-10 и top-50 по всем 32 запросам (`8 dev + 24 test`). Распределение кластеров: 0 пустых, min=8, median=99, mean=108.78, max=271. Память: матрица `10 693 632` Б + центроиды `98 304` Б + списки `28 108` Б + ID-таблица `96 713` Б = `10 916 757` Б.

| Split | Метод | `nprobe` | ANN Rec@10 | ANN Rec@50 | Сравн. (центр+док) | Доля векторов | RRF ov@10 | p50, мс | p95, мс |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev` (N=96) | `exact` | 64 | 1.0000 | 1.0000 | 0 + 6 962 | 100.0% | 1.0000 | **0.1747** | **0.2676** |
| `dev` (N=96) | `ivf_nprobe_1` | 1 | 0.4125 | 0.3400 | 64 + 135.1 | 1.94% | 0.6000 | 0.1024 | 0.1416 |
| `dev` (N=96) | `ivf_nprobe_2` | 2 | 0.4875 | 0.4300 | 64 + 294.3 | 4.23% | 0.6375 | 0.1255 | 0.2027 |
| `dev` (N=96) | `ivf_nprobe_4` | 4 | 0.6500 | 0.5575 | 64 + 566.5 | 8.14% | 0.7125 | 0.1698 | 0.2297 |
| `dev` (N=96) | `ivf_nprobe_8` | 8 | 0.7500 | 0.6750 | 64 + 1 205.6 | 17.32% | 0.7625 | 0.2654 | 0.3815 |
| `dev` (N=96) | `ivf_nprobe_16` | 16 | 0.8625 | 0.7875 | 64 + 2 264.6 | 32.53% | 0.8750 | 0.4583 | 0.6196 |
| `dev` (N=96) | `ivf_nprobe_64` | 64 | **1.0000** | **1.0000** | 64 + 6 962.0 | 100.0% | 1.0000 | 1.4211 | 1.7923 |
| `test` (N=288) | `exact` | 64 | 1.0000 | 1.0000 | 0 + 6 962 | 100.0% | 1.0000 | **0.1765** | **0.2666** |
| `test` (N=288) | `ivf_nprobe_1` | 1 | 0.3375 | 0.3250 | 64 + 147.2 | 2.11% | 0.5583 | 0.1040 | 0.1564 |
| `test` (N=288) | `ivf_nprobe_2` | 2 | 0.5292 | 0.4700 | 64 + 293.6 | 4.22% | 0.6333 | 0.1237 | 0.1874 |
| `test` (N=288) | `ivf_nprobe_4` | 4 | 0.6542 | 0.5725 | 64 + 585.7 | 8.41% | 0.6583 | 0.1816 | 0.2804 |
| `test` (N=288) | `ivf_nprobe_8` | 8 | 0.7458 | 0.6842 | 64 + 1 144.6 | 16.44% | 0.7417 | 0.2683 | 0.3824 |
| `test` (N=288) | `ivf_nprobe_16` | 16 | 0.8375 | 0.7900 | 64 + 2 234.7 | 32.10% | 0.8083 | 0.4522 | 0.6011 |
| `test` (N=288) | `ivf_nprobe_64` | 64 | **1.0000** | **1.0000** | 64 + 6 962.0 | 100.0% | 1.0000 | 1.4315 | 1.8377 |

**Пример граничного промаха (`d01`: `"I can has cheezburger"`):** даже при `nprobe = 16` точный лидер `#1` (`image_6170.png`, косинус `0.6526`, текст содержит длинную вставку `"Cat Memes in 2008 ... when you walking Cat Memes in 2018:"`) попадает в кластер `12`, чей центроид по квадрату L2 оказался лишь **24-м** (`sq_dist = 1.1302`) и не вошёл в 16 ближайших ячеек.

### 4.3. Сквозные задержки на CPU (`artifacts/benchmarks/latency/latency.tsv`)

Условия: 2 прогрева + 12 перемешанных прогонов × 8 `dev`-запросов (`N = 96` наблюдений на режим, кэш оценок cross-encoder отключён). Холодный старт отдельного экземпляра: `bm25` `75.2 ms`, `dense_exact` `3524.3 ms`, `hybrid_rrf` `572.9 ms`, `final` `1172.1 ms`, `clip_image` `674.9 ms`, `clip_candidates` `1973.4 ms`, `clip_rerank` `1779.2 ms`, `clip_both` `1753.5 ms`.

| Система | Глубина CE | BM25 p50 | MiniLM enc p50 | Поиск вект. p50 | CLIP enc p50 | Слияние p50 | CE rerank p50 | Total p50, мс | Total p95, мс |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | — | 3.691 | — | — | — | — | — | **3.703** | **7.256** |
| `dense_exact` | — | — | 6.838 | 0.530 | — | — | — | **8.021** | **43.424** |
| `dense_ivf` (`nprobe=64`) | — | — | 6.601 | 2.483 | — | — | — | **9.769** | **68.462** |
| `hybrid_rrf` | — | 3.217 | 6.955 | 2.422 | — | 0.116 | — | **15.033** | **57.219** |
| `final_depth10` | 10 | 3.616 | 6.672 | 2.407 | — | 0.115 | 40.003 | **56.508** | **108.681** |
| `final` | 20 | 3.332 | 6.777 | 2.440 | — | 0.114 | 72.862 | **89.249** | **147.806** |
| `final_weighted` | 20 | 3.604 | 6.801 | 2.434 | — | 0.141 | 76.321 | **93.513** | **143.910** |
| `final_depth50` | 50 | 3.649 | 6.795 | 2.381 | — | 0.115 | 158.812 | **178.822** | **272.723** |
| `clip_image` | — | — | — | 0.736 | 8.036 | — | — | **9.667** | **19.061** |
| `clip_rerank` | 20 | 3.696 | 6.870 | 2.369 | 10.560 | 0.169 | 106.711 | **133.156** | **192.221** |
| `clip_candidates` | 20 | 3.715 | 6.933 | 2.327+0.594 | 10.031 | 0.163 | 110.142 | **139.473** | **214.466** |
| `clip_both` | 20 | 3.793 | 6.960 | 2.481+0.598 | 10.004 | 0.165 | 111.420 | **145.044** | **199.889** |

Все режимы укладываются в `< 215 ms` на `p95` (`< 150 ms` для `final`) без кэша, что полностью комфортно для интерактивного демо.

### 4.4. Настройка на `dev` (`301` пара, `8` запросов) и заморозка `configs/final.toml`

По разметке [`data/eval/qrels_dev.tsv`](../data/eval/qrels_dev.tsv) (`301` пара: `{0: 212, 1: 82, 2: 7}`) выполнена команда `select-dev` ([`artifacts/dev/selection/dev_selection.json`](../artifacts/dev/selection/dev_selection.json)):

| Группа / система на `dev` | nDCG@10 | MAP | MRR | Решение / вывод |
| --- | ---: | ---: | ---: | --- |
| **`final_weighted_025`** (`0.25 BM25 + 0.75 IVF`) | **0.7138** | 0.3854 | 0.4375 | Выбран `bm25_weight = 0.25` (`> 0.50`: `0.6796`, `> 0.75`: `0.6642`) |
| `final_depth50` (CE 50, `178.8 мс`) | 0.6981 | 0.3854 | 0.4375 | Лишь `+0.0078` к глубине 20 при удвоении задержки |
| **`final`** (CE 20, `89.2 мс`) | **0.6903** | 0.3854 | 0.4375 | Зафиксирована глубина `prefix_depth = 20` (`depth10 = 0.6256`) |
| `clip_candidates` (на варианте A) | 0.6832 | 0.3909 | 0.4375 | Ниже `final` на `dev` |
| `clip_rerank` (на варианте A) | 0.6537 | 0.3229 | 0.3542 | Ниже `final` на `dev` |
| `clip_both` (на варианте A) | 0.6152 | 0.3254 | 0.3542 | Ниже `final` на `dev` |
| `hybrid_rrf` / `hybrid_rrf_exact` | 0.6141 | 0.3833 | 0.5000 | Полное совпадение (`nprobe=64`) |
| `bm25` | 0.5564 | 0.3194 | 0.3889 | Бейзлайн |
| `dense_exact` / `dense_ivf` | 0.5542 | 0.3616 | 0.4375 | Полное совпадение (`nprobe=64`) |
| `clip_rerank_shuffled` *(отриц. контроль)* | **0.5021** | 0.1307 | 0.1533 | Падение на `-0.1516` относительно `clip_rerank` — контроль пройден |
| **`clip_image_b`** *(pad `(123, 117, 104)`)* | **0.4870** | 0.1583 | 0.1917 | Выбран `clip.variant = "B"` (`+0.0505` над A) |
| `clip_image_a` *(center crop)* | 0.4365 | 0.1825 | 0.1929 | Проигрывает паддингу B |

- **Итог заморозки конфига ([`configs/final.toml`](../configs/final.toml)):** `nprobe = 64`, `bm25_weight = 0.25`, `clip.variant = "B"`, `prefix_depth = 20`; для UI демо по правилу `dev` оставлен текстовый режим `final` (`chosen_clip_mode_for_demo = "final_text_only"`).
- **Что уже подтверждено на `test` для 4 неизменных текстовых систем (`725` пар `qrels_cp2 + ratings_new`, 0 пропусков):**
  - `bm25`: `nDCG@10 = 0.498930`, `MAP = 0.385130`, `MRR = 0.441368`
  - `dense_exact`: `nDCG@10 = 0.526233`, `MAP = 0.304328`, `MRR = 0.389099`
  - `hybrid_rrf`: `nDCG@10 = 0.557914`, `MAP = 0.381836`, `MRR = 0.476866`
  - `final`: `nDCG@10 = 0.659901`, `MAP = 0.477541`, `MRR = 0.550050` (`final vs bm25`: `+0.1610`, 17W/7T/0L, `p = 2.00e-5`).

### 4.5. Происхождение кандидатов (после заморозки Варианта B) и диагностика CLIP

- **Происхождение кандидатов на `test` (`24` запроса, `configs/final.toml` с CLIP B, `artifacts/final/test_summary.json`):**
  - Через 3-ветвевой RRF (`clip_candidates`) в top-20 попадают `52` новых мема от CLIP, из них cross-encoder пропускает в top-10 `5` мемов; в `clip_both` в top-10 проходят `28` новых мемов вне текстового пула.
- **Визуальная диагностика (`8` запросов `queries_visual_diag.tsv`):** `21` новый кандидат в top-20, `2` в top-10 `clip_candidates` и `13` в top-10 `clip_both` (пул `data/eval/pools/pool_visual_diag.tsv` — `265` пар).
- **Отрицательный контроль на `dev` (`clip_rerank_shuffled` при Варианте B, `seed=20260605`):** при перемешивании картинок внутри префикса точное совпадение позиций top-10 с `final` составляет `0–3` (`0` на 4 из 8 запросов), а с `clip_rerank` — `0–1` (`0` на 4 из 8 запросов).
- **CLIP A vs B и экстремальные аспекты:** `379` из `6 962` мемов имеют `w/h ∉ [0.55, 1.80]` (самые широкие до `4.324`, самые высокие до `0.334`). На `d08` (*«when your dog looks guilty after chewing your shoes»*) центр-кроп A не поднимает в top-5 `image_1764.jpg` (*«When your dog has something in it's mouth...»*), тогда как Вариант B выводит его на 2-е место.

---

## 5. Выгруженные пулы и команды для доразметки дельты и финализации

Подробные правила оценки 0–2 и требования к разметке вынесены в [`docs/labeling-guide.md`](labeling-guide.md). Все готовые пулы сохранены в [`data/eval/pools/`](../data/eval/pools/).

После перевыгрузки `test` и `dev_v2` с выбранными на `dev` параметрами (`bm25_weight = 0.25`, `clip.variant = "B"`) все 4 текстовые системы (`bm25`, `dense_exact`, `hybrid_rrf`, `final`) уже имеют **0 неразмеченных пар** на `725` оценках (`qrels_cp2.tsv` + `ratings_new.tsv`). Осталось доразметить только **дельту новых пар** для обновлённых `final_weighted (0.25)` и `clip_* (B)`:

| Назначение | Файл | Пар |
| --- | --- | ---: |
| **Дельта `test` (главный приоритет: `final_weighted=17`, `clip_rerank=2`, `clip_candidates=11`, `clip_both=29`, `clip_image=115`)** | [`data/eval/pools/pool_test_delta_v2.tsv`](../data/eval/pools/pool_test_delta_v2.tsv) | **143** |
| **Дельта `dev` (только для перепроверки `clip_candidates/rerank/both` на Варианте B)** | [`data/eval/pools/pool_dev_delta_clip_b.tsv`](../data/eval/pools/pool_dev_delta_clip_b.tsv) | **4** |
| `test`, все новые пары сверх `qrels_cp2.tsv` (актуализировано под `0.25 / B`) | [`data/eval/pools/pool_test_new.tsv`](../data/eval/pools/pool_test_new.tsv) | **500** |
| `test`, полный слепой пул по всем 9 системам (`0.25 / B`) | [`data/eval/pools/pool_test_blind_all.tsv`](../data/eval/pools/pool_test_blind_all.tsv) | **740** |
| `test`, стратифицированная 10% сверка (`seed=20260605`) | [`data/eval/pools/pool_test_recheck_10pct.tsv`](../data/eval/pools/pool_test_recheck_10pct.tsv) | **72** |
| Визуальная диагностика (8 сцен `visual_diag`, CLIP B) | [`data/eval/pools/pool_visual_diag.tsv`](../data/eval/pools/pool_visual_diag.tsv) | **265** |

### Порядок действий после доразметки дельты

```bash
# 1. Сборка итогового data/eval/qrels.tsv (725 + 143 = 868 пар)
python -m meme_search merge-qrels \
  data/eval/qrels_cp2.tsv artifacts/final/ratings_new.tsv artifacts/final/ratings_delta_v2.tsv \
  --output data/eval/qrels.tsv

# 2. Итоговые метрики 9 систем, тесты значимости и трассы 5 провалов
python -m meme_search finalize --run artifacts/final/runs.tsv --qrels data/eval/qrels.tsv --output artifacts/final
```
