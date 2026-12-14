# Мем под ситуацию

Поиск англоязычных мемов по цитате или описанию ситуации. Пакет CP2 восстанавливает корпус Memotion, выдачу BM25 и метрики по зафиксированной разметке.

## Запустить поисковый сайт

В терминале WSL перейди в корень репозитория — каталог, где находятся `meme_search/` и `configs/`. Используй Python из проектной `.venv`.

```bash
cd ~/meme-search
source .venv/bin/activate
python -m meme_search reproduce --config configs/cp2.toml --prepare-only
python -m meme_search serve
```

Для подготовки корпуса нужен `data/raw/meme_data.zip` из [Memotion на Zenodo](https://zenodo.org/records/3960165). Если корпус уже подготовлен, достаточно запустить `serve`. Без активации окружения ту же команду можно вызвать из корня проекта как `./.venv/bin/python -m meme_search serve`. Если окружение настраивается впервые, сначала создай его командами из раздела CP2 ниже.

Открой `http://127.0.0.1:8000/`. На экране можно выбрать BM25, Dense exact, Hybrid RRF или Final. В выдаче до 12 мемов, по три в ряд на широком экране. Нижние ряды доступны прокруткой страницы. BM25 работает с базовыми зависимостями. Для трёх нейронных режимов установи `requirements-neural.txt`. При первом запросе в этих режимах движок загружает необходимые модели и собирает недостающие индексы.

Нажатие на карточку открывает мем крупным планом. Если рядом с манифестом корпуса есть каталог `originals/` с изображениями по имени `meme_id`, сайт использует их для крупного просмотра. Для идентификатора без расширения используется расширение файла из манифеста. Если оригинал недоступен, открывается миниатюра из корпуса. Для другого манифеста или порта передай `--corpus` или `--port` команде `serve`.

## Запустить диагностику ранжирования

В отдельном терминале WSL из корня проекта запусти:

```bash
./.venv/bin/python -m meme_search serve-explorer
```

Открой `http://127.0.0.1:8001/`. Meme Ranking Explorer работает отдельным сервером и использует тот же корпус и нейронные зависимости. Он показывает до 100 входных кандидатов Final. В колонке Retrieval верхний ранг относится к BM25, нижний — к MiniLM + IVF. Следующие колонки показывают ранги после RRF и реранкинга. Клик по миниатюре открывает крупный план.

## Воспроизвести финальные результаты одной командой

Для полного сквозного воспроизведения корпуса (`6 962` мемов), эмбеддингов MiniLM и CLIP, индекса IVF-64, таблицы компромиссов IVF (`nprobe ∈ {1, 2, 4, 8, 16, 32, 64}`), всех 9 систем, итоговых метрик на `868` парах `data/eval/qrels.tsv`, парных тестов значимости (`seed = 20260605`) и разбора 5 провальных запросов:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-neural.txt
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python -m meme_search reproduce --config configs/final.toml
```

На чистом окружении (с нуля от `data/raw/meme_data.zip` и `data/eval/qrels.tsv`, включая загрузку весов и инференс на CPU `AMD Ryzen 7 8845HS`) команда отрабатывает за **~4 мин 05 с** и сохраняет результаты в `artifacts/final/`:
- `metrics_summary.tsv`, `metrics_per_query.tsv`, `metrics_by_type.tsv`
- `statistics/comparisons.tsv`, `statistics/comparison_per_query.tsv`, `statistics/comparison_by_type.tsv`
- `ivf/ivf_dev.tsv`, `ivf/ivf_test.tsv`, `ivf/ivf_summary.json`
- `exploratory_clip_deltas.json`, `error_analysis.json`, `runs.tsv`, `stage_traces.jsonl`

| Система | nDCG@10 | MAP | MRR | Цитаты (12) | Ситуации (12) | CPU p50, мс |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `clip_both` (CLIP B, развед.) | **0.7127** | **0.4923** | **0.5706** | 0.7462 | **0.6793** | 145.0 |
| `clip_candidates` (CLIP B, развед.) | 0.6762 | 0.4804 | 0.5480 | **0.7716** | 0.5807 | 139.5 |
| `clip_rerank` (CLIP B, развед.) | 0.6598 | 0.4829 | 0.5597 | 0.7542 | 0.5653 | 133.2 |
| `final_weighted` (`w_bm25 = 0.25`) | 0.6505 | 0.4473 | 0.5685 | 0.7126 | 0.5883 | 93.5 |
| **`final`** *(основной каскад)* | **0.6333** | 0.4719 | 0.5500 | 0.7645 | 0.5020 | 89.2 |
| `clip_image` (CLIP B) | 0.5604 | 0.3020 | 0.4396 | 0.5416 | 0.5791 | 9.7 |
| `hybrid_rrf` (`k = 60`) | 0.5377 | 0.3768 | 0.4769 | 0.6326 | 0.4428 | 15.0 |
| `dense_exact` (MiniLM) | 0.5070 | 0.2983 | 0.3891 | 0.4774 | 0.5366 | 8.0 |
| `bm25` *(бейзлайн)* | 0.4796 | 0.3833 | 0.4414 | 0.7066 | 0.2525 | **3.7** |

- **Основной парный тест (`final` vs `bm25`, 100 000 перестановок, `seed = 20260605`):** `+0.1537` nDCG@10 (`17W / 7T / 0L`), 95% ДИ `[+0.0836, +0.2239]`, `p = 2.00e-5` (значимо; `p_t = 1.49e-4`, `p_W = 1.53e-5`).
- **IVF-64:** 100% точное совпадение top-10/top-50 с `dense_exact` при `nprobe = 64`; на `nprobe = 32` — ANN Recall@10 `0.9375` (`dev`) / `0.9125` (`test`) при просмотре `59.6%` векторов; память индекса `+2.09%` (`10.92 МБ` vs `10.69 МБ`).
- Подробный итоговый отчёт: [docs/final-report.md](docs/final-report.md) и технический отчёт [docs/participant-2-report.md](docs/participant-2-report.md). Замеры задержек на CPU: `python -m meme_search latency-bench --config configs/final.toml`, анализ векторов/сжатия (`PCA`, `SQ8`, `IVF-PQ + rerank`), одно-ветвевых абляций и профиля RAM/QPS: `python -m meme_search optimize-bench --config configs/final.toml`, перерисовка графиков в `docs/figures/`: `python -m meme_search plot-figures`.

![Качество поиска на test: All vs Цитаты vs Ситуации](docs/figures/ranking_metrics.png)

![Парето-фронт эффективности](docs/figures/pareto_efficiency.png)

## Формулы и границы реализации вручную

Вся логика индексирования, поиска, слияния, перестановки, IVF-разбиения/обхода и подсчёта метрик реализована в `meme_search/` вручную (на Python / `numpy` / `scipy`), а внешние нейросети используются только для предобученного инференса (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L6-v2`, `Xenova/clip-vit-base-patch32`) и `KMeans`-инициализации центроидов (`sklearn.cluster.KMeans`). В core-коде не используются запрещённые поисковые/векторные библиотеки (`rank_bm25`, `faiss`, `annoy`, `hnswlib`, `ranx`, `pytrec_eval`).

| Компонент | Вариант формулы | Правило tie-break | Модуль |
| --- | --- | --- | --- |
| **BM25** | Lucene IDF $\ln(1 + \frac{N - df + 0.5}{df + 0.5}) \cdot \frac{tf \cdot (k_1+1)}{tf + k_1 (1 - b + b \cdot dl/\text{avgdl})}$, $k_1=1.2, b=0.75$ | `(-score, meme_id)` | [`bm25.py`](meme_search/bm25.py) |
| **Dense exact** | Косинус по L2-нормированным эмбеддингам MiniLM-L6-v2 ($384\text{d}$) | `(-score, meme_id)` | [`dense.py`](meme_search/dense.py) |
| **IVF-64** | Выбор `nprobe` ближайших центроидов по $\|c_j - q\|_2^2$, точный косинус $x_i^\top q$ внутри списков | `(-score, meme_id)` | [`ivf.py`](meme_search/ivf.py) |
| **RRF** | $\sum_b \frac{1}{k + r_b(d)}$, $k = 60$, ветки глубиной `50` | `(-score, meme_id)` | [`fusion.py`](meme_search/fusion.py) |
| **Weighted sum** | Min-max нормализация по присутствующим в ветке (`1.0` для константной, `0.0` при отсутствии), $w_{\text{bm25}} = 0.25$ | `(-score, meme_id)` | [`fusion.py`](meme_search/fusion.py) |
| **Cross-Encoder** | Скоринг первых `prefix_depth = 20` кандидатов; хвост `21..50` не переупорядочивается | Сохранение порядка RRF при равенстве, `(-ce_score, rrf_pos, meme_id)` | [`reranker.py`](meme_search/reranker.py) |
| **CLIP & Visual fusion** | `vision_model_int8.onnx` (паддинг Вариант B `(123,117,104)`) + `text_model.onnx` FP32 ($512\text{d}$); реранк $\frac{1}{60+r_{\text{CE}}} + \frac{1}{60+r_{\text{img}}}$ | Стабильно по исходному порядку, `(-score, orig_pos, meme_id)` | [`clip_encoder.py`](meme_search/clip_encoder.py), [`fusion.py`](meme_search/fusion.py) |
| **Метрики & Тест** | $\text{nDCG@10}$: усиление $2^{\text{rel}}-1$, дисконт $1/\log_2(r+1)$; MAP/MRR: релевантна $\text{rel} = 2$; $10^5$ знаковых перестановок (`seed=20260605`) | — | [`evaluation.py`](meme_search/evaluation.py), [`significance.py`](meme_search/significance.py) |

## Воспроизвести CP2

Понадобится Python 3.12. Сохрани [архив Memotion с Zenodo](https://zenodo.org/records/3960165) целиком в `data/raw/meme_data.zip`. Модуль читает вложенный архив сам.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m meme_search reproduce --config configs/cp2.toml
```

Команда пересобирает корпус, индекс и таблицы. Результаты лежат в `artifacts/cp2/`.

| Файл | Содержимое |
| --- | --- |
| `corpus/corpus.jsonl` | 6 962 документа. `image_path` отсчитывается от каталога манифеста. |
| `corpus/corpus_report.json`, `corpus/corpus_exclusions.tsv` | Контрольные суммы, статистика очистки и исключённые записи. |
| `run.tsv` | До 50 результатов на запрос для обеих частей набора. |
| `metrics_summary.tsv`, `metrics_per_query.tsv` | Общая таблица и числа по 24 итоговым запросам. |
| `pool_pending.tsv` | Неразмеченные пары в текущем top‑10. У CP2 после прогона остаётся заголовок. |

Ожидаемые числа BM25 — **nDCG@10 0,780395**, **MAP 0,427083**, **MRR 0,432292**. Должно быть 240 оценок для top‑10. Контрольные выдачи по четырём запросам сохранены в [run_cp2_control.tsv](data/eval/run_cp2_control.tsv). Контрольные суммы, методика и объяснение результатов есть в [разделе отчёта CP2](docs/cp2.md).

```bash
python -m meme_search reproduce --config configs/pilot.toml
python -m unittest discover -s tests -v
python -m meme_search search "when your team loses and you blame the referee"
```

Пилотная команда собирает 100 первых пригодных документов и проверяет отдельную пробную разметку. Для вызова из другого модуля используй `BM25(load_corpus(path)).search(query, limit)`. Каждый результат содержит `meme_id`, `rank` и `score`.

## Общий пул разметки и финальная сверка

Исходные 240 оценок в `data/eval/qrels_cp2.tsv` сохранены как контрольный снимок CP2. Для итоговой оценки объединены все пары из top‑10 девяти тестовых систем и всех вариантов настройки `dev`: итоговый `data/eval/qrels.tsv` содержит **868** оценённых пар для `test` (0 пропусков top‑10 по всем 9 системам), а `data/eval/qrels_dev_full.tsv` — **305** пар для `dev`. Инструменты ниже позволяют добавлять выдачи новых систем, размечать недостающие пары и пересчитывать метрики без потери воспроизводимости.

## Добавить выдачу другой системы

1. Сохрани выдачу в `artifacts/next/run.tsv` с колонками `system, query_id, meme_id, rank, score` через табуляцию. Ранги начинаются с 1. Внутри одной выдачи `meme_id` уникальны. Для оценки используем максимум 50 результатов, для пула — первые десять каждой системы и абляции.
2. Объедини top‑10 выдач. Сборщик оставит только пары без оценки.
3. Открой адрес из терминала. Оцени карточки по [правилам разметки](docs/cp2.md#разметка). Ответ сохраняется сразу. Для второго разметчика используй свой выходной TSV, а спорные оценки согласуй перед слиянием. Кнопка **Download TSV** выгружает текущий снимок.

```bash
python -m meme_search pool \
  --run artifacts/cp2/run.tsv --run artifacts/next/run.tsv \
  --qrels data/eval/qrels_cp2.tsv --output artifacts/next/pool.tsv
python -m meme_search label --pool artifacts/next/pool.tsv --output artifacts/next/ratings.tsv
```

```bash
python -m meme_search merge-qrels data/eval/qrels_cp2.tsv artifacts/next/ratings.tsv \
  --output artifacts/next/qrels.tsv
python -m meme_search evaluate \
  --run artifacts/cp2/run.tsv --run artifacts/next/run.tsv \
  --qrels artifacts/next/qrels.tsv --output artifacts/next
```

`evaluate` требует оценки для всех пар из top‑10 переданных систем. После расширения пула заново пересчитай BM25 и новые системы на общей разметке. По умолчанию используется `test`. Для работы с отдельным набором разработки у `pool` и `evaluate` есть `--split dev`.

### Парные сравнения

Когда в общей таблице есть `bm25`, `dense_exact`, `hybrid_rrf`, `final` и `final_weighted`, выполни:

```bash
python -m meme_search compare \
  --metrics artifacts/next/metrics_per_query.tsv \
  --config configs/comparisons.toml --output artifacts/next/statistics
```

Модуль сохраняет `comparisons.tsv` со средними разностями, доверительным интервалом, p-значениями и числом выигрышей, ничьих и проигрышей. `comparison_per_query.tsv` содержит разницы по запросам, `comparison_by_type.tsv` — описательные срезы по цитатам и ситуациям. При передаче CP2 один участник команды воспроизводит числа на своей машине и проверяет цепочку добавления пробной выдачи, экспорта новых пар и пересчёта.
