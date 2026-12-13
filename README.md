# Мем под ситуацию

Поиск англоязычных мемов по цитате или описанию ситуации. Пакет CP2 восстанавливает корпус Memotion, выдачу BM25 и метрики по зафиксированной разметке.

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

## Совместная проверка на финальном этапе

Сейчас все 240 оценок релевантности в `qrels_cp2.tsv` предварительные. На финальном этапе всем трём участникам проекта нужно вместе проверить разметку и покрытие запросов **до расчёта финальных метрик, проведения статистических тестов и написания выводов**.

**Сверка разметки.** Распределим между собой пары «запрос — мем» для ручной проверки. Небольшую общую выборку каждый оценит независимо, скрыв исходные баллы, название системы и ранг. Расхождения обсудим по шкале 0–2 и внесём согласованные оценки в итоговый `qrels.tsv`.

**Покрытие запросов.** Для 12 из 24 запросов в первой десятке BM25 нет мемов с оценкой 2. Для трёх из них все десять карточек получили 0. Сохраним эти запросы в тестовом наборе и проверим, нашли ли другие системы подходящие мемы. Убедимся, что каждая пара из объединённого top‑10 всех систем и абляций получила оценку.

После обеих проверок пересчитаем метрики всех систем, включая BM25, на общей разметке.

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
