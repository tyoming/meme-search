# Мем под ситуацию

Локальный поиск по 6 962 англоязычным мемам Memotion. Введите фрагмент цитаты, например `one does not simply`, или опишите ситуацию своими словами, например `when your cat acts like it owns the house`.

[Конфигурация эксперимента](configs/final.toml)

## Быстрый запуск

Понадобится Python 3.12. Скачайте архив Memotion v1 с [Zenodo](https://zenodo.org/records/3960165) и сохраните его целиком как `data/raw/meme_data.zip`. При подготовке корпуса программа проверит MD5 и прочитает вложенный архив.

Из корня проекта в Linux, WSL или macOS выполните команды для запуска BM25.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m meme_search reproduce --config configs/cp2.toml --prepare-only
python -m meme_search serve
```

Откройте [поиск](http://127.0.0.1:8000/) и выберите **BM25**. В выдаче до 12 мемов. Нажмите на карточку, чтобы увеличить изображение. Для остановки сервера нажмите `Ctrl+C`.

## Все режимы поиска

Для полного запуска на CPU в Linux или WSL остановите сервер и установите расширенные зависимости в том же окружении. При первой загрузке моделей нужен доступ к Hugging Face.

```bash
python -m pip install -r requirements-neural.txt
python -m meme_search serve
```

| Режим | Как формируется выдача |
| --- | --- |
| BM25 | По совпадениям слов запроса с текстом мемов |
| Dense exact | По косинусному сходству эмбеддингов MiniLM со всеми документами |
| Hybrid RRF | По рангам в двух списках из 50 кандидатов от BM25 и MiniLM с индексом IVF |
| Final | Cross-encoder повторно оценивает первые 20 кандидатов Hybrid RRF |

Чтобы проследить, как меняется позиция каждого мема, запустите в другом терминале из корня проекта `./.venv/bin/python -m meme_search serve-explorer` и откройте [Meme Ranking Explorer](http://127.0.0.1:8001/).

## Воспроизведение экспериментов

При наличии архива и расширенных зависимостей одна команда готовит корпус и индексы, сравнивает девять систем, считает метрики и проводит парные статистические тесты.

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python -m meme_search reproduce --config configs/final.toml
```

В `artifacts/final/` появятся выдачи (`runs.tsv`), сводные метрики (`metrics_summary.tsv`), оценки по запросам (`metrics_per_query.tsv`), парные сравнения (`statistics/comparisons.tsv`) и разбор ошибок (`error_analysis.json`).

Для настройки использовали 8 запросов и [305 оценок dev](data/eval/qrels_dev_full.tsv). В [списке запросов](data/eval/queries.tsv) для теста выделены 12 цитат и 12 описаний ситуаций. Для всех систем использована [общая разметка 868 пар](data/eval/qrels.tsv), покрывающая первые 10 позиций каждой выдачи. nDCG@10 учитывает оценки 0, 1 и 2. Для MAP и MRR релевантными считаются только мемы с оценкой 2. Глубина выдачи для оценки — 50.

| Система | nDCG@10 | MAP | MRR |
| --- | ---: | ---: | ---: |
| BM25 | 0,4796 | 0,3833 | 0,4414 |
| Dense exact | 0,5070 | 0,2983 | 0,3891 |
| Hybrid RRF | 0,5377 | 0,3768 | 0,4769 |
| Final | 0,6333 | 0,4719 | 0,5500 |
| CLIP в отборе кандидатов и ранжировании (`clip_both`) | 0,7127 | 0,4923 | 0,5706 |

В основном сравнении Final улучшил nDCG@10 относительно BM25 на **0,1537**. На 17 запросах результат вырос, на 7 остался прежним. Двусторонний парный перестановочный тест дал `p = 0,00002` при 100 000 перестановок и `seed = 20260605`. Сравнения с CLIP носили исследовательский характер.

Ревизии моделей и параметры поиска зафиксированы в [final.toml](configs/final.toml).

### Дополнительные измерения и тесты

```bash
python -m meme_search latency-bench --config configs/final.toml
python -m meme_search optimize-bench --config configs/final.toml
python -m unittest discover -s tests -v
```
