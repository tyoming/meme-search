# meme-search

## Окружение

- Python 3.12. Выполняй команды из корня через `./.venv/bin/python`.
- `requirements.txt` — Pillow, NumPy и SciPy для корпуса, BM25 и оценки. `requirements-neural.txt` включает базовые зависимости, PyTorch CPU, Sentence Transformers, scikit-learn и ONNX Runtime. Полная установка рассчитана на Linux/WSL.
- Исходный архив — `data/raw/meme_data.zip`. Индексы, модели, кэши и отчёты прогонов создаются в `artifacts/`. Оба каталога исключены из Git.

## Архитектура

- Вход в CLI — `meme_search/__main__.py`. Обработка корпуса — `corpus.py`, форматы данных — `formats.py`.
- `engine.py` объединяет BM25, MiniLM, IVF, слияние выдач и реранкер. Визуальная ветка использует `clip_encoder.py`.
- `web.py` и `web_assets/` обслуживают поиск и просмотр этапов ранжирования. `experiments.py` запускает прогоны, `evaluation.py` считает метрики, `significance.py` сравнивает системы.

## Проверки

- Тесты — `./.venv/bin/python -m unittest discover -s tests -v`. Полный прогон — `./.venv/bin/python -m meme_search reproduce --config configs/final.toml`.
- Для настройки используй `configs/dev.toml` и `data/eval/qrels_dev_full.tsv`. Для итоговой оценки — `configs/final.toml` и `data/eval/qrels.tsv`. Сохраняй разделение запросов из `data/eval/queries.tsv`.
- Перед сравнением систем проверь покрытие top-10.
