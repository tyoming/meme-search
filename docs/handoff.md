# Передача проекта после этапа участника 2 (актуализация после отбора на `dev`)

Базовый снимок CP2 `4c38da3`, ветка `main`. [Отчёт участника 2](participant-2-report.md) · [Инструкция разметчику](labeling-guide.md) · [Команды проекта](../README.md).

## Актуальный статус (участник 2)

- **CP2 воспроизведён:** `6 962` документа, `24 test` + `8 dev` запросов, `240` оценок `qrels_cp2.tsv`, `nDCG@10 = 0.780395`, `MAP = 0.427083`, `MRR = 0.432292`.
- **Отбор гиперпараметров на `dev` завершён (`data/eval/qrels_dev.tsv`, 301 пара):**
  - `final_weighted`: выбран `bm25_weight = 0.25` (`nDCG@10 = 0.7138 > 0.6796 > 0.6642`).
  - Предобработка CLIP: выбран **Вариант B** (`pad`, `nDCG@10 = 0.4870 > 0.4365`, `+0.0505`).
  - Глубина реранкера подтверждена: `prefix_depth = 20` (`0.6903` за `89.2 мс` vs `0.6256` при `10` и `0.6981` при `50` за `178.8 мс`).
  - Отрицательный контроль `clip_rerank_shuffled` упал до `0.5021` (`-0.1516` от `clip_rerank`).
  - Для UI демо по правилу `dev` оставлен текстовый **`final`** (`chosen_clip_mode_for_demo = "final_text_only"`), что полностью совпадает с веб-UI `serve`.
- **Конфигурации [`configs/final.toml`](../configs/final.toml) и [`configs/dev.toml`](../configs/dev.toml) заморожены** с `nprobe = 64`, `bm25_weight = 0.25`, `clip.variant = "B"` и перевыгружены в `artifacts/final/runs.tsv`.
- **Покрытие `test` (`qrels_cp2.tsv` 240 + `ratings_new.tsv` 485 = 725 пар):**
  - Все 4 текстовые системы (`bm25`, `dense_exact`, `hybrid_rrf`, `final`) покрыты на **100%** (0 пропусков).
  - Для обновлённых `final_weighted (0.25)` и `clip_* (B)` остаётся доразметить только **143 новые дельта-пары** в [`data/eval/pools/pool_test_delta_v2.tsv`](../data/eval/pools/pool_test_delta_v2.tsv) (и при желании **4 пары** на `dev` для Варианта B в [`pool_dev_delta_clip_b.tsv`](../data/eval/pools/pool_dev_delta_clip_b.tsv)).

## Контракт для UI участника 3

Веб-UI (`python -m meme_search serve`) уже подключён поверх [`meme_search/engine.py`](../meme_search/engine.py) (`UI_MODES = ('bm25', 'dense_exact', 'hybrid_rrf', 'final')`). Первые 10 результатов `engine.search(q, mode, 10)` проверены на 100% совпадение с `artifacts/final/runs.tsv` (`limit=50`).

## Что осталось сделать до сдачи

1. Доразметить [`data/eval/pools/pool_test_delta_v2.tsv`](../data/eval/pools/pool_test_delta_v2.tsv) (`143` пары; и при желании `4` пары в [`pool_dev_delta_clip_b.tsv`](../data/eval/pools/pool_dev_delta_clip_b.tsv)).
2. Собрать итоговый `data/eval/qrels.tsv` (`merge-qrels data/eval/qrels_cp2.tsv artifacts/final/ratings_new.tsv <ratings_delta_v2.tsv> --output data/eval/qrels.tsv`) и выполнить `python -m meme_search finalize --run artifacts/final/runs.tsv --qrels data/eval/qrels.tsv --output artifacts/final`.
3. Проверить чистый прогон `python -m meme_search reproduce --config configs/final.toml`, вписать финальные числа `test`, парный тест значимости и разбор 5 провалов в итоговый отчёт и подготовить демо.
