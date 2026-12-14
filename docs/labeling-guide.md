# Инструкция для разметчика: оценка релевантности мемов (0–2)

Документ описывает правила слепой оценки пар «запрос — мем» (шкала **0–2**), полный список оставшихся пулов в [`data/eval/pools/`](../data/eval/pools/), требования к разметке мультимодальным агентом или через локальный веб-интерфейс и команды слияния/финального пересчёта.

---

## 1. Какие пулы осталось разметить

`data/eval/qrels_dev.tsv` (301 пара) и `artifacts/final/ratings_new.tsv` (485 пар для первого прогона `0.50 / A`) уже размечены. После формального выбора на `dev` параметров **`bm25_weight = 0.25`** и **CLIP Вариант `B`** и перевыгрузки `artifacts/final/runs.tsv` осталось доразметить только **дельту новых пар** (4 текстовые системы `bm25`, `dense_exact`, `hybrid_rrf`, `final` уже покрыты на 100%):

| Приоритет | Файл | Пар | Назначение |
| :---: | --- | ---: | --- |
| **1** | [`pool_test_delta_v2.tsv`](../data/eval/pools/pool_test_delta_v2.tsv) | **143** | **Главная дельта `test`** (недостающие пары для `final_weighted=0.25` и `clip_*` на Варианте B сверх `qrels_cp2 + ratings_new`). |
| **2** | [`pool_dev_delta_clip_b.tsv`](../data/eval/pools/pool_dev_delta_clip_b.tsv) | **4** | Недостающие пары на `dev` для перепроверки `clip_candidates/rerank/both` при Варианте B. |
| *Опц.* | [`pool_test_recheck_10pct.tsv`](../data/eval/pools/pool_test_recheck_10pct.tsv) | **72** | Стратифицированная 10% слепая сверка по `test`. |
| *Опц.* | [`pool_visual_diag.tsv`](../data/eval/pools/pool_visual_diag.tsv) | **265** | Диагностический визуальный срез по 8 новым сценам из [`queries_visual_diag.tsv`](../data/eval/queries_visual_diag.tsv). |

*(Полные актуальные пулы `pool_test_new.tsv` (500) и `pool_test_blind_all.tsv` (740) под `0.25 / B` также сохранены в [`data/eval/pools/`](../data/eval/pools/).)*

---

## 2. Строгие правила и шкала оценок 0–2

Шкала согласована с [протоколом CP2](cp2.md#разметка). Главное правило — **сохранять строгость CP2** и не завышать оценки за совпадение одного слова или общего шаблона.

- **Смотри на картинку и надпись вместе.** Если на картинке текст чёткий, а в OCR подписи опечатка — оценивай по картинке.
- **Слепой режим:** при оценке скрываются название системы и позиция в выдаче. Предыдущие оценки из `qrels_cp2.tsv` не показываются, чтобы не подстраиваться под них.

| Оценка | Для запроса-цитаты (`quote`) | Для запроса-ситуации (`situation`) |
| :---: | --- | --- |
| **2 · Relevant** | Видна искомая фраза или её узнаваемая каноничная формулировка (допустимы мелкие отличия пунктуации/OCR и вставки, сохраняющие смысл). | Мем точно передаёт описанную ситуацию **вместе с главным условием** (по картинке и/или подписи). |
| **1 · Related** | Узнаётся только характерный фрагмент, обрывок или близкая переделка шаблона. | Совпадает широкая тема (кот, экзамен, начальник, еда), но **потеряно важное условие** запроса. |
| **0 · Irrelevant** | Совпало обычное слово, фон или шаблон без нужной фразы. | Совпало отдельное слово, эмоция или шаблон `when you...`, а сюжет другой. |

### Калибровочные примеры (включая строгие отрицательные)

- `q08` (*«ain't nobody got time for that»*) + `image_1322.jpg` (*«Ain't nobody got time for dat»*) → **2** (точная узнаваемая фраза).
- `q08` + `image_1834.png` (*«I GOT 99 PROBLEMS BUT A SNITCH AIN'T ONE»*) → **0** (совпало только слово `ain't`, другая цитата).
- `q15` (*«when your boss asks you to work on the weekend»*) + `image_987.jpg` (босс задерживает перед уходом, но без выходных) → **1** (тема работы с боссом есть, условие «выходные» потеряно).
- `q16` (*«when your cat acts like it owns the house»*) + `image_601.jpg` (*«WHEN YOUR CAT WATCHES TOO MUCH FOOD NETWORK»*) → **1** (про кота, но не про то, что он «хозяин дома»).
- `q18` (*«when you order something online and it looks different in real life»*) + `image_4015.png` (просто слово *«online»* в другом контексте) → **0**.
- `q21` (*«when your team loses and you blame the referee»*) + `image_2940.jpg` (болельщики жалуются на подстроенный матч; подтверждается картинкой и подписью) → **2**.
- `q22` (*«when you spend all your money before payday»*) + `image_847.jpg` (*«YOU NEVER COUNT YOUR MONEY WHILE YOU'RE SITTING AT THE TABLE»*) → **0** (совпало слово `money`, другая ситуация).

---

## 3. Требования к разметке мультимодальным агентом (VLM)

Если разметка пулов выполняется мультимодальным агентом:
1. **Обязательно подавать оба входа:** миниатюру изображения (`artifacts/cp2/corpus/<image_path>`) и текст `text` из `corpus.jsonl`, а также формулировку и тип запроса (`quote`/`situation`) из `queries.tsv`.
2. **Слепой режим:** агент видит только `(query_id, query, query_type, meme_id, text, image)` без названий систем, рангов и оценок CP2.
3. **Калибровка строгости:** перед прогоном подать в промпт калибровочные примеры из раздела 2, отдельно подчеркнув строгие `0` и `1`, чтобы распределение не сдвигалось вверх относительно `qrels_cp2.tsv`.
4. **Формат вывода:** стандартный TSV с заголовком `query_id\tmeme_id\trelevance` (`0`, `1` или `2`), без дублей и пропусков.
5. **Прозрачность и сохранность CP2:** исходный [`data/eval/qrels_cp2.tsv`](../data/eval/qrels_cp2.tsv) оставлять нетронутым; если спорные пары CP2 исправляются по итогам сверки, сохранять правки в отдельную копию `data/eval/qrels_cp2_verified.tsv` и в итоговом отчёте явно указать, какие пулы размечены агентом/человеком.

---

## 4. Запуск веб-интерфейса (для выборочной проверки глазами или ручной разметки)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Если папка artifacts/cp2/corpus/ ещё не собрана:
python -m meme_search reproduce --config configs/cp2.toml --prepare-only

# Примеры запуска интерфейса разметки (автосохранение, горячие клавиши Alt+0/1/2):
python -m meme_search label --pool data/eval/pools/pool_dev.tsv --output data/eval/qrels_dev.tsv
python -m meme_search label --pool data/eval/pools/pool_test_new.tsv --output artifacts/final/ratings_new.tsv
python -m meme_search label --pool data/eval/pools/pool_test_recheck_10pct.tsv --output artifacts/final/recheck.tsv
```

---

## 5. Сборка `qrels.tsv`, выбор параметров и финальный пересчёт

```bash
# 1. Выбор параметров на dev (после получения data/eval/qrels_dev.tsv)
python -m meme_search select-dev \
  --runs artifacts/dev/runs_dev.tsv \
  --qrels data/eval/qrels_dev.tsv \
  --output artifacts/dev/selection

# 2. Слияние проверенного CP2 и новых оценок в итоговый data/eval/qrels.tsv
python -m meme_search merge-qrels \
  data/eval/qrels_cp2_verified.tsv \
  artifacts/final/ratings_new.tsv \
  --output data/eval/qrels.tsv

# 3. Итоговые метрики nDCG@10, MAP, MRR, тесты значимости и трассы 5 провалов по 9 системам
python -m meme_search finalize \
  --run artifacts/final/runs.tsv \
  --qrels data/eval/qrels.tsv \
  --output artifacts/final
```
