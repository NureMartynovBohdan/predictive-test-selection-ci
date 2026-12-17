# READY_FOR_STAGE4_OPT — preflight-отчёт (2026-12-16)

**Вердикт: READY_FOR_STAGE4_OPT (с 4 оговорками из §7).** Stage 4 НЕ запускался. Ждём подтверждения.
Не менялись: `Code/` (в т.ч. 13/20 чекпоинтов), `Code_opt/src/`, `Code_opt/tests/`. Новые проекты не добавлялись.

## 1. Тесты
`pytest tests/test_all.py -v` в `Code_opt`: **146 passed in 42.35s** (лог: scratchpad `pytest_opt.log`).

## 2. Единая таблица (4 проекта; Code_opt-артефакты + df_clean через `Code_opt/src`)
Источники: `preflight/phase_counts/*.json` (мой счётчик `tools/count_phases.py`, читает кэши read-only) и `holdout.csv` контрольных чекпоинтов Code_opt (sling s0, wicket s0, dl4j s0, sonar s1). Значения идентичны во всех доступных seed (хронологический сплит от seed не зависит).

| Проект | Фаза | Коммитов | Дефектных всего | Применимых (applicable) | Исключено (inapplicable) | n_indeterminate |
|---|---|---:|---:|---:|---:|---:|
| apache@sling | ConfCalib | 740 | 107 | 107 | 0 | **121** |
| apache@sling | Test | 987 | 211 | 211 | 0 | 105 |
| wicket-bootstrap | ConfCalib | 95 | 17 | 17 | 0 | 17 |
| wicket-bootstrap | Test | 121 | 10 | 10 | 0 | 17 |
| sonarqube | ConfCalib | 316 | 12 | 12 | 0 | **18** |
| sonarqube | Test | 416 | 8 | 8 | 0 | 6 |
| deeplearning4j | ConfCalib | 139 | 7 | 5 | 2 (missing_tree) | 19 |
| deeplearning4j | Test | 186 | 7 | 4 | 3 (missing_tree) | 19 |

* Проверка метода: мой `n_indeterminate` для Test совпал с `n_indeterminate_commits` из чекпоинтов во всех 4 проектах (105/17/6/19) → ConfCalib посчитан тем же кодом (`evaluate._count_indeterminate_commits`) и достоверен.
* «Применимые/исключённые» берутся из чекпоинтов (`n_defective_applicable`, `n_inapplicable_defective_commits`, `n_def_conf_calib_valid`). Мой собственный столбец applicability в `phase_counts/*.json` (всегда 0) **недостоверен** (атрибуты инвентаря теряются при сплите) — игнорировать. Тот же дефект есть в `phase_commit_counts.csv` старого раннера Code (applicable=0).
* Охват гарантии (`guarantee_scope`): wicket — `full_ci_applicable`; sling, sonar — `conditional_static_inventory_only`; dl4j — `inapplicable_missing_source_tree` (64 коммита Test без дерева).

### Пары `ambiguous_*` и `confirmed_flaky` (пары коммит–тест)
| Проект | Фаза | ambiguous_current | …_unknown_env | …_cross_job_matrix | parent_mixed | confirmed_flaky |
|---|---|---:|---:|---:|---:|---:|
| sling | ConfCalib / Test | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| wicket | ConfCalib / Test | 0 / 58 | 29 / 29 | 0 / 0 | 29 / 29 | 0 / 0 |
| sonar | ConfCalib / Test | 4 / 3 | 4 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| dl4j | ConfCalib / Test | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Весь df_clean (по проекту): sling — `ambiguous_cross_job_matrix` 1642, `unknown_env` 3, `ambiguous_current` 2; wicket — 176 + 172; sonar — 28 + 20 + matrix 2; dl4j — `unknown_env` 2. **`confirmed_flaky = 0` во всех 4 проектах** (согласуется с `stage1_audit/environment_metadata_availability.csv`: jdk/os/env/environment_id отсутствуют в RTPTorrent) → все смешанные пары → `label=None`.

## 3. Декомпозиция 42 пропусков, `apache@sling` seed 0 (Code_opt)
Из `holdout.csv`/`miss.csv`/`meta.json`, global_conformal, **одинаково при всех α = 0,05…0,20**:
* Пропущено 42 из N=211; **`missing_from_inventory` = 42/42 (100 %)**, подкатегория `unresolved_inventory` = 42; `score_below_cutoff` = 0. Во всех 42 коммитах `n_cand_fail=0`, `n_noncand_fail=1`: единственный упавший тест вне статического инвентаря.
* residual_risk: 70 пропусков = 42 (инвентарь) + 28 (`score_below_cutoff`).

| Показатель | Значение |
|---|---|
| Условный CMR на применимом статическом инвентаре (`cmr_conditional_static_subset`, 0 из 169 коммитов, где упавший тест в инвентаре) | **0,0 %** (U95 при N=169, 0 пропусков = 1,76 % — расчёт по формуле 1−0,05^(1/169), в чекпоинте не хранится) |
| `cmr` (знаменатель 211) | 19,905 % (42/211), **U95 = 24,97 %** |
| `cmr_worst_case_full_ci` | 19,905 % (n_missed_worst_case=42), **U95 тот же 24,97 %** (`cmr_clopper_pearson_one_sided_upper_95` — единственный сохранённый U95) |
| `full_ci_guarantee_claimed` | False; `guarantee_scope = conditional_static_inventory_only` |

**Новый важный факт (не был в аудите):** при sling λ = 0,000784 одинаково для всех α, `pct_tests_selected` = 99,83 %, `pct_duration_saved` = 0,30 %. То есть global_conformal на sling фактически «запускает почти всё», кривая «α ↔ бюджет» вырождена (плоская), а BSS модели 0,0126. Условный CMR=0 тривиален. В диплом это нужно писать честно: гарантия выполнена за счёт отсутствия экономии, а 19,9 % — это дыра инвентаря, не работа conformal.

## 4. `outputs/dataset_audit.csv` по 20 проектам RTPTorrent
Файла нет на диске ни в `Code`, ни в `Code_opt`; восстановлен из git (`git show e9553ce:outputs/dataset_audit.csv`; более ранний `d7faeed` — старые метки). **Это Stage-0 разметка (старые границы фаз), порядок величины верен, точные числа устарели.**
* Строгий протокол (git_parent ONLY + confirmed_new_fail): ConfCalib/Test, кроме 4 отобранных — cloudify 5/7, HikariCP 3/9, LittleProxy 6/0, buck 4/4, jcabi 0/6, DSpace 2/2, titan 2/2, остальные ≤3. Максимум Conf+Test = 12 (cloudify) при минимуме 4 (ConfCalib) и 14–59 (Test) → **ни один дополнительный проект не подходит**. square@okhttp: 102 дефекта всего, но 0/0 в ConfCalib/Test. Вывод: **выборка из 4 проектов исчерпывающая для RTPTorrent** (при условии, что аудит не перезапускался на новых метках — рекомендую один read-only перезапуск `audit_dataset.py` для цифр в тексте).

## 5. Блок Б (D ∈ {0,5,20}, r ∈ {100,50,20}%, окно 50/100/200 дефектов)
В `src/` нет реализации задержки/частичных прогонов/IPW (grep `delay|ipw|epsilon|feedback` — пусто). Не подтвердился потому, что (1) он не реализован, (2) окно 50/100/200 дефектных коммитов нереализуемо: ConfCalib 7–107 (≥50 только у sling), (3) без Блока А нет подтверждённой гарантии, которую стоило бы «ломать» задержкой. Оценить отдельно по итогам Stage 4 **без изменения алгоритмов нельзя**: нужен новый симулятор обратной связи. Допустимо только как обсуждение/ограничение; rolling-окна (3 шт.) показывают устойчивость во времени, но не задержку меток.

## 6. Подготовка Code_opt (Блок 2)
* Рабочее дерево: HEAD `eb91080` + незакоммиченные правки (7 изменённых и 4 неотслеживаемых модуля `src/`); `git diff --check` rc=0 (только предупреждения LF→CRLF). Снимок: `preflight/git_status_short.txt`, `stage_diff_head.patch`, `git_diff_check.txt`. Коммит НЕ делался.
* SHA256: `preflight/sha256_manifest.txt` (19 `.py`: `src/` 11, `tests/` 1, `tools/` 7), `preflight_manifest.json` (diff sha `4fe45479…`). Оригинал `Code`: 12 `.py` захэшированы, **0 расхождений** с Stage 3.7-снимком (8 файлов) и 13 done-флагов на месте (`code_original_sha256_snapshot.json`).
* Конфигурация (проверяется в `preconditions()`): 4 проекта; seeds 0–4; ALPHAS [0.05,0.1,0.15,0.2]; сплит 0.5/0.15/0.15/0.20; rolling_splits=3; policy `confirmed_new_fail`; `include_fallback_parents=False` (строгий git_parent); calibration auto.
* Чистая папка `stage4_opt_full_20runs/{preflight,checkpoints,logs,final}`: `checkpoints/` и `final/` — **0 файлов** (`logs/` содержит `count_phases.log`). В `Code_opt/src` и `tests` жёстких ссылок на `Code` нет (grep по `.py`).
* **Скрипты раннера/postprocess/verify лежали вне проекта** (`~/.gemini/antigravity/brain/.../scratch/`, ROOT=`Code`). Созданы копии в `preflight/tools/` (оригиналы не тронуты), генератор `make_tools.py`: `runner_opt.py`, `postprocess_opt.py`, `verify_opt.py`, `run_all_20_failfast.py`, `make_preflight.py`, `count_phases.py`.
* Песочница (временная, удалена): 4 контрольных чекпоинта → `postprocess_opt` честно отказывается (`Missing checkpoint … seed_1_done.flag`), `verify_opt` даёт `V0: completed=4/20 missing=16`, exit 1, `Code` не подмешивается (V11 + раздельные пути).
* `full_ci_guarantee_claimed`: в `run_experiment.py` (не менять) он считается для **всех** методов без привязки к `guarantee_type`. В `postprocess_opt` добавлен фильтр `claimed & guarantee_type=='conformal_marginal_guarantee'` (исходное значение — в `full_ci_guarantee_claimed_unfiltered`), `verify V10` проверяет пару. **Оговорка:** в 4 контрольных чекпоинтах claimed=False для всех строк, поэтому фильтр на реальных данных не исполнялся (проверен синтаксически/логически).
* Исполнитель `run_all_20_failfast.py`: порядок dl4j → wicket → sonar → sling × seeds 0–4; перед КАЖДЫМ прогоном — SHA-манифест + оригинал `Code` без изменений; после — валидация (64/24 строки, дубли, α, fallback_executed==False, diag.npz, meta↔csv, done.flag, tmp-файлы); `sys.exit(1)` при первой ошибке. Без флага `--confirm-launch` не запускается; `--dry-run` прошёл (`DRY_RUN_OK`).
* Прогноз времени (по контрольным seed): dl4j 5×22 с, wicket 5×40 с, sonar 5×411 с + загрузка кэша, sling 5×972 с + загрузка ≈ **~2 ч**.
* Различие wicket seed 0 `Code` vs `Code_opt`: `apfdc` и `conditional_apfdc`, **max |Δ| = 2,22e-16** (2 ULP при 0,686; ULP=1,11e-16); выбранные тесты, λ, τ, n_selected, cmr, n_missed — **побитово равны**. **Уточнение к вашей формулировке:** отличаются 16 из 64 строк (retest_all ×4, fixed_0.5 ×4, recently_failed ×4, naive_residual, residual_risk, random_matched, residual_risk_cost_aware α=0,15), а не одна.

## 7. Оговорки / решения для вас
1. **Входные кэши `df_clean.pkl`** (6–4 ГБ) для dl4j, wicket, sonar берутся read-only из `Code/outputs/runs/stage4_full_experiment/checkpoints/*` (sling — из `Code_opt/.../shared_cache`). Это вход данных, собранный неизменным data-слоем (`simulator/features/models` хэш не менялся), но формально это обращение к `Code`. Альтернатива — пересобрать кэши в `Code_opt` (sonar ~77 мин + sling), около +2 ч. **Нужно ваше решение.**
2. Рабочее дерево `Code_opt` не закоммичено; защита — SHA-манифест. Рекомендую зафиксировать коммитом перед запуском (я не делал).
3. `README`/дефолт `N_SEEDS=20` в `src` остаётся; раннер задаёт seeds явно.
4. Результат sling вырожден (§3): ожидайте плоскую «α ↔ бюджет» и 42 пропуска при любом α.

## 8. Чек-лист правок документации (БЕЗ финальных выводов Stage 4)
### README.md (`Code_opt/README.md`)
| Строка | Что сейчас | Правка |
|---|---|---|
| 157 | «…безпечний fallback запуску повного інвентарю» | Заменить: при `n < ⌈1/α⌉−1` или недоступном пороге — строгая абстенция `calibration_status="unavailable_threshold"`, никаких fallback-запусков (`fallback_executed=False`, метрики NaN) |
| 273 | «4 проєкти × 20 seeds × 4 alpha» | «× 5 seeds (0–4)»; уточнить, что дефолт CLI `N_SEEDS=20` не используется в Stage 4 |
| 206–213 | в списке `src/` 6 модулей | Добавить `static_inventory.py`, `stage2_reconciliation.py`, `stage3_2_deliverables.py`, `stage3_inventory_audit.py`; описать назначение |
| 105–108 | 30/53, 26/11, 14/9, 10/5; «80 дефектів» sonar | Таблица из §2 + `n_indeterminate` |
| 110, 309 | «аудит `outputs/dataset_audit.csv`» | Файла нет в дереве; пометить как восстановленный из git/перезапустить аудит |
| 231–233 | legacy-скрипты `filter_defective_commits.py` и др. | Проверить существование, иначе удалить |
| новое | — | Раздел про Stage 4 Opt: папка `stage4_opt_full_20runs`, manifest, fail-fast исполнитель, `unavailable_threshold`, область гарантии (full_ci/conditional/inapplicable) |

### `ПРОЄКТНІ РІШЕННЯ (виправлено).docx` — таблица правок на согласование (docx НЕ переписывался)
| № | Место | Сейчас | Предлагается | Статус |
|---|---|---|---|---|
| a | Таблица «Фактична кількість…» (apache 30/53, wicket 26/11, sonar 14/9, dl4j 10/5) + вывод «достатньо лише для sling» | устарело | Таблица §2 (ConfCalib/Test: всего, применимо, `n_indeterminate`); вывод: ни одна цель 5/10/20 % не подтверждена; sling — только условная гарантия | нужна правка |
| b | Абзац «Обмеження щодо даних» (стр. «flaky=True визначається саме за змішаними результатами…») | неточно | «flaky=True ⇔ порядок fail→pass по `job_order` (простой повтор в **одном и том же** job-ряду, не sibling-jobs одной сборки), `environment_id` известен и одинаков одновременно (`simulator.py:1908–1950`). Иначе `flaky=False`, метка None (`ambiguous_current[_unknown_env/_diff_env]` / `ambiguous_cross_job_matrix`). В RTPTorrent поля jdk/os/env отсутствуют ⇒ `confirmed_flaky=0`, все смешанные пары → None (угроза валидности); доля таких пар — см. §2» | нужна правка |
| c1 | Определение CMR: «M — число…» | в «виправлено» уже «пропущених» | оставить | **уже исправлено** |
| c2 | «кожен п'ятий» и 59 % | заменено на «кожен десятий» (0,9⁵=59,05 %) — согласовано | вариант пользователя (20 % ⇒ 0,8⁵=32,77 %) тоже верен; достаточно одного | **уже исправлено**, выбрать формулировку |
| c3 | Раздел для N=29: степень 14→29 и «19,3 % < 10 %» | в «виправлено» стоит 9,82 % < 10 %; «0,95^29≈23 %» верно | сверить показатель степени 29 в формулах-объектах | **частично**: текстом ок, формулы-объекты проверить глазами |
| d1 | Формулы (степени `0,9²`, `0,929=`) | при извлечении текста показатели потеряны | открыть в Word, проверить, что это надстрочные/OMML (моей проверкой невозможно) | требует визуальной проверки |
| d2 | «У TravisTorrent і RTPTorrent окремого прапорця flaky немає / немає повторних прогонів» | подтверждено частично: для RTPTorrent `environment_metadata_availability.csv` — jdk/os/env/environment_id отсутствуют; `rerun_provenance_audit.csv` — есть дубли `same_job_dup_rows` (напр. sling 44 690) | убрать общее утверждение про TravisTorrent (не проверено); сформулировать только про RTPTorrent: нет метаданных окружения, поэтому повторы нельзя отнести к «тем же условиям» | нужна правка |
| e | Таблица меток (parent_mixed и др.) | добавлена, сверена с `simulator.py` | оставить | ок |

## 9. Решение пользователя (2026-12-16)
Кэши df_clean: **читать из Code (read-only)** для dl4j, wicket, sonar; sling — из Code_opt shared_cache. Пересборка не требуется. Запуск Stage 4 по-прежнему ждёт отдельного подтверждения.
