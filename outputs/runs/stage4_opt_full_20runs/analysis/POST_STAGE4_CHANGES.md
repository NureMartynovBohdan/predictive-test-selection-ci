# Что менялось после завершения Stage 4 (20/20, 2026-12-16)

Код `src/`, `tests/` и чекпоинты Stage 4 **не менялись** (SHA-манифест: `src_hashes_ok=True`).

Менялось только:
- `README.md` (tracked) — правки документации (счётчики, abstention, 4 модуля, Stage 4 Opt, Блок Б); diff: `analysis/README_changes.diff`.
- Новые нетрекаемые файлы: `analysis/` (таблицы T1–T5, скрипты, `block_b/`, `docx_src/`), `ПРОЄКТНІ РІШЕННЯ (v2).docx` (вне репозитория, рядом с `Code_opt`).

## Почему `verify_opt.py` теперь показывает V9 = false (11/12)

V9 сравнивает отпечаток `git diff HEAD` с записанным в `preflight_manifest.json` (`4fe45479…`). `README.md` входит в этот diff, поэтому после правки README отпечаток изменился.
Проверка: `git diff HEAD -- . ':!README.md'` даёт ровно `4fe454799fad8a84…` — то есть кроме README ни один отслеживаемый файл (включая 47 удалённых файлов `outputs/runs/2026-12-04_*`) не изменился. Остальные части V9 (`src_hashes_ok`, `hist_ok`, `git diff --check` rc=0) проходят. Результаты Stage 4 (V0–V8, V10, V11) без изменений: 11/12 + V9 объяснён README.
