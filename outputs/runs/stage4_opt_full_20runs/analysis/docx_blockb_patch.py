# Виконується всередині build_docx_v2.py (--blockb): додає в кінець документа розділ про Блок Б.
import pandas as pd
import re as _re
_dec = lambda x: _re.sub(r"(\d)\.(\d)", r"\1,\2", x)  # десяткова кома
_B = Path(__file__).with_name("block_b")
_s = pd.read_csv(_B / "block_b_summary.csv")
_f = pd.read_csv(_B / "block_b_feasibility.csv")
_chk = pd.read_csv(_B / "block_b_baseline_check.csv")
_short = {"deeplearning4j@deeplearning4j": "dl4j", "l0rdn1kk0n@wicket-bootstrap": "wicket-bootstrap",
          "SonarSource@sonarqube": "sonarqube", "apache@sling": "sling"}
_ord = list(_short)


def _pct(x):
    if pd.isna(x):
        return "—"
    t = f"{100*x:.1f}"
    return (t[:-2] if t.endswith(".0") else t).replace(".", ",") + "%"


def _cell(proj, a, D, r, col):
    g = _s[(_s.project == proj) & (_s.alpha == a) & (_s.D == D) & (_s.r == r)]
    return g.iloc[0][col]


def _rmin(proj, a):
    g = _f[(_f.project == proj) & (_f.alpha == a) & (_f.r == "r_min_for_95pct_availability")]
    v = float(g.iloc[0].p_threshold_available_exact)
    if pd.isna(v):
        return "недосяжна"
    import math as _m
    return f"{_m.ceil(1000*v - 1e-9)/10:.1f}".replace(".", ",") + "%"  # округлення ВГОРУ до 0,1 п.п.


assert _chk.match_lambda_missed.all(), "baseline Блока Б не збігається зі Stage 4"
_n_ok, _n_all = int(_chk.match_lambda_missed.sum()), len(_chk)

_proto_head = P[67]
assert _proto_head.text.startswith("Оцінка результатів тестування")
_proto_txt = P[64]
_last = d.paragraphs[-1]._p

h = clone_after(_last, _proto_head, [("Блок Б (спрощена симуляція): затримка D і частка повних прогонів r", {"b": True})])
t1 = ("Що зроблено. Без нових методів навчання змодельовано деградацію калібрувального вікна для того самого порога λ = S(k), k = ⌊α(n+1)⌋. "
      "Фіксована сітка (без підбору на Test): затримка D ∈ {0, 5, 20} збірок (із калібрування виключаються дефектні коміти з останніх D збірок ConfCalib) "
      "і частка повних прогонів r ∈ {100%, 50%, 20%} (повний прогін отримує випадкова частка r комітів; 400 повторів). Оцінки моделі беруться з Stage 4 (seed 0–4), "
      f"на Test оцінюється той самий фіксований селектор. Перевірка: при D = 0 і r = 100% симуляція відтворює поріг λ і кількість пропусків Stage 4 у {_n_ok} із {_n_all} випадків (проєкт × seed × α).")
a1 = clone_after(h._p, _proto_txt, segs_from(t1, "Що зроблено."))

w, so, sl, dl = _ord[1], _ord[2], _ord[3], _ord[0]
t2 = (f"Результат 1: головний ефект — на доступність порога. Зі зменшенням r кількість дефектних комітів у калібруванні n_eff падає, а k = ⌊α(n_eff+1)⌋ стає меншим за 1. "
      f"Для wicket-bootstrap при α = 0,10 поріг доступний у {_pct(_cell(w,0.1,0,1.0,'p_threshold_available'))} випадків при r = 100%, "
      f"{_pct(_cell(w,0.1,0,0.5,'p_threshold_available'))} при r = 50% і {_pct(_cell(w,0.1,0,0.2,'p_threshold_available'))} при r = 20%; "
      f"при D = 20 і r = 50% — {_pct(_cell(w,0.1,20,0.5,'p_threshold_available'))}. Для sonarqube (12 дефектних комітів у калібруванні) при α = 0,10 і r = 50% — "
      f"{_pct(_cell(so,0.1,0,0.5,'p_threshold_available'))}. sling (107 комітів) майже нечутливий: поріг доступний навіть при r = 20% (при α = 0,05 — "
      f"{_pct(_cell(sl,0.05,0,0.2,'p_threshold_available'))}). Мінімальна частка r для доступності порога ≥ 95% (α = 0,10): "
      f"sling {_rmin(sl,0.1)}, wicket-bootstrap {_rmin(w,0.1)}, sonarqube {_rmin(so,0.1)}, dl4j {_rmin(dl,0.1)}.")
t2 = _dec(t2)
a2 = clone_after(a1._p, _proto_txt, segs_from(t2, "Результат 1:"))

t3 = (f"Результат 2: вплив на CMR. На wicket-bootstrap при α = 0,20 середній CMR зростає з {100*_cell(w,0.2,0,1.0,'cmr_mean'):.1f}% (r = 100%) до "
      f"{100*_cell(w,0.2,0,0.5,'cmr_mean'):.1f}% (r = 50%) і {100*_cell(w,0.2,0,0.2,'cmr_mean'):.1f}% (r = 20%), а 95-й перцентиль найгіршого seed — до "
      f"{100*_cell(w,0.2,0,0.2,'cmr_p95_worst_seed'):.0f}%: поріг стає нестабільним. Проте N у Test = 10 (sonarqube — 8, dl4j — 4), тому різницю CMR між режимами "
      f"статистично підтвердити неможливо. На sling (N = 211) при α ≤ 0,15 CMR ≈ {100*_cell(sl,0.1,0,1.0,'cmr_mean'):.1f}% незалежно від D і r (тобто вище за α): це 42 коміти, "
      "у яких падають лише тести поза інвентарем, а поріг виродився (λ ≈ 0, відбирається 99,8% тестів), — не наслідок D чи r. "
      f"При α = 0,20 на sling середній CMR {100*_cell(sl,0.2,0,1.0,'cmr_mean'):.1f}% (r = 100%), {100*_cell(sl,0.2,0,0.5,'cmr_mean'):.1f}% (r = 50%), {100*_cell(sl,0.2,0,0.2,'cmr_mean'):.1f}% (r = 20%): "
      f"середнє майже не змінюється, але 95-й перцентиль зростає з {100*_cell(sl,0.2,0,1.0,'cmr_p95_worst_seed'):.0f}% до {100*_cell(sl,0.2,0,0.2,'cmr_p95_worst_seed'):.0f}%.")
t3 = _dec(t3)
a3 = clone_after(a2._p, _proto_txt, segs_from(t3, "Результат 2:"))

t4 = ("Висновок і обмеження. Підтверджено лише механізм: менша частка повних прогонів і затримка зменшують n_eff, роблять поріг недоступним або нестабільним; "
      "вплив на conformal-гарантію (CMR ≤ α) на цих даних не підтверджено і не спростовано через малу кількість дефектних комітів у Test. "
      "Не виконано повний Блок Б: немає симулятора зворотного зв’язку (модель бачить лише вибрані тести), перенавчання кожні N збірок, ε-дослідження, IPW, "
      "метрик «сліпих» тестів і затримки виявлення пропусків. Симуляція статична (один holdout, без повторного калібрування під час Test); "
      "повні прогони обираються випадково й незалежно від результату (зміщений вибір не моделювався).")
a4 = clone_after(a3._p, _proto_txt, segs_from(t4, "Висновок і обмеження."))

# компактна таблиця: α = 0,10 та 0,20, D = 0
_tbl = d.add_table(rows=1, cols=8)
_tbl.style = d.tables[5].style
_hdr = ["Проєкт", "α", "мін. n для λ>0", "n калібр.", "P(поріг) r=100%", "r=50%", "r=20%", "r_min (95%)"]
for j, x in enumerate(_hdr):
    set_cell(_tbl.rows[0].cells[j], x, bold=True)
for proj in _ord:
    for a in (0.10, 0.20):
        row = _tbl.add_row()
        ncal = int(_cell(proj, a, 0, 1.0, "n_cal_valid"))
        vals = [_short[proj], f"{a:.2f}".replace(".", ","), str(int(_cell(proj, a, 0, 1.0, "min_n_for_nonzero"))), str(ncal),
                _pct(_cell(proj, a, 0, 1.0, "p_threshold_available")), _pct(_cell(proj, a, 0, 0.5, "p_threshold_available")),
                _pct(_cell(proj, a, 0, 0.2, "p_threshold_available")), _rmin(proj, a)]
        for j, x in enumerate(vals):
            set_cell(row.cells[j], x, bold=(j == 0))
for r_ in _tbl.rows:
    for c_ in r_.cells:
        for p_ in c_.paragraphs:
            for run_ in p_.runs:
                run_.font.size = Pt(8)
_tbl.autofit = False
a3._p.addnext(_tbl._tbl)   # таблиця після «Результат 2», перед «Висновок і обмеження»
log.append("П8: розділ 'Блок Б' (4 абзаци + таблиця доступності порога), за фактичним результатом block_b_summary.csv")
