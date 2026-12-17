"""Створює 'ПРОЄКТНІ РІШЕННЯ (виправлено v2).docx' з копії v1 за DOCX_EDITS_DIFF.md.

Оригінал і v1 НЕ змінюються (читаються, результат пишеться в новий файл).
Запуск: python build_docx_v2.py [--blockb]  (--blockb додає абзац Блока Б, якщо є block_b/block_b_summary.csv)
"""
import copy, re, sys
from pathlib import Path
import docx
from docx.oxml.ns import qn
from docx.shared import Twips

ROOT = Path(r"C:\Users\Bogdan\Desktop\ВУЗ\data maga")
SRC = Path(__file__).with_name("docx_src") / "v1_copy_vyspravleno.docx"  # копія v1 (оригінал у корені перейменовано/переміщено)
import os
DST = Path(os.environ.get("DOCX_DST", str(ROOT / "ПРОЄКТНІ РІШЕННЯ (v2).docx")))  # ім'я, під яким користувач зберіг v2; бекап перед записом — docx_src/v2_before_blockb_backup.docx
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"

d = docx.Document(str(SRC))
P = d.paragraphs  # знімок початкової нумерації
log = []


def base_rpr(p):
    r = p._p.find(qn("w:r"))
    rpr = r.find(qn("w:rPr")) if r is not None else None
    return copy.deepcopy(rpr) if rpr is not None else None


def rebuild(p, segs):
    """Замінює всі звичайні run-и абзацу на segs=[(text, {'b':bool,'sup':bool})]; pPr зберігається."""
    rpr0 = base_rpr(p)
    for ch in list(p._p):
        if ch.tag in (qn("w:r"), qn("w:proofErr")):
            p._p.remove(ch)
    for text, fmt in segs:
        r = p.add_run(text)
        if rpr0 is not None:
            rpr = copy.deepcopy(rpr0)
            for tag in ("w:b", "w:bCs", "w:vertAlign"):
                for e in rpr.findall(qn(tag)):
                    rpr.remove(e)
            old = r._r.find(qn("w:rPr"))
            if old is not None:
                r._r.remove(old)
            r._r.insert(0, rpr)
        r.bold = True if fmt.get("b") else None
        if fmt.get("sup"):
            r.font.superscript = True


def segs_from(text, label=None):
    """label (жирний початок) + текст; «^X» → надрядковий X."""
    segs = []
    if label:
        assert text.startswith(label)
        segs.append((label, {"b": True}))
        text = text[len(label):]
    pos = 0
    for m in re.finditer(r"\^(\{[^}]+\}|\([^)]+\)|[0-9A-Za-zα]+)", text):
        if m.start() > pos:
            segs.append((text[pos:m.start()], {}))
        segs.append((m.group(1).strip("{}()"), {"sup": True}))
        pos = m.end()
    if pos < len(text):
        segs.append((text[pos:], {}))
    return segs


def replace_in_par(p, old, new, count=1):
    texts = [r.text for r in p.runs]
    full = "".join(texts)
    assert full.count(old) == count, (old, full.count(old), full[:80])
    for _ in range(count):
        idx = full.find(old)
        end = idx + len(old)
        pos = 0
        first = True
        for r, t in zip(p.runs, texts):
            s, e = pos, pos + len(t)
            pos = e
            if e <= idx or s >= end:
                continue
            a, b = max(idx, s) - s, min(end, e) - s
            if first:
                r.text = t[:a] + new + t[b:]
                first = False
            else:
                r.text = t[:a] + t[b:]
        texts = [r.text for r in p.runs]
        full = "".join(texts)


def omml_replace(p, old, new):
    hits = [t for t in p._p.iter("{%s}t" % M) if t.text == old]
    assert len(hits) == 1, (old, len(hits))
    hits[0].text = new


def clone_after(anchor_el, proto_p, segs):
    el = copy.deepcopy(proto_p._p)
    anchor_el.addnext(el)
    from docx.text.paragraph import Paragraph
    np_ = Paragraph(el, proto_p._parent)
    rebuild(np_, segs)
    return np_


def set_cell(cell, text, bold=False):
    ps = cell.paragraphs
    for extra in ps[1:]:
        extra._p.getparent().remove(extra._p)
    rebuild(ps[0], [(text, {"b": bold})])


# ---------- 0. Гарантії позиціонування ----------
assert P[7].text.startswith("Обмеження щодо даних")
assert P[63].text.startswith("Висновок: гарантія")
assert P[62].text.startswith("Фактична кількість")
assert P[64].text.startswith("Припущення про незалежність")
assert P[65].text.startswith("Потужність перевірки")
assert P[61].text.startswith("Аналогічно можете")

# ---------- П1. flaky (simulator.py:1908–2004) ----------
p7_text = ("Обмеження щодо даних. Ознака flaky=True (label=0) присвоюється лише тоді, коли виконуються одночасно три умови: "
           "(1) для пари «коміт–тест» є і падіння, і успішний запуск (змішаний результат); "
           "(2) за порядком запусків (job_order) падіння передує успішному повтору (послідовність fail → pass); "
           "(3) середовище запусків (environment_id) відоме й однакове для всіх запусків. "
           "Запуски різних job-ів однієї збірки (матриця конфігурацій, спільний build_id) повторами не вважаються; такі пари мають мітку ambiguous_cross_job_matrix. "
           "Якщо середовище невідоме чи різне, flaky=False і мітка None (ambiguous_current_unknown_env / ambiguous_current_diff_env); "
           "якщо порядок не fail → pass — ambiguous_current.")
p7b_text = ("Наслідок для використаних даних. У RTPTorrent поля jdk/os/env/environment_id відсутні (аудит environment_metadata_availability), "
            "тому підтверджених flaky-пар немає: confirmed_flaky = 0 в усіх чотирьох проєктах, а всі змішані результати отримують label=None, "
            "не входять до бінарного навчання та знаменника CMR, але враховуються в бюджеті. Це загроза валідності: частина справжніх "
            "flaky-падінь лишається невизначеною, а не позначеною як label=0. Кількість неоднозначних пар і комітів показано в таблиці нижче "
            "(стовпці n_indeterminate та пари ambiguous_*). Фактичне правило реалізовано у src/simulator.py (функція reveal_ground_truth) і "
            "перевіряється тестами TestFlakyHandlingSpec (сценарії A–F).")
rebuild(P[7], segs_from(p7_text, "Обмеження щодо даних."))
clone_after(P[7]._p, P[7], segs_from(p7b_text, "Наслідок для використаних даних."))
log.append("П1: абзац 'Обмеження щодо даних' переписано (+ новий абзац про наслідок/confirmed_flaky=0); твердження про TravisTorrent прибрано")

# ---------- П2. рядок таблиці міток ----------
t1 = d.tables[1]
row = t1.rows[3]
assert row.cells[0].text.strip() == "Невідомий" and "при повторі" in row.cells[1].text
set_cell(row.cells[1], "Тест упав, а при повторі на тому самому коді за тих самих (відомих і однакових) умов пройшов")
set_cell(row.cells[3], "Повторний запуск у тому самому відомому середовищі дає підставу класифікувати падіння як нестабільне. "
                       "Без відомого середовища — None (ambiguous_current_unknown_env).")
log.append("П2: таблиця міток, рядок 'Невідомий / упав, при повторі пройшов'")

# ---------- П3. таблиця лічильників ----------
t5 = d.tables[5]
assert t5.rows[0].cells[0].text.startswith("Проєкт")
for tr in t5._tbl.findall(qn("w:tr")):
    tcs = tr.findall(qn("w:tc"))
    assert len(tcs) == 4
    tcs[1].addnext(copy.deepcopy(tcs[1]))
    tcs[2].addnext(copy.deepcopy(tcs[2]))
grid = t5._tbl.tblGrid
gcs = grid.findall(qn("w:gridCol"))
assert len(gcs) == 4
for g in gcs[:2]:
    grid.insert(list(grid).index(g) + 1, copy.deepcopy(g))
widths = [1350, 1000, 1300, 1000, 1300, 2550]  # twips, сума 8500 (ширина тексту сторінки A4)
t5.autofit = False
for j, w in enumerate(widths):
    t5.columns[j].width = Twips(w)
    for r_ in t5.rows:
        r_.cells[j].width = Twips(w)
hdr = ["Проєкт", "ConfCalib: дефектних (придатних)", "n_indeterminate ConfCalib", "Test: дефектних (придатних)", "n_indeterminate Test", "Висновок"]
rows = [
    ["apache@sling", "107 (107)", "121", "211 (211)", "105",
     "Даних достатньо для всіх цілей, але гарантія лише умовна (область conditional_static_inventory_only): усі 42 пропуски — коміти, де падають лише тести поза статичним інвентарем (inv_miss, 42 коміти на кожному seed). U95 = 24,97% > 20% (при α = 0,20 на seed 1: 59 пропусків, U95 = 33,5%)."],
    ["l0rdn1kk0n@wicket-bootstrap", "17 (17)", "17", "10 (10)", "17",
     "ConfCalib: достатньо для 10% і 20% (для 5% потрібно 19). Test: 10 < 14 — при 0 пропусків межа 25,9%, жодну ціль не підтверджено. Повне покриття CI (full_ci_applicable)."],
    ["SonarSource@sonarqube", "12 (12)", "18", "8 (8)", "6",
     "ConfCalib достатньо для 10% і 20%. Test: 8 < 14. Пропуски: 0 з 8 на seed 0–3 (межа 31,2%) і 1 з 8 на seed 4 (межа 47,1%); у середньому 0,2 з 8 (CMR 2,5%). Область гарантії обмежена інвентарем (conditional_static_inventory_only)."],
    ["deeplearning4j@deeplearning4j", "7 (5)", "19", "7 (4)", "19",
     "Для калібрування придатні 5 з 7 (2 без дерева джерел); при α < 0,20 порогу немає. Test: 4 придатних, межа 75,1% (1 пропуск з 4). Лише описова оцінка."],
]
for j, h in enumerate(hdr):
    set_cell(t5.rows[0].cells[j], h, bold=True)
assert len(t5.rows) == 5
for i, vals in enumerate(rows, start=1):
    for j, v in enumerate(vals):
        set_cell(t5.rows[i].cells[j], v, bold=(j == 0))

from docx.shared import Pt
for r_ in t5.rows:
    for c_ in r_.cells:
        for p_ in c_.paragraphs:
            for run_ in p_.runs:
                run_.font.size = Pt(8)

cap = "Фактична кількість дефектних змін (унікальні Git-коміти; прогін Stage 4 Opt, політика confirmed_new_fail, лише git_parent; значення однакові в усіх seed 0–4):"
rebuild(P[62], segs_from(cap, cap))
note = ("Примітка до таблиці. n_indeterminate — коміти без підтвердженого label=1, але з падінням або змішаним результатом при label=None; "
        "вони не входять до знаменника CMR, але враховуються в бюджеті. confirmed_flaky = 0 в усіх проєктах. «Придатні» — коміти, для яких відомий статичний інвентар тестів.")
clone_after(t5._tbl, P[64], segs_from(note, "Примітка до таблиці."))
log.append("П3: підпис і таблиця лічильників (+2 стовпці n_indeterminate, примітка)")

# ---------- П4. Висновок ----------
concl = ("Висновок: за результатами повного прогону (4 проєкти × 5 seed) жодна з цілей 5%, 10%, 20% на holdout-розбитті не підтверджена на рівні 95% "
         "(верхня межа Клоппера–Пірсона не нижча за ціль у жодному з проєктів): sling — CMR 19,9% при α ≤ 0,15 (42 пропуски з 211 на всіх seed; усі 42 коміти мають падіння лише в тестах поза інвентарем), U95 = 24,97%; "
         "wicket — 0 пропусків з 10 на всіх seed, U95 = 25,9%; sonar — у середньому 0,2 з 8 (CMR 2,5%: 0 з 8 на seed 0–3 і 1 з 8 на seed 4), U95 від 31,2% до 47,1%; dl4j — 1 з 4 (лише α = 0,20), U95 = 75,1%. "
         "Для wicket-bootstrap об'єднана rolling-оцінка (39 неперетинних дефектних комітів, 2 пропуски) дає U95 = 15,3% < 20% при α = 0,20; "
         "це описова оцінка за припущення незалежності комітів і лише 1 з 16 перевірених пар «проєкт × α», а не conformal-гарантія. "
         "Результати подаємо як оцінку з показаною верхньою межею, без твердження про досягнення цілі. "
         "Агрегувати проєкти не слід (різна область гарантії); для довідки сумарно в ConfCalib+Test: 318 + 27 + 20 + 14 дефектних комітів "
         "(із них придатних 318 + 27 + 20 + 9).")
rebuild(P[63], segs_from(concl, "Висновок:"))
log.append("П4: абзац 'Висновок' переписано")

# ---------- П5. нові абзаци після таблиць 'Потужність перевірки' ----------
t7 = d.tables[7]
assert "14 дефектних" in t7.rows[2].cells[0].text
anchor = t7._tbl
a1 = ("Практичний наслідок для експерименту. Навіть найбільший проєкт (sling, 211 дефектних комітів у Test) не дає підтвердження: спостережений CMR (19,9%) "
      "надто близький до цілі 20%, а в решті проєктів дефектних комітів у Test (10, 8, 4) менше за мінімум 14. Кількість дефектних змін у RTPTorrent обмежена: "
      "за історичним аудитом 20 проєктів (на старій розмітці, потребує перезапуску) жоден інший проєкт не має більше 12 дефектних комітів у ConfCalib+Test за строгого протоколу.")
a2 = ("Бюджет. На sling і sonarqube глобальний conformal-поріг відбирає майже всі тести (99,8% і 92%), економія часу лише 0,3% і 1%, тому «умовний CMR» ≈ 0% на інвентарі "
      "не свідчить про якість моделі. На wicket-bootstrap метод запускає ≈ 25–31% тестів (економія 69–75%) без пропусків, проте випадковий вибір із тим самим бюджетом "
      "(random_matched) теж дав 0 пропусків при N = 10, тож переваги над випадковим вибором не доведено.")
n1 = clone_after(anchor, P[64], segs_from(a1, "Практичний наслідок для експерименту."))
clone_after(n1._p, P[64], segs_from(a2, "Бюджет."))
log.append("П5: два нових абзаци після таблиць 'Потужність перевірки'")

# ---------- П6. математика: 3 опечатки + надрядкові ----------
# (а) M — число пропущених: вже в v1 (абзац 28) — перевірка
assert P[28].text.startswith("Де M – число пропущених")
# (б) кожен п'ятий / кожен десятий: уточнення до абзацу 48
def append_runs(p, segs):
    last = [r for r in p._p.findall(qn("w:r"))][-1]
    rpr0 = last.find(qn("w:rPr"))
    for text, fmt in segs:
        r = p.add_run(text)
        if rpr0 is not None:
            rpr = copy.deepcopy(rpr0)
            for tag in ("w:b", "w:bCs", "w:vertAlign"):
                for e in rpr.findall(qn(tag)):
                    rpr.remove(e)
            o = r._r.find(qn("w:rPr"))
            if o is not None:
                r._r.remove(o)
            r._r.insert(0, rpr)
        r.bold = None
        if fmt.get("sup"):
            r.font.superscript = True


append_runs(P[48], [(" Для порівняння: якби селектор пропускав кожен п’ятий (20%) дефектний коміт, імовірність виявити п’ять із п’яти становила б 0,8", {}),
                    ("5", {"sup": True}), (" = 32,77%; значення 59,05% (0,9", {}), ("5", {"sup": True}),
                    (") відповідає частці пропусків 10%.", {})])
# (в) степінь 29 і 9,81%: в OMML вже (1−p)^29; виправлено округлення U95
rebuild(P[44], segs_from("Нам треба підібрати таку кількість N дефектних комітів, щоб ймовірність виявити всі N за істинної частки пропусків 10% (тобто 0,9^N) була менша за 5%."))
# дубль у абзаці 45: звичайний текст «0,9²⁹=» повторював формулу Word (0,9²⁹≈0,0471)
r45 = P[45].runs
assert r45[0].text == "Отримуємо 0,9" and r45[1].text == "29" and r45[2].text == "=", [r.text for r in r45[:4]]
r45[0].text = "Отримуємо "; r45[1].text = ""; r45[2].text = ""
replace_in_par(P[49], "9,82%", "9,81%")
omml_replace(P[55], ",82", ",81")
omml_replace(P[56], ",82", ",81")
replace_in_par(P[57], "9,82%", "9,81%")
omml_replace(P[58], "2", "1")
replace_in_par(P[59], "9,82%", "9,81%")
t4 = d.tables[4]
assert t4.rows[2].cells[2].text.strip() == "9,82%"
for p_ in t4.rows[2].cells[2].paragraphs:
    if "9,82" in p_.text:
        replace_in_par(p_, "9,82%", "9,81%")
# (г) ціль 20%: числа для N=14
rebuild(P[61], segs_from(
    "Аналогічно можете порахувати для вимоги не більше 20% пропусків (цільова частка пропусків 20%): імовірність виявити всі N комітів дорівнює 0,8^N; "
    "0,8^14 = 4,40% < 5% (а 0,8^13 = 5,50% > 5%), тому потрібно N = 14, і за 0 пропусків із 14 верхня 95% межа 1 − 0,05^(1/14) = 19,26% < 20%."))
# надрядкові замість «^» у абзацах 64, 65
for k, lab in ((64, "Припущення про незалежність."), (65, "Потужність перевірки.")):
    rebuild(P[k], segs_from(P[k].text, lab))
log.append("П6: M=пропущених (є); 0,8^5=32,77% / 0,9^5=59,05% (абз.48); N=14 → 19,26% (абз.61); U95(29)=9,81% замість 9,82% (абз.49,55–59, таблиця); '^' → надрядкові (абз.44, 64, 65); прибрано дубль «0,9²⁹=» перед формулою (абз.45); ширини стовпців таблиці лічильників")

# ---------- Блок Б (опційно) ----------
if "--blockb" in sys.argv:
    exec(open(Path(__file__).with_name("docx_blockb_patch.py"), encoding="utf-8").read())

d.save(str(DST))
print("OK ->", DST)
print("\n".join(log))
