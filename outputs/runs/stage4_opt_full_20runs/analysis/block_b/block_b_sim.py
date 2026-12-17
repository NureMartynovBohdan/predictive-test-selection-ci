"""Блок Б (спрощений): симуляція затримки D і частки повних прогонів r для калібрувального вікна.

ЩО РОБИТЬ (без нових методів навчання, без змін Code_opt/src, без перезапису чекпоїнтів Stage 4):
  1. Для кожного (проєкт, seed) відтворює ті самі оцінки моделі, що й Stage 4, викликаючи run_one з src
     (monkeypatch у пам'яті процесу: перехоплюємо ймовірності ConfCalib/Test і зупиняємося до conformal-етапу).
  2. З ConfCalib беремо S_c (за визначенням compute_conformal_scores) для застосовних дефектних комітів.
  3. Деградуємо калібрувальну вибірку за ФІКСОВАНОЮ сіткою (без підбору на Test):
        D ∈ {0, 5, 20} збірок — із калібрування вилучаються дефектні коміти з останніх D збірок ConfCalib
                               (повний прогін ще не надійшов на момент початку Test);
        r ∈ {100%, 50%, 20%}   — повний прогін отримує випадкова частка r комітів (Bernoulli(r), B=400 повторів).
  4. λ = S_(k), k = ⌊α(n_eff+1)⌋ (та сама формула, що в conformal.py); поріг недоступний, якщо k < 1.
  5. Оцінка на Test: коміт пропущено, якщо T_c < λ (T_c = max p̂ серед падаючих кандидатів; вибір p̂ ≥ λ).
  Перевірка: при D=0, r=100% λ і кількість пропусків мають збігатись із чекпоїнтом Stage 4 (block_b_baseline_check.csv).

Читає (read-only): кеші df_clean (Code/…/stage4_full_experiment та Code_opt shared_cache), чекпоїнти Stage 4 (для звірки).
Пише ТІЛЬКИ в analysis/block_b/.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = Path(r"C:\Users\Bogdan\Desktop\ВУЗ\data maga\Code_opt")
RUN = ROOT / "outputs" / "runs" / "stage4_opt_full_20runs"
OUT = RUN / "analysis" / "block_b"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RUN / "preflight" / "tools"))

import runner_opt as R  # noqa: E402  (лише константи/кеш-шляхи/завантаження; нічого не запускає)
import run_experiment as RE  # noqa: E402
from conformal import (  # noqa: E402
    _effective_candidate_mask,
    compute_conformal_scores,
    get_commit_applicability_map,
)

ALPHAS = [0.05, 0.10, 0.15, 0.20]
D_GRID = [0, 5, 20]
R_GRID = [1.0, 0.5, 0.2]
B_DRAWS = 400
PROJECTS = [
    "deeplearning4j@deeplearning4j",
    "l0rdn1kk0n@wicket-bootstrap",
    "SonarSource@sonarqube",
    "apache@sling",
]


class _Stop(Exception):
    pass


def capture_probs(sim, df, seed):
    """Запускає run_one з src, перехоплює (df_split, probs) і зупиняється перед conformal-етапом."""
    cap = []
    orig_pred, orig_scores = RE._predict_split_probs, RE.compute_conformal_scores

    def hook_pred(model, cal, df_split, cols):
        out = orig_pred(model, cal, df_split, cols)
        cap.append((df_split, out[0]))
        return out

    def hook_scores(*a, **k):
        raise _Stop()

    RE._predict_split_probs, RE.compute_conformal_scores = hook_pred, hook_scores
    try:
        RE.run_one(sim, df, seed=seed, strict_min_defective=0, calibration_method="auto")
    except _Stop:
        pass
    finally:
        RE._predict_split_probs, RE.compute_conformal_scores = orig_pred, orig_scores
    assert len(cap) >= 2, "не перехоплено ймовірності ConfCalib/Test"
    return cap[0], cap[1]


def calib_table(conf_df, p_conf):
    """Застосовні дефектні коміти ConfCalib: (commit_idx, rank_in_phase, S_c) у хронологічному порядку."""
    app = get_commit_applicability_map(conf_df)
    cand = _effective_candidate_mask(conf_df)
    pe = np.where(cand, np.asarray(p_conf, dtype=float), 0.0)
    lab = conf_df["label"].to_numpy()
    cid = conf_df["commit_idx"].to_numpy()
    pos = np.flatnonzero(lab == 1)
    s = pd.Series(pe[pos]).groupby(cid[pos]).max()
    ids = [c for c in s.index if app.get(int(c), {}).get("is_applicable", True)]
    scores = np.array([float(s.loc[c]) for c in ids])
    ref = compute_conformal_scores(conf_df, p_conf)  # еталон із src
    assert len(ref) == len(scores) and np.allclose(ref, scores), "S_c не збігається з compute_conformal_scores"
    phase_cids = np.unique(cid)
    rank = np.searchsorted(phase_cids, np.array(ids))
    return np.array(ids), rank, scores, len(phase_cids)


def test_table(test_df, p_test):
    app = get_commit_applicability_map(test_df)
    t_c, meta = compute_conformal_scores(test_df, p_test, return_metadata=True, app_map=app)
    cand = _effective_candidate_mask(test_df)
    pe = np.where(cand, np.asarray(p_test, dtype=float), 0.0)
    cid = test_df["commit_idx"].to_numpy()
    lookup = {k: bool(v.get("is_applicable", True)) for k, v in app.items()}
    row_app = np.array([lookup.get(int(c), True) for c in cid], dtype=bool)
    elig = cand & row_app
    t_c = np.asarray(t_c, dtype=float)
    # Коміт, у якого НЕМАЄ падаючого тесту серед кандидатів інвентарю (усі падіння поза інвентарем), у Stage 4
    # завжди пропущений, навіть за λ = 0 (вибрати можна лише кандидатів). Позначаємо T_c = -1 (< будь-якого λ ≥ 0).
    lab = test_df["label"].to_numpy()
    pos = np.flatnonzero(lab == 1)
    has_cand = pd.Series(cand[pos]).groupby(cid[pos]).any()
    ids = [c for c in has_cand.index if app.get(int(c), {}).get("is_applicable", True)]
    assert len(ids) == len(t_c), (len(ids), len(t_c))
    t_c = np.where(has_cand.loc[ids].to_numpy(), t_c, -1.0)
    return t_c, np.sort(pe[elig]), int(len(test_df)), int(row_app.sum())


def simulate(scores, rank, n_phase, t_c, pe_sorted, n_rows, n_rows_app, rng):
    rows = []
    n_cal = len(scores)
    n_test = len(t_c)
    for D in D_GRID:
        keep_d = (n_phase - rank) > D
        for r in R_GRID:
            B = 1 if r == 1.0 else B_DRAWS
            draw = (rng.random((B, n_cal)) < r) if r < 1.0 else np.ones((B, n_cal), dtype=bool)
            avail = draw & keep_d[None, :]
            n_eff = avail.sum(axis=1)
            sorted_s = np.sort(np.where(avail, scores[None, :], np.inf), axis=1)
            for a in ALPHAS:
                k = np.floor(a * (n_eff + 1)).astype(int)
                ok = (k >= 1) & (n_eff >= 1)
                lam = np.full(B, np.nan)
                if ok.any():
                    lam[ok] = sorted_s[np.flatnonzero(ok), k[ok] - 1]
                missed = np.full(B, np.nan)
                pct = np.full(B, np.nan)
                pct_app = np.full(B, np.nan)
                if ok.any() and n_test > 0:
                    missed[ok] = (t_c[None, :] < lam[ok][:, None]).sum(axis=1)
                    nsel = len(pe_sorted) - np.searchsorted(pe_sorted, lam[ok], side="left")
                    pct[ok] = nsel / n_rows
                    pct_app[ok] = nsel / max(n_rows_app, 1)
                cmr = missed / max(n_test, 1)
                rows.append({
                    "D": D, "r": r, "alpha": a, "n_draws": B,
                    "n_cal_valid": n_cal, "n_cal_after_D": int(keep_d.sum()),
                    "n_eff_mean": float(n_eff.mean()), "n_eff_min": int(n_eff.min()), "n_eff_max": int(n_eff.max()),
                    "min_n_for_nonzero": int(np.ceil(1 / a) - 1),
                    "p_threshold_available": float(ok.mean()),
                    "lambda_mean": float(np.nanmean(lam)) if ok.any() else np.nan,
                    "lambda_p05": float(np.nanpercentile(lam, 5)) if ok.any() else np.nan,
                    "lambda_p95": float(np.nanpercentile(lam, 95)) if ok.any() else np.nan,
                    "n_test_defective": n_test,
                    "missed_mean": float(np.nanmean(missed)) if ok.any() else np.nan,
                    "cmr_mean": float(np.nanmean(cmr)) if ok.any() else np.nan,
                    "cmr_p95": float(np.nanpercentile(cmr, 95)) if ok.any() else np.nan,
                    "frac_cmr_gt_alpha": float(np.nanmean(cmr[ok] > a)) if ok.any() else np.nan,
                    "pct_pairs_selected_mean": float(np.nanmean(pct)) if ok.any() else np.nan,
                    "pct_pairs_selected_app_mean": float(np.nanmean(pct_app)) if ok.any() else np.nan,
                })
    return rows


def feasibility_rows(n_cal_by_project):
    """Точна (біноміальна) ймовірність, що поріг доступний за частки r: P(Bin(n, r) ≥ ⌈1/α⌉−1)."""
    out = []
    for proj, n in n_cal_by_project.items():
        for a in ALPHAS:
            mn = int(np.ceil(1 / a) - 1)
            for r in R_GRID:
                p = 1.0 if r == 1.0 and n >= mn else float(binom.sf(mn - 1, n, r))
                out.append({"project": proj, "n_cal_applicable": n, "alpha": a, "r": r,
                            "min_n_for_nonzero": mn, "expected_n_eff": n * r,
                            "p_threshold_available_exact": p})
            # мінімальна r для P(доступний) ≥ 95%
            lo, hi = 0.0, 1.0
            if n < mn:
                r_need = float("nan")
            else:
                for _ in range(60):
                    mid = (lo + hi) / 2
                    (hi := mid) if binom.sf(mn - 1, n, mid) >= 0.95 else (lo := mid)
                r_need = hi
            out.append({"project": proj, "n_cal_applicable": n, "alpha": a, "r": "r_min_for_95pct_availability",
                        "min_n_for_nonzero": mn, "expected_n_eff": n * r_need if r_need == r_need else np.nan,
                        "p_threshold_available_exact": r_need})
    return out


def baseline_check(project, seed, sim_rows, ckpt_dir):
    h = pd.read_csv(ckpt_dir / f"seed_{seed}_holdout.csv")
    g = h[h.method == "global_conformal"].set_index("alpha")
    res = []
    for r_ in sim_rows:
        if r_["D"] == 0 and r_["r"] == 1.0:
            a = r_["alpha"]
            ck = g.loc[a]
            avail_ck = bool(ck["threshold_available"])
            avail_me = r_["p_threshold_available"] == 1.0
            lam_ck = float(ck["lambda"]) if avail_ck else np.nan
            miss_ck = float(ck["n_missed_applicable"]) if avail_ck else np.nan
            res.append({
                "project": project, "seed": seed, "alpha": a,
                "avail_ckpt": avail_ck, "avail_sim": avail_me,
                "lambda_ckpt": lam_ck, "lambda_sim": r_["lambda_mean"],
                "missed_ckpt": miss_ck, "missed_sim": r_["missed_mean"],
                "pct_ckpt": float(ck["pct_tests_selected"]) if avail_ck else np.nan,
                "pct_sim_all_rows": r_["pct_pairs_selected_mean"], "pct_sim_app_rows": r_["pct_pairs_selected_app_mean"],
                "match_lambda_missed": bool(avail_ck == avail_me and (not avail_ck or (
                    abs(lam_ck - r_["lambda_mean"]) < 1e-9 and miss_ck == r_["missed_mean"]))),
            })
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--projects", nargs="*", default=PROJECTS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    raw_path, chk_path = OUT / "block_b_raw.csv", OUT / "block_b_baseline_check.csv"
    for proj in args.projects:
        t0 = time.time()
        slug = R.project_slug(proj)
        assert (R.CACHE_DIRS[proj] / "df_clean.pkl").exists(), f"немає кешу для {proj} — не будуємо заново"
        print(f"[BLOCK_B] {proj}: loading cache (read-only)...", flush=True)
        sim, df = R.prepare_or_load_project(proj)
        for seed in args.seeds:
            t1 = time.time()
            (conf_df, p_conf), (test_df, p_test) = capture_probs(sim, df, seed)
            ids, rank, scores, n_phase = calib_table(conf_df, p_conf)
            assert conf_df["commit_idx"].max() < test_df["commit_idx"].min(), "ConfCalib не передує Test"
            t_c, pe_sorted, n_rows, n_rows_app = test_table(test_df, p_test)
            rng = np.random.default_rng([seed, PROJECTS.index(proj), 20261217])
            rows = simulate(scores, rank, n_phase, t_c, pe_sorted, n_rows, n_rows_app, rng)
            for r_ in rows:
                r_.update({"project": proj, "seed": seed})
            chk = baseline_check(proj, seed, rows, RUN / "checkpoints" / slug)
            pd.DataFrame(rows).to_csv(raw_path, mode="a", index=False, header=not raw_path.exists())
            pd.DataFrame(chk).to_csv(chk_path, mode="a", index=False, header=not chk_path.exists())
            ok = all(c["match_lambda_missed"] for c in chk)
            print(f"[BLOCK_B] {proj} seed={seed}: n_cal={len(scores)} n_test={len(t_c)} baseline_match={ok} ({time.time()-t1:.0f}s)", flush=True)
            del conf_df, test_df, p_conf, p_test
            gc.collect()
        del df, sim
        gc.collect()
        print(f"[BLOCK_B] {proj}: done in {time.time()-t0:.0f}s", flush=True)
    print("[BLOCK_B] ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
