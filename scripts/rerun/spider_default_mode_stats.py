"""Significance tests for the Spider family under the official evaluator's default mode.

The official Spider script removes DISTINCT from both queries unless told to keep it.
The paper's official-rule figures use the keep-DISTINCT mode. This script re-scores every
Spider-family record of the five panel models in both modes with the official
`eval_exec_match`, repeats the tests of revision_stats.py (exact McNemar against S0,
Holm over the 20 cells of each strategy, BIRD cells unchanged) on the default-mode
verdicts, and writes the comparison to analysis/spider_default_mode.json.

Usage: python scripts/rerun/spider_default_mode_stats.py
"""
import contextlib
import io
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PANEL, STRATEGIES, UNSCORABLE, legacy_records, load_queries  # noqa: E402
from revision_stats import holm, kendall_w, load, mcnemar  # noqa: E402

EVAL_DIR = REPO / "baselines/MAC-SQL/evaluation"
OUT = REPO / "results/rerun_2026_11"
SPIDER = ["en", "zh-tw", "ja"]
_DB = {}


def _init():
    sys.path.insert(0, str(EVAL_DIR))
    for b in SPIDER:
        _DB[b] = [q["db_path"] for q in load_queries(b)]


def _score(task):
    from exec_eval import eval_exec_match
    bench, idx, pred, gold = task
    out = []
    for keep in (True, False):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                out.append(bool(eval_exec_match(db=_DB[bench][idx], p_str=pred, g_str=gold, plug_value=False,
                                                keep_distinct=keep, progress_bar_for_each_datapoint=False)))
        except Exception:
            out.append(False)
    return out


def rescore():
    """verdicts[bench, model, strategy][idx] = (keep-DISTINCT, default)."""
    kept = defaultdict(dict)
    for line in open(OUT / "kept_verdicts.jsonl", encoding="utf-8"):
        k = json.loads(line)
        if k["bench"] in SPIDER:
            kept[k["bench"], k["model"], k["strategy"]][k["idx"]] = k
    tasks, keys, verdicts = [], [], defaultdict(dict)
    for bench in SPIDER:
        qs = load_queries(bench)
        for model in PANEL:
            for strat in STRATEGIES:
                new = {}
                f = OUT / f"{bench}__{model}__{strat}.jsonl"
                if f.exists():
                    new = {(r := json.loads(l))["idx"]: r for l in open(f, encoding="utf-8") if l.strip()}
                old = legacy_records(bench, model, strat)
                for q in qs:
                    i, cell = q["idx"], (bench, model, strat)
                    if i in UNSCORABLE[bench]:
                        verdicts[cell][i] = (False, False)
                        continue
                    if i in new:
                        pred, err, ours = new[i].get("pred_sql") or "", new[i].get("error"), bool(new[i]["correct_official"])
                    else:
                        k = kept[cell][i]
                        pred, err, ours = old[i].get("pred_sql") or "", k["error"], bool(k["official"])
                    if not ours and (not pred or err):
                        verdicts[cell][i] = (False, False)
                        continue
                    tasks.append((bench, i, pred, q["gold_sql"]))
                    keys.append((cell, i))
    with ProcessPoolExecutor(8, initializer=_init) as ex:
        for (cell, i), v in zip(keys, ex.map(_score, tasks, chunksize=64)):
            verdicts[cell][i] = tuple(v)
    return verdicts


def main():
    V, M = rescore(), load()
    mismatch = sum(V[c][i][0] != M[c][i]["official"] for c in V for i in V[c])

    def vec(b, m, s, mode):
        if b == "bird":
            return np.array([M[b, m, s][i]["official"] for i in sorted(M[b, m, s])], float)
        return np.array([V[b, m, s][i][mode] for i in sorted(V[b, m, s])], float)

    res = {}
    for mode, name in ((0, "keep_distinct"), (1, "default")):
        cells = []
        for b in ["bird"] + SPIDER:
            for m in PANEL:
                v0 = vec(b, m, "s0", mode)
                for s in STRATEGIES[1:]:
                    v = vec(b, m, s, mode)
                    bb, cc = int(((v0 == 1) & (v == 0)).sum()), int(((v0 == 0) & (v == 1)).sum())
                    cells.append(dict(bench=b, model=m, strategy=s, acc_s0=round(100 * v0.mean(), 2),
                                      acc=round(100 * v.mean(), 2), drop=round(100 * (v0.mean() - v.mean()), 2),
                                      b=bb, c=cc, p=mcnemar(bb, cc)))
        summary = {}
        for s in STRATEGIES[1:]:
            sel = [c for c in cells if c["strategy"] == s]
            for c, a in zip(sel, holm([c["p"] for c in sel])):
                c["p_holm"] = a
            sp = [c for c in sel if c["bench"] != "bird"]
            summary[s] = {"spider15_below_s0": int(sum(c["drop"] > 0 for c in sp)),
                          "spider15_sig_worse": int(sum(c["p_holm"] < .05 and c["drop"] > 0 for c in sp)),
                          "spider15_sig_better": int(sum(c["p_holm"] < .05 and c["drop"] < 0 for c in sp)),
                          "all20_sig_worse": int(sum(c["p_holm"] < .05 and c["drop"] > 0 for c in sel)),
                          "all20_sig_better": int(sum(c["p_holm"] < .05 and c["drop"] < 0 for c in sel))}
        ben = {b: {s: float(np.mean([c["acc"] - c["acc_s0"] for c in cells if c["bench"] == b and c["strategy"] == s]))
                   for s in STRATEGIES[1:]} for b in ["bird"] + SPIDER}
        rank = {b: stats.rankdata([-ben[b][s] for s in STRATEGIES[1:]]) for b in ben}
        n = lambda b, m, s: int(vec(b, m, s, mode).sum())
        res[name] = {
            "cells": cells, "summary": summary,
            "mean_s2_drop": {b: round(float(np.mean([c["drop"] for c in cells if c["bench"] == b and c["strategy"] == "s2"])), 2) for b in SPIDER},
            "ranking": {b: sorted(ben[b], key=lambda s: -ben[b][s]) for b in ben},
            "kendall_w_spider3": round(float(kendall_w(np.array([rank[b] for b in SPIDER]))), 3),
            "kendall_w_all4": round(float(kendall_w(np.array([rank[b] for b in ben]))), 3),
            "spearman_s0_vs_s2drop": {b: round(float(stats.spearmanr([n(b, m, "s0") for m in PANEL],
                                                                     [n(b, m, "s0") - n(b, m, "s2") for m in PANEL])[0]), 3) for b in SPIDER},
        }
    changed = []
    for a, d in zip(res["keep_distinct"]["cells"], res["default"]["cells"]):
        sa = (a["p_holm"] < .05) * np.sign(a["drop"])
        sd = (d["p_holm"] < .05) * np.sign(d["drop"])
        if a["bench"] != "bird" and sa != sd:
            changed.append({"bench": a["bench"], "model": a["model"], "strategy": a["strategy"],
                            "keep_distinct": {k: a[k] for k in ("drop", "b", "c", "p_holm")},
                            "default": {k: d[k] for k in ("drop", "b", "c", "p_holm")}})
    diff = [100 * (vec(b, m, s, 1).mean() - vec(b, m, s, 0).mean()) for b in SPIDER for m in PANEL for s in STRATEGIES]
    out = {"keep_distinct_vs_matrix_mismatches": mismatch,
           "accuracy_default_minus_keep_distinct_pp": {"min": round(min(diff), 2), "max": round(max(diff), 2), "mean": round(float(np.mean(diff)), 2)},
           "cells_whose_significance_changes": changed, **res}
    path = OUT / "analysis/spider_default_mode.json"
    json.dump(out, open(path, "w"), indent=1)
    print("mismatches vs matrix:", mismatch)
    for name in res:
        print(name, json.dumps(res[name]["summary"]), res[name]["mean_s2_drop"], res[name]["ranking"], res[name]["kendall_w_all4"])
    print("changed:", json.dumps(changed, indent=1))
    print("accuracy diff:", out["accuracy_default_minus_keep_distinct_pp"])


if __name__ == "__main__":
    main()
