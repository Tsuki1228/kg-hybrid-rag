"""实验运行器：一键复现论文中的全部实验.

用法::

    python scripts/run_experiments.py --data data/MetaQA --out results

实验清单
--------
E1 主结果        : 6 种方法 × {vanilla, NTM} × {2-hop, 3-hop}
E2 预算研究      : 搜索预算 {40, 80, 160, 320} 下的 F1 / Recall@K
E3 消融实验      : 去掉 A*/MCTS/GA、对比重排、校准、类型先验、结构先验、top-1 选择
E4 校准与拒答    : 小样本规模 {20, 50, 100, 200}、ECE、风险-覆盖率曲线
E5 先验失效压力测试: 词法先验以概率 p 置为均匀分布时的鲁棒性
E6 案例分析      : 典型成功/失败样例（含证据路径）
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from kgrag.data import load_metaqa, parse_question_line, qtype_to_relations, sample_by_qtype
from kgrag.evaluate import evaluate_method, prf, score_pool
from kgrag.features import PlattCalibrator, expected_calibration_error
from kgrag.kg import KnowledgeGraph
from kgrag.pipeline import HybridKGQA, search_dispatch
from kgrag.semantic import (CorruptedLexicalGuide, JointPrior, LocalSemanticGuide,
                            estimate_transition_prior)


# ---------------------------------------------------------------------------
# 数据与先验
# ---------------------------------------------------------------------------
def load_ntm(data_dir: str, hop: int, limit: int, seed: int = 0):
    qt_path = os.path.join(data_dir, f"{hop}-hop", "qa_test_qtype.txt")
    qtypes = [l.strip() for l in open(qt_path, encoding="utf-8")] if os.path.exists(qt_path) else []
    path = os.path.join(data_dir, f"{hop}-hop", "ntm", "qa_test.txt")
    items = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            it = parse_question_line(line, i, hop, qtypes[i] if i < len(qtypes) else "")
            if it is not None:
                items.append(it)
    return sample_by_qtype(items, limit, seed=seed)


def build_prior(kg, data_dir: str, n_per_hop: int = 250):
    train2 = load_metaqa(data_dir, 2, "train", limit=n_per_hop, seed=1)
    train3 = load_metaqa(data_dir, 3, "train", limit=n_per_hop, seed=2)
    seqs = [s for it in train2 + train3 if (s := qtype_to_relations(it.qtype, it.hop))]
    trans = estimate_transition_prior(kg, seqs, alpha=1.0, weight=0.30, pos_weight=0.35)
    return trans, seqs


def build_sets(data_dir: str, n_main: int):
    return {
        "vanilla_2hop": sample_by_qtype(load_metaqa(data_dir, 2, "test"), n_main, seed=0),
        "vanilla_3hop": sample_by_qtype(load_metaqa(data_dir, 3, "test"), n_main, seed=0),
        "ntm_2hop": load_ntm(data_dir, 2, n_main, seed=0),
        "ntm_3hop": load_ntm(data_dir, 3, n_main, seed=0),
    }


def build_dev(data_dir: str, n_per_hop: int = 25):
    return (sample_by_qtype(load_metaqa(data_dir, 2, "dev"), n_per_hop, seed=11)
            + sample_by_qtype(load_metaqa(data_dir, 3, "dev"), n_per_hop, seed=12))


def fit_qa(kg, guide, train_items, method="hybrid", budget=120, use_contrastive=True,
           use_type=True, tau_grid=None):
    """在少量训练（dev）问题上拟合校准器并选择拒答阈值."""
    qa = HybridKGQA(kg, guide, lam=0.5, tau=0.5, use_contrastive=use_contrastive)
    qa.fit(train_items, method=method, budget=budget)
    # 阈值调优：以 dev F1 为目标（与 evaluate 相同的选择规则）
    best_tau, best_f1 = 0.5, -1.0
    grid = tau_grid if tau_grid is not None else np.round(np.linspace(0.05, 0.95, 19), 2)
    cache = []
    for it in train_items:
        kg.clear_cache()
        e0 = kg.entity_id(it.topic)
        gold = it.gold_ids(kg.ent2id)
        if e0 is None or not gold:
            continue
        S = guide.prior(it.text, it.topic, it.hop)
        exp = guide.expected_answer_type(it.question) if use_type else "any"
        cands, _ = search_dispatch(kg, e0, S, method, budget=budget, expected_type=exp,
                                   rng=random.Random(it.qid))
        if not cands:
            continue
        final, probs, _ = score_pool(kg, cands, S, exp, qa.calibrator,
                                     use_contrastive, 0.5, getattr(guide, "trans", None))
        cache.append((e0, cands, final, set(it.answers)))
    for tau in grid:
        f1s = []
        for e0, cands, final, gold in cache:
            order = np.argsort(-final)
            sel = [int(order[0])] if len(order) and final[int(order[0])] >= tau else []
            pred = set()
            for i in sel:
                pred |= {kg.entities[e] for e in kg.endpoints(e0, cands[i].relseq, 4096)}
            f1s.append(prf(pred, gold)[2])
        m = float(np.mean(f1s)) if f1s else 0.0
        if m > best_f1:
            best_f1, best_tau = m, float(tau)
    qa.tau = best_tau
    return qa, best_tau


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


# ---------------------------------------------------------------------------
# E1 主结果
# ---------------------------------------------------------------------------
def exp_main(kg, guide, sets, dev, out, methods=("greedy", "beam", "astar", "mcts", "ga", "hybrid"),
             budget=120):
    res = {}
    for m in methods:
        t0 = time.time()
        qa, tau = fit_qa(kg, guide, dev, method=m, budget=budget)
        res[m] = {"tau": tau, "sets": {}}
        for name, items in sets.items():
            r = evaluate_method(kg, items, m, budget=budget, calibrator=qa.calibrator, tau=tau,
                                lam=0.5, use_contrastive=True, guide=guide)
            res[m]["sets"][name] = r
        print(f"[E1] {m:7s} tau={tau:.2f} " + " | ".join(
            f"{n}: F1={res[m]['sets'][n]['f1']:.3f} P1={res[m]['sets'][n]['pattern1']:.3f} R@K={res[m]['sets'][n]['recall_k']:.3f} exp={res[m]['sets'][n]['avg_expansions']:.0f}"
            for n in sets), f"({time.time()-t0:.1f}s)")
        json.dump(_jsonable(res), open(os.path.join(out, "e1_main.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return res


# ---------------------------------------------------------------------------
# E2 预算研究
# ---------------------------------------------------------------------------
def exp_budget(kg, guide, sets, dev, out, budgets=(40, 80, 160, 320),
               methods=("greedy", "astar", "mcts", "ga", "hybrid"), n_ntm=200, data_dir=None):
    res = {}
    ntm = {"ntm_2hop": load_ntm(data_dir, 2, n_ntm, seed=0),
           "ntm_3hop": load_ntm(data_dir, 3, n_ntm, seed=0)}
    # 校准器与阈值固定在预算 120 上拟合，仅改变测试时的搜索预算，避免校准噪声干扰曲线
    fitted = {m: fit_qa(kg, guide, dev, method=m, budget=120) for m in methods}
    for b in budgets:
        res[str(b)] = {}
        for m in methods:
            qa, tau = fitted[m]
            row = {}
            for name, items in ntm.items():
                r = evaluate_method(kg, items, m, budget=b, calibrator=qa.calibrator, tau=tau,
                                    lam=0.5, use_contrastive=True, guide=guide)
                row[name] = {k: r[k] for k in ("f1", "pattern1", "recall_k", "avg_expansions", "coverage")}
            res[str(b)][m] = row
            print(f"[E2] budget={b:3d} {m:7s} " + " | ".join(
                f"{n}: F1={row[n]['f1']:.3f} R@K={row[n]['recall_k']:.3f}" for n in ntm))
        json.dump(_jsonable(res), open(os.path.join(out, "e2_budget.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return res


# ---------------------------------------------------------------------------
# E3 消融实验
# ---------------------------------------------------------------------------
def exp_ablation(kg, guide, lex_guide, sets, dev, out, budget=120):
    ntm = {"ntm_2hop": sets["ntm_2hop"], "ntm_3hop": sets["ntm_3hop"]}
    configs = {
        "full": dict(method="hybrid", guide=guide, use_contrastive=True, use_type=True, top1_only=True),
        "w/o A*": dict(method="hybrid_no_astar", guide=guide, use_contrastive=True, use_type=True, top1_only=True),
        "w/o MCTS": dict(method="hybrid_no_mcts", guide=guide, use_contrastive=True, use_type=True, top1_only=True),
        "w/o GA": dict(method="hybrid_no_ga", guide=guide, use_contrastive=True, use_type=True, top1_only=True),
        "w/o 对比重排": dict(method="hybrid", guide=guide, use_contrastive=False, use_type=True, top1_only=True),
        "w/o 校准": dict(method="hybrid", guide=guide, use_contrastive=True, use_type=True, top1_only=True, no_calib=True),
        "w/o 类型先验": dict(method="hybrid", guide=guide, use_contrastive=True, use_type=False, top1_only=True),
        "w/o 结构先验": dict(method="hybrid", guide=lex_guide, use_contrastive=True, use_type=True, top1_only=True),
        "多模式并集选择": dict(method="hybrid", guide=guide, use_contrastive=True, use_type=True, top1_only=False),
    }
    res = {}
    for cname, cfg in configs.items():
        g = cfg["guide"]
        if cfg.get("no_calib"):
            qa = None
            tau = 0.5
        else:
            qa, tau = fit_qa(kg, g, dev, method=cfg["method"], budget=budget,
                             use_contrastive=cfg["use_contrastive"], use_type=cfg["use_type"])
        row = {"tau": tau, "sets": {}}
        for name, items in ntm.items():
            r = evaluate_method(kg, items, cfg["method"], budget=budget,
                                calibrator=(qa.calibrator if qa is not None else None), tau=tau,
                                lam=0.5, use_contrastive=cfg["use_contrastive"], guide=g,
                                use_type=cfg["use_type"], top1_only=cfg["top1_only"])
            row["sets"][name] = r
        res[cname] = row
        print(f"[E3] {cname:14s} " + " | ".join(
            f"{n}: F1={row['sets'][n]['f1']:.3f} P1={row['sets'][n]['pattern1']:.3f} R@K={row['sets'][n]['recall_k']:.3f} cov={row['sets'][n]['coverage']:.2f}"
            for n in ntm))
        json.dump(_jsonable(res), open(os.path.join(out, "e3_ablation.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return res


# ---------------------------------------------------------------------------
# E4 校准与拒答
# ---------------------------------------------------------------------------
def risk_coverage(kg, guide, items, qa, method="hybrid", budget=120, taus=None):
    """一次搜索、多阈值评估风险-覆盖率曲线."""
    taus = taus if taus is not None else np.round(np.linspace(0.05, 0.99, 20), 2)
    cache = []
    for it in items:
        kg.clear_cache()
        e0 = kg.entity_id(it.topic)
        gold = it.gold_ids(kg.ent2id)
        if e0 is None or not gold:
            continue
        S = guide.prior(it.text, it.topic, it.hop)
        exp = guide.expected_answer_type(it.question)
        cands, _ = search_dispatch(kg, e0, S, method, budget=budget, expected_type=exp,
                                   rng=random.Random(it.qid))
        if not cands:
            cache.append((e0, cands, np.zeros(0), set(it.answers)))
            continue
        final, probs, _ = score_pool(kg, cands, S, exp, qa.calibrator, True, 0.5, getattr(guide, "trans", None))
        cache.append((e0, cands, final, set(it.answers)))
    curve = []
    for tau in taus:
        f1s, answered, wrong = [], 0, 0
        for e0, cands, final, gold in cache:
            if len(final) == 0:
                f1s.append(0.0)
                continue
            order = np.argsort(-final)
            sel = [int(order[0])] if len(order) and final[int(order[0])] >= tau else []
            pred = set()
            for i in sel:
                pred |= {kg.entities[e] for e in kg.endpoints(e0, cands[i].relseq, 4096)}
            f1 = prf(pred, gold)[2]
            f1s.append(f1)
            if sel:
                answered += 1
                if f1 == 0.0:
                    wrong += 1
        curve.append({"tau": float(tau), "coverage": answered / max(len(cache), 1),
                      "error_among_answered": wrong / max(answered, 1), "f1": float(np.mean(f1s))})
    return curve


def exp_calibration(kg, guide, sets, dev, out, data_dir, budget=120):
    ntm = {"ntm_2hop": sets["ntm_2hop"], "ntm_3hop": sets["ntm_3hop"]}
    res = {"sizes": {}, "ece": {}, "risk_coverage": {}}

    # 1) 小样本规模研究：不同校准集大小
    for n in (20, 50, 100, 200):
        dev_n = sample_by_qtype(load_metaqa(data_dir, 2, "dev"), n // 2, seed=101) + \
                sample_by_qtype(load_metaqa(data_dir, 3, "dev"), n // 2, seed=102)
        qa, tau = fit_qa(kg, guide, dev_n, method="hybrid", budget=budget)
        res["sizes"][str(n)] = {"tau": tau, "sets": {}}
        for name, items in ntm.items():
            r = evaluate_method(kg, items, "hybrid", budget=budget, calibrator=qa.calibrator,
                                tau=tau, lam=0.5, use_contrastive=True, guide=guide, collect=True)
            y = np.array([p["y"] for p in r["probs"]])
            p = np.array([p["prob"] for p in r["probs"]])
            res["sizes"][str(n)]["sets"][name] = {
                "f1": r["f1"], "hits1": r["hits1"], "pattern1": r["pattern1"],
                "coverage": r["coverage"], "error_among_answered": r["error_among_answered"],
                "ece": expected_calibration_error(y, p),
                "n_candidates": int(len(y)), "pos_rate": float(y.mean())}
        print(f"[E4] calib_n={n:3d} " + " | ".join(
            f"{name}: F1={res['sizes'][str(n)]['sets'][name]['f1']:.3f} ECE={res['sizes'][str(n)]['sets'][name]['ece']:.3f} cov={res['sizes'][str(n)]['sets'][name]['coverage']:.2f}"
            for name in ntm))
        json.dump(_jsonable(res), open(os.path.join(out, "e4_calibration.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 2) 校准前后 ECE 对比（校准器 = dev50）
    qa, tau = fit_qa(kg, guide, dev, method="hybrid", budget=budget)
    for name, items in ntm.items():
        r_cal = evaluate_method(kg, items, "hybrid", budget=budget, calibrator=qa.calibrator, tau=tau,
                                lam=0.5, use_contrastive=True, guide=guide, collect=True)
        r_raw = evaluate_method(kg, items, "hybrid", budget=budget, calibrator=None, tau=0.5,
                                lam=0.0, use_contrastive=False, guide=guide, collect=True)
        y = np.array([p["y"] for p in r_cal["probs"]])
        p_cal = np.array([p["prob"] for p in r_cal["probs"]])
        p_raw = np.array([p["prob"] for p in r_raw["probs"]])
        res["ece"][name] = {
            "raw_ece": expected_calibration_error(y, p_raw),
            "calibrated_ece": expected_calibration_error(y, p_cal),
            "temperature": qa.calibrator.temperature,
            "raw_brier": float(np.mean((p_raw - y) ** 2)),
            "calibrated_brier": float(np.mean((p_cal - y) ** 2)),
        }
        print(f"[E4] {name} ECE raw={res['ece'][name]['raw_ece']:.3f} -> cal={res['ece'][name]['calibrated_ece']:.3f}")

    # 3) 风险-覆盖率曲线（NTM 2+3 合并）
    pooled = list(ntm["ntm_2hop"]) + list(ntm["ntm_3hop"])
    res["risk_coverage"]["hybrid"] = risk_coverage(kg, guide, pooled, qa, "hybrid", budget)
    qa_g, tau_g = fit_qa(kg, guide, dev, method="greedy", budget=budget)
    res["risk_coverage"]["greedy"] = risk_coverage(kg, guide, pooled, qa_g, "greedy", budget)
    json.dump(_jsonable(res), open(os.path.join(out, "e4_calibration.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return res


# ---------------------------------------------------------------------------
# E5 先验失效压力测试
# ---------------------------------------------------------------------------
def exp_stress(kg, guide, lex_guide, trans, dev, out, data_dir, budget=120, n_per_hop=200):
    items = load_ntm(data_dir, 2, n_per_hop, seed=0) + load_ntm(data_dir, 3, n_per_hop, seed=0)
    methods = ["greedy", "beam", "astar", "mcts", "hybrid"]
    fitted = {}
    for m in methods:
        qa, tau = fit_qa(kg, guide, dev, method=m, budget=budget)
        fitted[m] = (qa, tau)
    res = {}
    for p in (0.0, 0.25, 0.5, 0.75, 1.0):
        noisy = CorruptedLexicalGuide(lex_guide, p=p, seed=7)
        g = JointPrior(noisy, trans, pos_weight=0.8, trans_weight=0.8)
        res[str(p)] = {}
        for m in methods:
            qa, tau = fitted[m]
            r = evaluate_method(kg, items, m, budget=budget, calibrator=qa.calibrator, tau=tau,
                                lam=0.5, use_contrastive=True, guide=g)
            res[str(p)][m] = {k: r[k] for k in ("f1", "hits1", "pattern1", "recall_k", "coverage", "error_among_answered")}
        print(f"[E5] p={p:.2f} " + " | ".join(
            f"{m}: F1={res[str(p)][m]['f1']:.3f} R@K={res[str(p)][m]['recall_k']:.3f}" for m in methods))
        json.dump(_jsonable(res), open(os.path.join(out, "e5_stress.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return res


# ---------------------------------------------------------------------------
# E6 案例分析
# ---------------------------------------------------------------------------
def describe_candidate(kg, c, S, prob, final, margin, e0):
    rels = [kg.relations[r] for r in c.relseq]
    path = c.paths[0] if c.paths else ()
    triples = []
    for i, r in enumerate(rels):
        if i + 1 < len(path):
            triples.append(f"({kg.entities[path[i]]}, {r}, {kg.entities[path[i+1]]})")
    return {
        "relseq": rels,
        "prob": float(prob), "score": float(final), "margin": float(margin),
        "sources": [s for s in ("astar", "mcts", "ga") if c.extra.get(f"from_{s}", 0) > 0] or [c.source],
        "n_paths": len(c.paths),
        "n_endpoints": len(kg.endpoints(e0, c.relseq, 4096)),
        "example_path": [kg.entities[e] for e in path],
        "evidence": triples,
        "guide_probs": [float(S[j, c.relseq[j]]) for j in range(len(rels))],
    }


def exp_cases(kg, guide, lex_guide, trans, dev, out, data_dir, budget=120):
    qa, tau = fit_qa(kg, guide, dev, method="hybrid", budget=budget)
    items = load_ntm(data_dir, 3, 200, seed=3)
    cases = {"guide_error_recovered": None, "guide_failure_recovered": None, "failure": None}
    noisy = CorruptedLexicalGuide(lex_guide, p=1.0, seed=7)
    g_fail = JointPrior(noisy, trans, pos_weight=0.8, trans_weight=0.8)
    for it in items:
        kg.clear_cache()
        e0 = kg.entity_id(it.topic)
        gold = set(it.answers)
        if e0 is None or not gold:
            continue
        truth = qtype_to_relations(it.qtype, it.hop)
        truth_ids = tuple(kg.rel2id[r] for r in truth) if truth else None
        S_lex = lex_guide.prior(it.text, it.topic, it.hop)
        S = guide.prior(it.text, it.topic, it.hop)
        exp_t = guide.expected_answer_type(it.question)
        cands, expansions = search_dispatch(kg, e0, S, "hybrid", budget=budget,
                                            expected_type=exp_t, rng=random.Random(it.qid))
        final, probs, margins = score_pool(kg, cands, S, exp_t, qa.calibrator, True, 0.5, trans)
        order = np.argsort(-final)
        sel = [int(order[0])] if len(order) and final[int(order[0])] >= tau else []
        pred = set()
        for i in sel:
            pred |= {kg.entities[e] for e in kg.endpoints(e0, cands[i].relseq, 4096)}
        f1 = prf(pred, gold)[2]
        top_lex = tuple(int(x) for x in S_lex.argmax(axis=1))
        top_joint = tuple(int(x) for x in S.argmax(axis=1))

        def record(g, S_used, cands_used, final_used, probs_used, margins_used, pred_set, f1_val):
            return {
                "qid": it.qid, "question": it.question, "topic": it.topic,
                "gold": sorted(gold)[:30], "n_gold": len(gold),
                "truth_pattern": list(truth) if truth else None,
                "lexical_top1": [kg.relations[r] for r in top_lex],
                "joint_top1": [kg.relations[r] for r in top_joint],
                "predicted": sorted(pred_set)[:30], "n_pred": len(pred_set), "f1": f1_val,
                "tau": tau,
                "candidates": [describe_candidate(kg, cands_used[i], S_used, probs_used[i], final_used[i],
                                                  margins_used[i], e0) for i in np.argsort(-final_used)[:5]],
            }

        if (cases["guide_error_recovered"] is None and truth_ids is not None and top_lex != truth_ids
                and truth_ids in [c.relseq for c in cands] and f1 > 0.8):
            cases["guide_error_recovered"] = record(guide, S, cands, final, probs, margins, pred, f1)
        if cases["failure"] is None and f1 < 0.2:
            cases["failure"] = record(guide, S, cands, final, probs, margins, pred, f1)
        if cases["guide_failure_recovered"] is None:
            Sf = g_fail.prior(it.text, it.topic, it.hop)
            cf, _ = search_dispatch(kg, e0, Sf, "hybrid", budget=budget, expected_type=exp_t,
                                    rng=random.Random(it.qid))
            if cf:
                ff, pf, mf = score_pool(kg, cf, Sf, exp_t, qa.calibrator, True, 0.5, trans)
                of = np.argsort(-ff)
                self_ = [int(of[0])] if len(of) and ff[int(of[0])] >= tau else []
                predf = set()
                for i in self_:
                    predf |= {kg.entities[e] for e in kg.endpoints(e0, cf[i].relseq, 4096)}
                f1f = prf(predf, gold)[2]
                if f1f > 0.8 and truth_ids in [c.relseq for c in cf]:
                    cases["guide_failure_recovered"] = record(g_fail, Sf, cf, ff, pf, mf, predf, f1f)
        if all(v is not None for v in cases.values()):
            break
    json.dump(_jsonable(cases), open(os.path.join(out, "e6_cases.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("[E6] cases saved:", {k: (v["qid"] if v else None) for k, v in cases.items()})
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "MetaQA"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--n-main", type=int, default=500)
    ap.add_argument("--exp", default="all", help="all 或逗号分隔: main,budget,ablation,calibration,stress,cases")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    kg = KnowledgeGraph.from_kb_file(os.path.join(args.data, "kb.txt"))
    print("KG:", kg.stats())
    trans, seqs = build_prior(kg, args.data, n_per_hop=250)
    lex = LocalSemanticGuide(kg)
    guide = JointPrior(lex, trans, pos_weight=0.8, trans_weight=0.8)
    print("prior estimated from", len(seqs), "training questions")
    sets = build_sets(args.data, args.n_main)
    dev = build_dev(args.data, 25)
    print("sets:", {k: len(v) for k, v in sets.items()}, "dev:", len(dev))
    todo = ["main", "budget", "ablation", "calibration", "stress", "cases"] if args.exp == "all" else args.exp.split(",")
    meta = {"kg": kg.stats(), "n_main": args.n_main, "prior_questions": len(seqs),
            "joint_prior": {"pos_weight": 0.8, "trans_weight": 0.8},
            "budget": 120, "sets": {k: len(v) for k, v in sets.items()}, "dev": len(dev)}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if "main" in todo:
        exp_main(kg, guide, sets, dev, args.out)
    if "budget" in todo:
        exp_budget(kg, guide, sets, dev, args.out, data_dir=args.data)
    if "ablation" in todo:
        exp_ablation(kg, guide, lex, sets, dev, args.out)
    if "calibration" in todo:
        exp_calibration(kg, guide, sets, dev, args.out, args.data)
    if "stress" in todo:
        exp_stress(kg, guide, lex, trans, dev, args.out, args.data)
    if "cases" in todo:
        exp_cases(kg, guide, lex, trans, dev, args.out, args.data)
    print("done")


if __name__ == "__main__":
    main()
