"""评测指标与实验循环."""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence

import numpy as np

from .common import Candidate
from .contrastive import contrastive_rerank, select_answers
from .features import extract_features
from .pipeline import search_dispatch


def prf(pred: set, gold: set):
    if not pred:
        return 0.0, 0.0, 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0, 0.0, 0.0
    p = tp / len(pred)
    r = tp / len(gold)
    return p, r, 2 * p * r / (p + r)


def heuristic_probs(X: np.ndarray) -> np.ndarray:
    """未校准的启发式分数（仅用语义先验、共识与类型相容度），用于消融对照."""
    return 1.0 / (1.0 + np.exp(-(4.0 * (0.6 * X[:, 0] + 0.25 * X[:, 5] + 0.15 * X[:, 4]) - 2.6)))


def score_pool(kg, cands: Sequence[Candidate], S: np.ndarray, expected_type: str,
               calibrator=None, use_contrastive: bool = True, lam: float = 0.5,
               trans: Optional[Dict] = None):
    """返回 (最终分数, 校准概率, 对比间隔)."""
    X = extract_features(kg, cands, S, expected_type, trans=trans)
    probs = calibrator.predict_proba(X) if calibrator is not None else heuristic_probs(X)
    if use_contrastive:
        final, margins = contrastive_rerank(cands, probs, lam=lam)
    else:
        final, margins = probs.copy(), np.zeros_like(probs)
    return final, probs, margins


def evaluate_method(kg, qa_items, method: str, budget: int = 120,
                    calibrator=None, tau: float = 0.5, lam: float = 0.5,
                    use_contrastive: bool = True, collect: bool = False,
                    guide=None, seed: int = 0, use_type: bool = True,
                    top1_only: bool = True) -> Dict:
    """在给定问题集合上评测一种方法.

    指标：Hits@1（答案级）、F1（答案集合）、Pattern@1（路径模式级）、Recall@K
    （候选池是否包含正确模式）、平均搜索单元消耗、覆盖率、已回答错误率。
    """
    n = 0
    hits1 = 0.0
    f1s: List[float] = []
    pat1 = 0.0
    recall_k = 0.0
    exp_sum = 0.0
    answered = 0
    wrong_answered = 0
    prob_records: List[Dict] = []
    per_item: List[Dict] = []
    trans = getattr(guide, "trans", None)
    for it in qa_items:
        kg.clear_cache()
        e0 = kg.entity_id(it.topic)
        gold = it.gold_ids(kg.ent2id)
        if e0 is None or not gold:
            continue
        S = guide.prior(it.text, it.topic, it.hop)
        expected = guide.expected_answer_type(it.question) if use_type else "any"
        cands, expansions = search_dispatch(kg, e0, S, method, budget=budget,
                                            expected_type=expected,
                                            rng=random.Random(seed + it.qid))
        n += 1
        exp_sum += expansions
        if not cands:
            f1s.append(0.0)
            per_item.append({"qid": it.qid, "f1": 0.0, "hits1": 0, "pattern1": 0, "recall": 0})
            continue
        final, probs, margins = score_pool(kg, cands, S, expected, calibrator,
                                           use_contrastive, lam, trans)
        order = np.argsort(-final)
        correct_flags = [bool(c.endpoints() & gold) for c in cands]
        pat1 += 1.0 if correct_flags[int(order[0])] else 0.0
        recall_k += 1.0 if any(correct_flags) else 0.0
        if collect:
            for j, c in enumerate(cands):
                prob_records.append({"prob": float(probs[j]), "final": float(final[j]),
                                     "y": 1.0 if correct_flags[j] else 0.0,
                                     "relseq": tuple(c.relseq), "qid": it.qid})
        # 答案集合
        if top1_only:
            selected = [int(order[0])] if final[int(order[0])] >= tau else []
            abstained = not selected
        else:
            selected, abstained = select_answers(cands, final, tau=tau)
        pred_ids = set()
        for i in selected:
            pred_ids |= kg.endpoints(e0, cands[i].relseq, max_paths=2048)
        pred = {kg.entities[e] for e in pred_ids}
        p, r, f1 = prf(pred, set(it.answers))
        f1s.append(f1)
        top_ans = {kg.entities[e] for e in cands[int(order[0])].endpoints()}
        h1 = 1.0 if (top_ans & set(it.answers)) else 0.0
        hits1 += h1
        if not abstained:
            answered += 1
            if f1 == 0.0:
                wrong_answered += 1
        if collect:
            per_item.append({"qid": it.qid, "f1": f1, "hits1": h1,
                             "pattern1": 1.0 if correct_flags[int(order[0])] else 0.0,
                             "recall": 1.0 if any(correct_flags) else 0.0,
                             "abstained": abstained,
                             "confidence": float(final.max()), "expansions": expansions})
    res = {
        "method": method, "budget": budget, "n": n,
        "hits1": hits1 / max(n, 1),
        "f1": float(np.mean(f1s)) if f1s else 0.0,
        "pattern1": pat1 / max(n, 1),
        "recall_k": recall_k / max(n, 1),
        "avg_expansions": exp_sum / max(n, 1),
        "coverage": answered / max(n, 1),
        "error_among_answered": wrong_answered / max(answered, 1),
    }
    if collect:
        res["probs"] = prob_records
        res["items"] = per_item
    return res
