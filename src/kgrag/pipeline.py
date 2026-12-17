"""端到端问答流水线：检索 -> 特征 -> 校准 -> 对比重排 -> 答案/拒答."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .astar import astar_search
from .baselines import beam_search, greedy_search
from .common import Candidate, SearchOutput, salience
from .contrastive import contrastive_rerank, select_answers
from .features import FEATURE_NAMES, PlattCalibrator, extract_features
from .ga import ga_optimize
from .hybrid import hybrid_search
from .mcts import mcts_search


@dataclass
class AnswerResult:
    qid: int
    question: str
    method: str
    hop: int
    expected_type: str
    answers: List[str] = field(default_factory=list)
    confidence: float = 0.0
    abstained: bool = True
    expansions: int = 0
    candidates: List[Dict] = field(default_factory=list)
    guide: Optional[np.ndarray] = None


def search_dispatch(kg, e0: int, S: np.ndarray, method: str, budget: int = 240,
                    expected_type: str = "any", rng: Optional[random.Random] = None,
                    **kwargs) -> Tuple[List[Candidate], int]:
    """按方法名分发到对应搜索器，返回 (候选列表, 搜索单元消耗)."""
    k = S.shape[0]
    if method == "greedy":
        out = greedy_search(kg, e0, S)
    elif method == "beam":
        out = beam_search(kg, e0, S, budget=budget, beam=kwargs.get("beam", 8))
    elif method == "astar":
        out = astar_search(kg, e0, S, budget=budget, beam=kwargs.get("beam", max(4, min(16, budget // max(k, 1)))),
                           top_k=kwargs.get("top_k", 8))
    elif method == "mcts":
        out = mcts_search(kg, e0, S, budget=budget, expected_type=expected_type, rng=rng,
                          top_k=kwargs.get("top_k", 8))
    elif method == "ga":
        pop = max(8, min(24, budget // 4))
        gens = max(1, budget // pop)
        out = ga_optimize(kg, e0, S, seeds=(), pop_size=pop, generations=gens,
                          expected_type=expected_type, rng=rng, top_k=kwargs.get("top_k", 8))
    elif method.startswith("hybrid"):
        flags = dict(use_astar=True, use_mcts=True, use_ga=True)
        for name in ("astar", "mcts", "ga"):
            if f"no_{name}" in method:
                flags[f"use_{name}"] = False
        out = hybrid_search(kg, e0, S, budget=budget, expected_type=expected_type, rng=rng,
                            top_k=kwargs.get("top_k", 16), **flags)
        return out.candidates, out.expansions
    else:
        raise ValueError(f"unknown method: {method}")
    return out.candidates, out.expansions


class HybridKGQA:
    """混合路径搜索问答系统.

    Parameters
    ----------
    kg : KnowledgeGraph
    guide : SemanticGuide
    calibrator : PlattCalibrator, optional
        在少量带标签问题上拟合的校准器；为 None 时使用未校准的启发式分数。
    lam : float
        对比式证据重排系数。
    tau : float
        拒答阈值：所有候选分数低于 tau 时拒绝作答。
    """

    def __init__(self, kg, guide, calibrator: Optional[PlattCalibrator] = None,
                 lam: float = 0.5, tau: float = 0.5, use_contrastive: bool = True):
        self.kg = kg
        self.guide = guide
        self.calibrator = calibrator
        self.lam = lam
        self.tau = tau
        self.use_contrastive = use_contrastive

    # ------------------------------------------------------------------ 工具
    def guide_matrix(self, question: str, topic: str, hop: int) -> np.ndarray:
        return self.guide.prior(question, topic, hop)

    def score_candidates(self, cands: Sequence[Candidate], S: np.ndarray,
                         expected_type: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回 (最终分数, 校准概率, 对比间隔)."""
        if not cands:
            return np.zeros(0), np.zeros(0), np.zeros(0)
        X = extract_features(self.kg, cands, S, expected_type, trans=getattr(self.guide, 'trans', None))
        if self.calibrator is not None:
            probs = self.calibrator.predict_proba(X)
        else:
            # 无校准器时的启发式分数（仅用于快速演示）
            sem = X[:, 0]
            cons = X[:, 5]
            tc = X[:, 4]
            probs = 1.0 / (1.0 + np.exp(-(4.0 * (0.6 * sem + 0.25 * cons + 0.15 * tc) - 2.6)))
        if self.use_contrastive:
            final, margins = contrastive_rerank(cands, probs, lam=self.lam)
        else:
            final, margins = probs.copy(), np.zeros_like(probs)
        return final, probs, margins

    # ------------------------------------------------------------------ 推理
    def answer(self, item, method: str = "hybrid", budget: int = 240,
               seed: int = 0, top_show: int = 5) -> AnswerResult:
        kg = self.kg
        kg.clear_cache()
        e0 = kg.entity_id(item.topic)
        S = self.guide_matrix(item.text, item.topic, item.hop)
        expected = self.guide.expected_answer_type(item.question)
        if e0 is None:
            return AnswerResult(qid=item.qid, question=item.text, method=method, hop=item.hop,
                                expected_type=expected, abstained=True)
        cands, expansions = search_dispatch(kg, e0, S, method, budget=budget,
                                            expected_type=expected,
                                            rng=random.Random(seed + item.qid))
        final, probs, margins = self.score_candidates(cands, S, expected)
        # 默认选择置信度最高的路径模式；若其分数低于拒答阈值则拒绝作答
        order0 = np.argsort(-final)
        if len(order0) and final[int(order0[0])] >= self.tau:
            selected, abstained = [int(order0[0])], False
        else:
            selected, abstained = [], True

        # 答案集合：被选中的路径模式在 KG 上精确枚举得到的终点并集
        ans_ids = set()
        for i in selected:
            ans_ids |= kg.endpoints(e0, cands[i].relseq, max_paths=4096)
        # 排序：按支撑路径数与显著度
        ans_sorted = sorted(ans_ids, key=lambda e: (-sum(1 for i in selected if e in cands[i].endpoints()),
                                                     -salience(kg, e)))
        answers = [kg.entities[e] for e in ans_sorted]
        # 置信度输出为校准概率（而非叠加对比间隔后的重排分）
        conf = float(probs[int(order0[0])]) if len(order0) else 0.0

        order = list(np.argsort(-final))[:top_show] if len(final) else []
        cand_dicts = []
        for i in order:
            c = cands[i]
            cand_dicts.append({
                "relseq": [kg.relations[r] for r in c.relseq],
                "prob": float(probs[i]),
                "score": float(final[i]),
                "margin": float(margins[i]),
                "sources": [s for s in ("astar", "mcts", "ga") if c.extra.get(f"from_{s}", 0) > 0] or [c.source],
                "n_paths": len(c.paths),
                "n_endpoints": len(c.endpoints()),
                "example_path": [kg.entities[e] for e in c.paths[0]] if c.paths else [],
            })
        return AnswerResult(qid=item.qid, question=item.text, method=method, hop=item.hop,
                            expected_type=expected, answers=answers, confidence=conf,
                            abstained=abstained, expansions=expansions,
                            candidates=cand_dicts, guide=S)

    # ------------------------------------------------------------- 小样本拟合
    def fit(self, items: Sequence, method: str = "hybrid", budget: int = 240,
            use_contrastive: Optional[bool] = None, fit_temperature: bool = True) -> "HybridKGQA":
        """在少量带标签问题上拟合校准器（特征 -> 正确概率）."""
        Xs, ys = [], []
        old = self.use_contrastive
        if use_contrastive is not None:
            self.use_contrastive = use_contrastive
        for it in items:
            e0 = self.kg.entity_id(it.topic)
            gold = it.gold_ids(self.kg.ent2id)
            if e0 is None or not gold:
                continue
            S = self.guide_matrix(it.text, it.topic, it.hop)
            expected = self.guide.expected_answer_type(it.question)
            cands, _ = search_dispatch(self.kg, e0, S, method, budget=budget,
                                       expected_type=expected, rng=random.Random(it.qid))
            if not cands:
                continue
            X = extract_features(self.kg, cands, S, expected, trans=getattr(self.guide, 'trans', None))
            y = np.array([1.0 if (c.endpoints() & gold) else 0.0 for c in cands])
            Xs.append(X)
            ys.append(y)
        self.use_contrastive = old
        if not Xs:
            return self
        X = np.vstack(Xs)
        y = np.concatenate(ys)
        self.calibrator = PlattCalibrator(l2=1.0).fit(X, y)
        if fit_temperature:
            self.calibrator.fit_temperature(X, y)
        return self

    def tune_threshold(self, items: Sequence, method: str = "hybrid", budget: int = 240,
                       grid: Optional[Sequence[float]] = None) -> float:
        """在少量带标签问题上网格搜索使答案 F1 最大的拒答阈值."""
        grid = grid if grid is not None else np.linspace(0.05, 0.95, 37)
        best_tau, best_f1 = self.tau, -1.0
        for tau in grid:
            old = self.tau
            self.tau = float(tau)
            f1s = []
            for it in items:
                res = self.answer(it, method=method, budget=budget)
                gold = set(it.answers)
                pred = set(res.answers)
                if not pred:
                    f1s.append(0.0)
                    continue
                tp = len(pred & gold)
                prec = tp / len(pred)
                rec = tp / len(gold)
                f1s.append(2 * prec * rec / (prec + rec) if tp else 0.0)
            self.tau = old
            m = float(np.mean(f1s)) if f1s else 0.0
            if m > best_f1:
                best_f1, best_tau = m, float(tau)
        self.tau = best_tau
        return best_tau

    def evidence(self, candidate: Dict) -> List[str]:
        """把候选的示例路径转成三元组证据字符串."""
        path = candidate.get("example_path", [])
        rels = candidate.get("relseq", [])
        out = []
        for i, r in enumerate(rels):
            if i + 1 >= len(path):
                break
            h, t = path[i], path[i + 1]
            out.append(f"({h}, {r}, {t})")
        return out
