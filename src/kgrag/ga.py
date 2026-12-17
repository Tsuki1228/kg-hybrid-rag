"""遗传算法路径优化.

个体编码
--------
一个个体是一条完整路径 ``(relseq, path)``，其中 ``relseq`` 为长度 k 的关系序列，
``path`` 为从主题实体出发、按该关系序列实现的实体路径。

适应度
------
``fit = mean_j S[j][r_j] + w_type * type_compat + w_sal * salience + w_cons * consensus``

遗传算子
--------
* 初始化：A*/MCTS 候选路径 + 按语义先验采样的随机路径；
* 交叉：若两父代在某一深度共享实体，则在该实体处拼接前缀与后缀；否则在关系
  序列层做单点交叉，并通过 ``kg.realize`` 修复（重新实现为合法实体路径）；
* 变异：随机选择一跳，以一定概率从语义先验的前 3 个关系中重采样，否则均匀采样，
  再修复为合法路径；
* 选择：三元锦标赛 + 2 个精英保留。
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .common import Candidate, Path, RelSeq, SearchOutput, salience, type_compat


class _Ind:
    __slots__ = ("relseq", "path", "fit")

    def __init__(self, relseq: RelSeq, path: Path, fit: float = 0.0):
        self.relseq = relseq
        self.path = path
        self.fit = fit


def _fitness(kg, relseq: RelSeq, path: Path, S: np.ndarray, expected_type: str,
             consensus: set) -> float:
    k = len(relseq)
    sem = float(np.mean([S[j, relseq[j]] for j in range(k)]))
    tc = type_compat(kg, path[-1], expected_type)
    sal = salience(kg, path[-1])
    cons = 1.0 if relseq in consensus else 0.0
    return sem + 0.15 * tc + 0.05 * sal + 0.03 * cons


def _pick_path(kg, e0: int, relseq: RelSeq, S: np.ndarray, expected_type: str,
               rng: random.Random, max_paths: int = 32) -> Optional[Path]:
    paths = kg.realize(e0, relseq, max_paths=max_paths)
    if not paths:
        return None
    if len(paths) == 1 or rng.random() < 0.5:
        # 以一半概率选显著度/类型相容度最高的路径，另一半随机
        best = max(paths, key=lambda p: (type_compat(kg, p[-1], expected_type),
                                          salience(kg, p[-1])))
        return best
    return rng.choice(paths)


def _sample_relseq(S: np.ndarray, rng: random.Random, temperature: float = 0.7) -> RelSeq:
    k = S.shape[0]
    out = []
    for j in range(k):
        row = np.power(S[j] + 1e-9, 1.0 / temperature)
        row = row / row.sum()
        u = rng.random()
        c = 0.0
        r = len(row) - 1
        for i, p in enumerate(row):
            c += p
            if u <= c:
                r = i
                break
        out.append(r)
    return tuple(out)


def ga_optimize(kg, e0: int, S: np.ndarray, seeds: Sequence[Candidate] = (),
                pop_size: int = 24, generations: int = 8, top_k: int = 8,
                expected_type: str = "any", rng: Optional[random.Random] = None,
                p_crossover: float = 0.7, p_mutation: float = 0.35,
                seed_ratio: float = 0.5, **_) -> SearchOutput:
    k, R = S.shape
    rng = rng or random.Random(0)
    consensus = {c.relseq for c in seeds}
    evals = 0

    def evaluate(ind: _Ind) -> _Ind:
        nonlocal evals
        ind.fit = _fitness(kg, ind.relseq, ind.path, S, expected_type, consensus)
        evals += 1
        return ind

    # ---------------- 初始化 ----------------
    pop: List[_Ind] = []
    seen = set()
    seed_paths: List[Tuple[RelSeq, Path]] = []
    for c in seeds:
        for p in c.paths:
            seed_paths.append((c.relseq, p))
    rng.shuffle(seed_paths)
    for rs, p in seed_paths:
        if (rs, p) in seen:
            continue
        seen.add((rs, p))
        pop.append(evaluate(_Ind(rs, p)))
        if len(pop) >= max(2, int(pop_size * seed_ratio)):
            break
    tries = 0
    while len(pop) < pop_size and tries < 40 * pop_size:
        tries += 1
        rs = _sample_relseq(S, rng)
        p = _pick_path(kg, e0, rs, S, expected_type, rng)
        if p is None or (rs, p) in seen:
            continue
        seen.add((rs, p))
        pop.append(evaluate(_Ind(rs, p)))
    if not pop:
        return SearchOutput(candidates=[], expansions=0, name="ga")

    def tournament() -> _Ind:
        cands = rng.sample(pop, min(3, len(pop)))
        return max(cands, key=lambda x: x.fit)

    def make_child(a: _Ind, b: _Ind) -> _Ind:
        # 1) 共享实体拼接
        if rng.random() < p_crossover and len(a.path) == len(b.path):
            common = [d for d in range(1, k) if a.path[d] == b.path[d]]
            if common:
                d = rng.choice(common)
                path = a.path[: d + 1] + b.path[d + 1:]
                rs = a.relseq[:d] + b.relseq[d:]
                return evaluate(_Ind(rs, path))
            # 2) 关系序列单点交叉 + 修复
            d = rng.randint(1, k - 1)
            rs = a.relseq[:d] + b.relseq[d:]
            p = _pick_path(kg, e0, rs, S, expected_type, rng)
            if p is not None:
                return evaluate(_Ind(rs, p))
        # 3) 变异（或直接复制父代）
        rs = list(a.relseq)
        if rng.random() < p_mutation:
            j = rng.randrange(k)
            row = S[j]
            top = list(np.argsort(-row)[:3])
            if rng.random() < 0.7 and row[top[0]] > 0:
                w = np.array([row[t] + 1e-9 for t in top])
                w = w / w.sum()
                r = int(rng.choices(top, weights=w, k=1)[0])
            else:
                r = rng.randrange(R)
            rs[j] = r
        rs_t = tuple(rs)
        p = _pick_path(kg, e0, rs_t, S, expected_type, rng)
        if p is None:
            return _Ind(a.relseq, a.path, a.fit)
        return evaluate(_Ind(rs_t, p))

    # ---------------- 迭代 ----------------
    for _ in range(generations):
        pop.sort(key=lambda x: -x.fit)
        new_pop: List[_Ind] = pop[:2]  # 精英保留
        while len(new_pop) < pop_size:
            a = tournament()
            b = tournament()
            child = make_child(a, b)
            new_pop.append(child)
        pop = new_pop

    # ---------------- 汇总 ----------------
    pop.sort(key=lambda x: -x.fit)
    bucket: Dict[RelSeq, Candidate] = {}
    for ind in pop:
        c = bucket.get(ind.relseq)
        if c is None:
            c = Candidate(relseq=ind.relseq, paths=[], source="ga", score=ind.fit,
                          extra={"ga_fitness": ind.fit, "ga_count": 0.0})
            bucket[ind.relseq] = c
        if ind.path not in c.paths and len(c.paths) < 64:
            c.paths.append(ind.path)
        c.extra["ga_count"] += 1.0
        c.score = max(c.score, ind.fit)
        c.extra["ga_fitness"] = max(c.extra["ga_fitness"], ind.fit)
    cands = sorted(bucket.values(), key=lambda c: -c.score)[:top_k]
    return SearchOutput(candidates=cands, expansions=evals, name="ga")
