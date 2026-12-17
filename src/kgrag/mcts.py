"""语义引导的蒙特卡洛树搜索（MCTS）.

* 树节点为 ``(深度, 实体, 关系序列前缀)``；
* 先验概率由语义引导给出，并按该关系下的邻居数量均分：
  ``P(a=(r,t) | s) = S[d][r] / |{t' : (r,t') in Actions(s)}|``；
* 选择阶段使用 PUCT：``a* = argmax Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1+N(s,a))``；
* 模拟阶段按语义先验采样关系、在对应邻居中均匀采样实体直至第 k 跳；
* 回报 ``R = mean_j S[j][r_j] + w_type * type_compat + w_sal * salience``，
  不依赖任何标准答案，因此推理阶段完全可用。
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from .common import Candidate, Path, RelSeq, SearchOutput, salience, type_compat


class _Node:
    __slots__ = ("N", "W", "children", "depth", "ent", "relseq", "path", "prior")

    def __init__(self, depth: int, ent: int, relseq: RelSeq, path: Path, prior: float = 1.0):
        self.N = 0
        self.W = 0.0
        self.children: Dict[Tuple[int, int], "_Node"] = {}
        self.depth = depth
        self.ent = ent
        self.relseq = relseq
        self.path = path
        self.prior = prior

    def q(self) -> float:
        return self.W / self.N if self.N else 0.0


def _neighbors_by_rel(kg, ent: int) -> Dict[int, List[int]]:
    nbrs: Dict[int, List[int]] = {}
    for r, t in kg.out_edges[ent]:
        nbrs.setdefault(r, []).append(t)
    for r, h in kg.in_edges[ent]:
        nbrs.setdefault(r, []).append(h)
    return nbrs


def mcts_search(kg, e0: int, S: np.ndarray, budget: int = 60, c_puct: float = 1.2,
                top_k: int = 8, expected_type: str = "any", rng: Optional[random.Random] = None,
                prior_power: float = 0.9, **_) -> SearchOutput:
    k, R = S.shape
    rng = rng or random.Random(0)
    # 平滑先验，避免过度尖锐
    P = np.power(S + 1e-9, prior_power)
    P = P / P.sum(axis=1, keepdims=True)
    P_cdf = np.cumsum(P, axis=1)

    def sample_rel(depth: int) -> int:
        u = rng.random()
        row = P_cdf[depth]
        for r in range(R):
            if u <= row[r]:
                return r
        return R - 1

    root = _Node(0, e0, (), (e0,))
    terminals: List[Tuple[RelSeq, Path, float]] = []
    expansions = 0
    nbr_cache: Dict[int, Dict[int, List[int]]] = {}

    def get_nbrs(ent: int):
        d = nbr_cache.get(ent)
        if d is None:
            d = _neighbors_by_rel(kg, ent)
            nbr_cache[ent] = d
        return d

    for _ in range(budget):
        node = root
        trail = [root]
        # ---------------- 选择 ----------------
        while node.depth < k and node.children:
            best, best_val = None, -1e18
            sq = math.sqrt(node.N + 1e-9)
            for child in node.children.values():
                val = child.q() + c_puct * child.prior * sq / (1 + child.N)
                if val > best_val:
                    best_val, best = val, child
            node = best
            trail.append(node)
        # ---------------- 扩展 ----------------
        if node.depth < k and not node.children:
            nbrs = get_nbrs(node.ent)
            total_w = sum(P[node.depth][r] for r in nbrs)
            for r, targets in nbrs.items():
                share = ((P[node.depth][r] / total_w) / len(targets)) if total_w > 0 else 1.0 / len(targets)
                for t in targets:
                    if t in node.path:
                        continue
                    node.children[(r, t)] = _Node(node.depth + 1, t, node.relseq + (r,),
                                                  node.path + (t,), prior=share)
            expansions += 1
            if not node.children:
                for nd in trail:
                    nd.N += 1
                continue
            node = max(node.children.values(), key=lambda c: c.prior)
            trail.append(node)
        # ---------------- 模拟 ----------------
        depth, ent, relseq, path = node.depth, node.ent, node.relseq, node.path
        ok = True
        tries = 0
        while depth < k:
            tries += 1
            if tries > 5 * k:
                ok = False
                break
            r = sample_rel(depth)
            targets = [t for t in get_nbrs(ent).get(r, []) if t not in path]
            if not targets:
                continue
            t = rng.choice(targets)
            relseq = relseq + (r,)
            path = path + (t,)
            ent, depth = t, depth + 1
        if ok:
            sem = float(np.mean([S[j, relseq[j]] for j in range(k)]))
            reward = sem + 0.15 * type_compat(kg, path[-1], expected_type) + 0.05 * salience(kg, path[-1])
            terminals.append((relseq, path, reward))
        else:
            reward = 0.0
        # ---------------- 回传 ----------------
        for nd in trail:
            nd.N += 1
            nd.W += reward

    # 汇总模拟轨迹
    bucket: Dict[RelSeq, Candidate] = {}
    for rs, p, rew in terminals:
        c = bucket.get(rs)
        if c is None:
            c = Candidate(relseq=rs, paths=[], source="mcts", score=0.0,
                          extra={"mcts_visits": 0.0, "mcts_reward": 0.0})
            bucket[rs] = c
        if p not in c.paths and len(c.paths) < 64:
            c.paths.append(p)
        c.extra["mcts_visits"] += 1.0
        c.extra["mcts_reward"] += float(rew)
    cands = []
    for c in bucket.values():
        c.extra["mcts_reward"] = c.extra["mcts_reward"] / max(c.extra["mcts_visits"], 1.0)
        c.score = c.extra["mcts_visits"]
        cands.append(c)
    cands.sort(key=lambda c: -c.score)
    return SearchOutput(candidates=cands[:top_k], expansions=budget, name="mcts")
