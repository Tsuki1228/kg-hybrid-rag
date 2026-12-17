"""语义引导的 A* 路径搜索.

状态空间
--------
状态 ``s = (e, j, relseq)``：当前实体 e、已走跳数 j、已走过关系序列 relseq。

代价设计
--------
把“语义不匹配度”作为边代价：第 j 跳选择关系 r 的代价为

    c_j(r) = 1 - S[j][r]

启发函数取剩余各跳的最小可能代价之和：

    h(s) = sum_{t=j}^{k-1} (1 - max_r S[t][r])

由于每一步代价都不小于对应跳的最小代价，h 是可采纳且一致的（consistent），
因此 f = g + h 的优先展开不会错过最优路径。实现上配合束宽 ``beam`` 与每个
关系序列的状态数上限 ``per_relseq``，在有限扩展预算内返回得分最高的若干路径模式。
"""
from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Tuple

import numpy as np

from .common import Candidate, Path, RelSeq, SearchOutput, group_paths_by_relseq


def astar_search(kg, e0: int, S: np.ndarray, budget: int = 60, beam: int = 16,
                 top_k: int = 8, per_relseq: int = 3, **_) -> SearchOutput:
    k, R = S.shape
    step_cost = 1.0 - S
    # 剩余跳的最小代价下界
    h_rem = np.zeros(k + 1)
    for d in range(k - 1, -1, -1):
        h_rem[d] = h_rem[d + 1] + (1.0 - float(S[d].max()))

    expansions = 0
    # 前沿元素: (f, g, relseq, path)
    frontier: List[Tuple[float, float, RelSeq, Path]] = [(h_rem[0], 0.0, (), (e0,))]
    goal_states: List[Tuple[float, float, RelSeq, Path]] = []

    for depth in range(k):
        if not frontier or expansions >= budget:
            break
        # 取 f 最小的若干状态展开
        frontier.sort(key=lambda x: (x[0], x[1]))
        children: List[Tuple[float, float, RelSeq, Path]] = []
        for f, g, rs, path in frontier:
            if expansions >= budget:
                break
            expansions += 1
            ent = path[-1]
            nbrs: Dict[int, List[int]] = {}
            for r, t in kg.out_edges[ent]:
                nbrs.setdefault(r, []).append(t)
            for r, h in kg.in_edges[ent]:
                nbrs.setdefault(r, []).append(h)
            for r, targets in nbrs.items():
                ng = g + step_cost[depth, r]
                nf = ng + h_rem[depth + 1]
                nrs = rs + (r,)
                for t in targets:
                    if t in path:
                        continue
                    children.append((nf, ng, nrs, path + (t,)))
        # 按 (relseq) 限流，保证关系模式多样性
        children.sort(key=lambda x: (x[0], x[1]))
        cnt: Dict[RelSeq, int] = {}
        pruned: List[Tuple[float, float, RelSeq, Path]] = []
        for c in children:
            n = cnt.get(c[2], 0)
            if n >= per_relseq:
                continue
            cnt[c[2]] = n + 1
            pruned.append(c)
            if len(pruned) >= beam:
                break
        if depth == k - 1:
            goal_states.extend(pruned)
        frontier = pruned

    # 汇总目标状态：按代价升序，取前 top_k 个不同关系模式
    goal_states.sort(key=lambda x: (x[1], x[0]))
    cands: List[Candidate] = []
    seen = set()
    for f, g, rs, path in goal_states:
        if rs in seen:
            continue
        seen.add(rs)
        # 同一关系模式的所有已发现路径
        paths = [p for _, _, r2, p in goal_states if r2 == rs]
        cands.append(Candidate(relseq=rs, paths=paths[:64], source="astar",
                               score=float(g), extra={"astar_cost": float(g)}))
        if len(cands) >= top_k:
            break
    return SearchOutput(candidates=cands, expansions=expansions, name="astar")
