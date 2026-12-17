"""基线搜索方法：语义贪心与语义束搜索."""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from .common import Candidate, Path, RelSeq, SearchOutput, group_paths_by_relseq


def _nbrs(kg, ent: int) -> Dict[int, List[int]]:
    d: Dict[int, List[int]] = {}
    for r, t in kg.out_edges[ent]:
        d.setdefault(r, []).append(t)
    for r, h in kg.in_edges[ent]:
        d.setdefault(r, []).append(h)
    return d


def greedy_search(kg, e0: int, S: np.ndarray, top_k: int = 4, **_) -> SearchOutput:
    """语义贪心：每一跳取先验最高的关系，保留其全部可达邻居."""
    k, R = S.shape
    frontier: List[Path] = [(e0,)]
    relseq: List[int] = []
    expansions = 0
    for depth in range(k):
        order = list(np.argsort(-S[depth]))
        chosen = None
        new_frontier: List[Path] = []
        for r in order:
            expansions += 1
            nf: List[Path] = []
            for p in frontier:
                for t in _nbrs(kg, p[-1]).get(int(r), []):
                    if t in p:
                        continue
                    nf.append(p + (t,))
                    if len(nf) >= 64:
                        break
                if len(nf) >= 64:
                    break
            if nf:
                chosen = int(r)
                new_frontier = nf
                break
        if chosen is None:
            break
        relseq.append(chosen)
        frontier = new_frontier
    cands: List[Candidate] = []
    if len(relseq) == k:
        score = float(np.mean([S[j, relseq[j]] for j in range(k)]))
        cands.append(Candidate(relseq=tuple(relseq), paths=frontier[:64], source="greedy", score=score))
    return SearchOutput(candidates=cands, expansions=expansions, name="greedy")


def beam_search(kg, e0: int, S: np.ndarray, budget: int = 60, beam: int = 8,
                top_k: int = 8, **_) -> SearchOutput:
    """语义束搜索：按累积对数先验保留 beam 个 (实体, 关系序列) 状态."""
    k, R = S.shape
    logS = np.log(S + 1e-9)
    # 状态: (cum_logprob, relseq, path)
    frontier: List[Tuple[float, RelSeq, Path]] = [(0.0, (), (e0,))]
    expansions = 0
    goals: List[Tuple[float, RelSeq, Path]] = []
    for depth in range(k):
        if not frontier or expansions >= budget:
            break
        children: List[Tuple[float, RelSeq, Path]] = []
        for score, rs, p in frontier:
            if expansions >= budget:
                break
            expansions += 1
            for r, targets in _nbrs(kg, p[-1]).items():
                ns = score + float(logS[depth, r])
                for t in targets:
                    if t in p:
                        continue
                    children.append((ns, rs + (r,), p + (t,)))
        children.sort(key=lambda x: -x[0])
        # 每个关系序列最多保留 2 个状态
        cnt: Dict[RelSeq, int] = {}
        frontier = []
        for c in children:
            n = cnt.get(c[1], 0)
            if n >= 2:
                continue
            cnt[c[1]] = n + 1
            frontier.append(c)
            if len(frontier) >= beam:
                break
        if depth == k - 1:
            goals = frontier
    goals.sort(key=lambda x: -x[0])
    cands: List[Candidate] = []
    seen = set()
    for score, rs, p in goals:
        if rs in seen:
            continue
        seen.add(rs)
        paths = [pp for _, r2, pp in goals if r2 == rs]
        cands.append(Candidate(relseq=rs, paths=paths[:64], source="beam", score=score))
        if len(cands) >= top_k:
            break
    return SearchOutput(candidates=cands, expansions=expansions, name="beam")
