"""混合调度：A* 召回 -> MCTS 深挖 -> GA 重组，最后合并为统一候选池."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .astar import astar_search
from .common import Candidate, RelSeq, SearchOutput
from .ga import ga_optimize
from .mcts import mcts_search


@dataclass
class HybridOutput:
    candidates: List[Candidate]
    expansions: int
    breakdown: Dict[str, int] = field(default_factory=dict)
    guide: Optional[np.ndarray] = None


def _merge(outputs: Sequence[SearchOutput], top_k: int = 16) -> List[Candidate]:
    pool: Dict[RelSeq, Candidate] = {}
    for out in outputs:
        name = out.name
        # 每个模块内部的排序信息
        ranked = sorted(out.candidates, key=lambda c: (-c.score, c.relseq))
        for rank, c in enumerate(ranked):
            tgt = pool.get(c.relseq)
            if tgt is None:
                tgt = Candidate(relseq=c.relseq, paths=[], source="hybrid", score=0.0, extra={})
                pool[c.relseq] = tgt
            for p in c.paths:
                if p not in tgt.paths and len(tgt.paths) < 64:
                    tgt.paths.append(p)
            if name == "astar":
                tgt.extra["from_astar"] = 1.0
                tgt.extra["astar_cost"] = min(tgt.extra.get("astar_cost", 1e9), float(c.score))
                tgt.extra["astar_rank"] = max(tgt.extra.get("astar_rank", 0.0), 1.0 / (1.0 + rank))
            elif name == "mcts":
                tgt.extra["from_mcts"] = 1.0
                tgt.extra["mcts_visits"] = tgt.extra.get("mcts_visits", 0.0) + float(c.extra.get("mcts_visits", 0.0))
                tgt.extra["mcts_reward"] = max(tgt.extra.get("mcts_reward", 0.0), float(c.extra.get("mcts_reward", 0.0)))
            elif name == "ga":
                tgt.extra["from_ga"] = 1.0
                tgt.extra["ga_fitness"] = max(tgt.extra.get("ga_fitness", 0.0), float(c.score))
                tgt.extra["ga_count"] = tgt.extra.get("ga_count", 0.0) + float(c.extra.get("ga_count", 0.0))
    # 共识数
    for c in pool.values():
        c.extra["consensus"] = (c.extra.get("from_astar", 0.0) + c.extra.get("from_mcts", 0.0)
                                + c.extra.get("from_ga", 0.0)) / 3.0
    return sorted(pool.values(), key=lambda c: (-c.extra["consensus"], -len(c.paths)))[:top_k]


def hybrid_search(kg, e0: int, S: np.ndarray, budget: int = 240, expected_type: str = "any",
                  rng: Optional[random.Random] = None, split: Tuple[float, float, float] = (0.35, 0.35, 0.30),
                  use_astar: bool = True, use_mcts: bool = True, use_ga: bool = True,
                  astar_kwargs: Optional[dict] = None, mcts_kwargs: Optional[dict] = None,
                  ga_kwargs: Optional[dict] = None, top_k: int = 16) -> HybridOutput:
    """按预算比例依次运行 A*、MCTS、GA 并合并候选.

    ``budget`` 为三种搜索单元（状态扩展 / 模拟 / 个体评估）的总数，按 ``split``
    比例分配；关闭某一模块时其预算按比例返还给其余模块。
    """
    k = S.shape[0]
    rng = rng or random.Random(0)
    flags = {"astar": use_astar, "mcts": use_mcts, "ga": use_ga}
    active = [name for name, on in flags.items() if on]
    weights = dict(zip(["astar", "mcts", "ga"], split))
    total_w = sum(weights[n] for n in active) or 1.0
    alloc = {n: int(budget * weights[n] / total_w) for n in active}
    if active:
        alloc[active[-1]] += budget - sum(alloc.values())

    outputs: List[SearchOutput] = []
    breakdown: Dict[str, int] = {}

    # Stage 1: A*
    if use_astar and alloc.get("astar", 0) > 0:
        kw = dict(astar_kwargs or {})
        kw.setdefault("beam", max(4, min(16, alloc["astar"] // max(k, 1))))
        out = astar_search(kg, e0, S, budget=alloc["astar"], **kw)
        outputs.append(out)
        breakdown["astar"] = out.expansions
    else:
        breakdown["astar"] = 0

    # Stage 2: MCTS（以 A* 候选的关系模式作为轻微先验加成可选，这里保持独立）
    if use_mcts and alloc.get("mcts", 0) > 0:
        kw = dict(mcts_kwargs or {})
        out = mcts_search(kg, e0, S, budget=alloc["mcts"], expected_type=expected_type,
                          rng=rng, **kw)
        outputs.append(out)
        breakdown["mcts"] = out.expansions
    else:
        breakdown["mcts"] = 0

    # Stage 3: GA（以 A*+MCTS 候选为种子）
    if use_ga and alloc.get("ga", 0) > 0:
        seeds = [c for o in outputs for c in o.candidates]
        kw = dict(ga_kwargs or {})
        pop = kw.pop("pop_size", max(8, min(24, alloc["ga"] // 4)))
        gens = kw.pop("generations", max(1, alloc["ga"] // max(pop, 1)))
        out = ga_optimize(kg, e0, S, seeds=seeds, pop_size=pop, generations=gens,
                          expected_type=expected_type, rng=rng, **kw)
        outputs.append(out)
        breakdown["ga"] = out.expansions
    else:
        breakdown["ga"] = 0

    merged = _merge(outputs, top_k=top_k)
    return HybridOutput(candidates=merged, expansions=sum(breakdown.values()),
                        breakdown=breakdown, guide=S)
