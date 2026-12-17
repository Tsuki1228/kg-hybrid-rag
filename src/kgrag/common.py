"""公共数据结构与打分辅助函数."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

Path = Tuple[int, ...]
RelSeq = Tuple[int, ...]


@dataclass
class Candidate:
    """一个关系路径模式（relseq）及其支撑实体路径."""

    relseq: RelSeq
    paths: List[Path] = field(default_factory=list)
    source: str = ""
    score: float = 0.0
    extra: Dict[str, float] = field(default_factory=dict)

    def endpoints(self) -> Set[int]:
        return {p[-1] for p in self.paths}


@dataclass
class SearchOutput:
    candidates: List[Candidate]
    expansions: int
    name: str = ""


def salience(kg, e: int) -> float:
    """实体显著度：log(1+度) / log(1+最大度)，归一化到 (0,1]."""
    return math.log1p(kg.degree(e)) / math.log1p(200.0)


def type_compat(kg, e: int, expected: str) -> float:
    """终点实体类型与问题预期答案类型的相容度."""
    if expected == "any":
        return 0.5
    return 1.0 if kg.ent_type[e] == expected else 0.0


def path_relations(relseq: Sequence[int]) -> Tuple[int, ...]:
    return tuple(relseq)


def group_paths_by_relseq(items: Sequence[Tuple[RelSeq, Path]], source: str,
                          scores: Optional[Sequence[float]] = None) -> List[Candidate]:
    """把 (relseq, path) 列表按 relseq 聚合为 Candidate."""
    bucket: Dict[RelSeq, Candidate] = {}
    for i, (rs, p) in enumerate(items):
        c = bucket.get(rs)
        if c is None:
            c = Candidate(relseq=rs, paths=[], source=source)
            bucket[rs] = c
        if len(c.paths) < 64 and p not in c.paths:
            c.paths.append(p)
        if scores is not None:
            c.score = max(c.score, float(scores[i]))
    return list(bucket.values())


def softmax_rows(S: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = S / max(temperature, 1e-6)
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)
