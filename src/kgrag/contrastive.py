"""对比式证据重排与拒答机制.

对候选路径模式 c，构造难负例集合

    N(c) = { c' : Hamming(relseq(c), relseq(c')) = 1 }

即只改动一跳关系的“最相似竞争模式”。对比证据间隔定义为

    m(c) = p(c) - max_{c' in N(c)} p(c')

重排分数 ``s(c) = p(c) + lambda * m(c)``：一个模式不仅要“自身概率高”，还要比
最容易混淆的竞争模式明显更高，才被视为可信证据。当所有候选的分数都低于阈值
``tau`` 时系统拒绝作答（abstain），从而以覆盖率换取更低的错误率。
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from .common import Candidate


def hamming(a: Sequence[int], b: Sequence[int]) -> int:
    return sum(int(x != y) for x, y in zip(a, b)) + abs(len(a) - len(b))


def contrastive_rerank(candidates: Sequence[Candidate], probs: np.ndarray,
                       lam: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    n = len(candidates)
    if n == 0:
        return np.zeros(0), np.zeros(0)
    margins = np.zeros(n)
    for i in range(n):
        neg = [float(probs[j]) for j in range(n)
               if j != i and hamming(candidates[i].relseq, candidates[j].relseq) == 1]
        margins[i] = float(probs[i]) - (max(neg) if neg else 0.0)
    reranked = probs + lam * margins
    return reranked, margins


def select_answers(candidates: Sequence[Candidate], scores: np.ndarray,
                   tau: float = 0.5) -> Tuple[List[int], bool]:
    """返回 (被选中的候选下标, 是否拒答)."""
    order = [int(i) for i in np.argsort(-scores)]
    selected = [i for i in order if scores[i] >= tau]
    if not selected:
        return [], True
    return selected, False
