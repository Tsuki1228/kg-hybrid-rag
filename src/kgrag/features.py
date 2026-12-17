"""路径模式特征抽取与小样本逻辑校准（Platt scaling）.

候选关系路径模式 ``c``（关系序列 r_0..r_{k-1}）被表示为 12 维特征：

================  ============================================================
特征              含义
================  ============================================================
sem_mean          各跳语义先验的算术平均
sem_min           各跳语义先验的最小值
sem_logprob       各跳对数先验之和
last_prob         最后一跳（疑问焦点）的语义先验
type_compat       终点实体类型与预期答案类型的最大相容度
consensus         同时被 A*/MCTS/GA 三个模块提出的比例
support           支撑该模式的实体路径数（对数归一化）
mcts_share        MCTS 访问占比
ga_fitness        GA 归一化适应度
astar_rank        A* 候选排序的倒数
salience          终点实体显著度均值
n_endpoints       该模式可达终点数的对数归一化
================  ============================================================

校准器在少量带标签问题（默认 50 题）上以 L2 正则逻辑回归拟合，把原始特征映射
为“该路径模式正确”的概率，用于答案选择、置信度输出与拒答决策。
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .common import Candidate, salience, type_compat

FEATURE_NAMES = [
    "sem_mean", "sem_min", "sem_logprob", "last_prob", "type_compat",
    "consensus", "support", "mcts_share", "ga_fitness", "astar_rank",
    "salience", "n_endpoints", "trans_mean", "start_logp",
]


def extract_features(kg, candidates: Sequence[Candidate], S: np.ndarray,
                     expected_type: str, trans: Optional[Dict] = None) -> np.ndarray:
    k = S.shape[0]
    trans_logp = trans.get("logp") if trans else None
    start_logp = trans.get("logp_start") if trans else None
    if not candidates:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64)
    max_visits = max([c.extra.get("mcts_visits", 0.0) for c in candidates] + [1e-9])
    max_ga = max([c.extra.get("ga_fitness", 0.0) for c in candidates] + [1e-9])
    rows = []
    for c in candidates:
        rs = c.relseq
        ps = [float(S[j, rs[j]]) for j in range(k)]
        endpoints = c.endpoints()
        tc = max((type_compat(kg, e, expected_type) for e in endpoints), default=0.0)
        sal = float(np.mean([salience(kg, e) for e in endpoints])) if endpoints else 0.0
        if trans_logp is not None and k > 1:
            tmean = float(np.mean([trans_logp[rs[j - 1], rs[j]] for j in range(1, k)]))
        else:
            tmean = 0.0
        slogp = float(start_logp[rs[0]]) if start_logp is not None else 0.0
        rows.append([
            float(np.mean(ps)),
            float(np.min(ps)),
            float(np.sum(np.log(np.array(ps) + 1e-6))),
            ps[-1],
            float(tc),
            float(c.extra.get("consensus", 0.0)),
            math.log1p(len(c.paths)) / math.log1p(64.0),
            float(c.extra.get("mcts_visits", 0.0)) / max_visits,
            float(c.extra.get("ga_fitness", 0.0)) / max_ga,
            float(c.extra.get("astar_rank", 0.0)),
            sal,
            math.log1p(len(endpoints)) / math.log1p(50.0),
            tmean,
            slogp,
        ])
    return np.asarray(rows, dtype=np.float64)


class PlattCalibrator:
    """L2 正则逻辑回归（IRLS 求解），带特征标准化."""

    def __init__(self, l2: float = 1.0, max_iter: int = 50):
        self.l2 = l2
        self.max_iter = max_iter
        self.mu: Optional[np.ndarray] = None
        self.sd: Optional[np.ndarray] = None
        self.w: Optional[np.ndarray] = None
        self.temperature: float = 1.0

    def _design(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        return np.hstack([Z, np.ones((Z.shape[0], 1))])

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> "PlattCalibrator":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        d = X.shape[1]
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < 1e-8] = 1.0
        Z = self._design(X)
        sw = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        w = np.zeros(d + 1)
        reg = np.eye(d + 1) * self.l2
        reg[-1, -1] = 0.0
        for _ in range(self.max_iter):
            p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))
            grad = Z.T @ (sw * (p - y)) + reg @ w
            W = sw * p * (1.0 - p) + 1e-6
            H = (Z.T * W) @ Z + reg
            step = np.linalg.solve(H, grad)
            w = w - step
            if np.max(np.abs(step)) < 1e-8:
                break
        self.w = w
        return self

    def logits(self, X: np.ndarray) -> np.ndarray:
        Z = self._design(np.atleast_2d(X))
        return (Z @ self.w) / self.temperature

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] == 0:
            return np.zeros(0)
        return 1.0 / (1.0 + np.exp(-np.clip(self.logits(X), -30, 30)))

    def fit_temperature(self, X: np.ndarray, y: np.ndarray) -> float:
        """在给定数据上做温度缩放，返回并保存最优温度."""
        z = self.logits(X) * self.temperature  # 未缩放 logit
        best_T, best_nll = 1.0, 1e18
        for T in np.linspace(0.5, 3.0, 51):
            p = 1.0 / (1.0 + np.exp(-np.clip(z / T, -30, 30)))
            nll = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
            if nll < best_nll:
                best_nll, best_T = nll, float(T)
        self.temperature = best_T
        return best_T

    def to_dict(self) -> Dict:
        return {"mu": self.mu.tolist(), "sd": self.sd.tolist(), "w": self.w.tolist(),
                "l2": self.l2, "temperature": self.temperature}

    @classmethod
    def from_dict(cls, d: Dict) -> "PlattCalibrator":
        c = cls(l2=d.get("l2", 1.0))
        c.mu = np.asarray(d["mu"], dtype=np.float64)
        c.sd = np.asarray(d["sd"], dtype=np.float64)
        c.w = np.asarray(d["w"], dtype=np.float64)
        c.temperature = float(d.get("temperature", 1.0))
        return c


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """期望校准误差 ECE."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob > lo) & (y_prob <= hi) if i > 0 else (y_prob >= lo) & (y_prob <= hi)
        if mask.sum() == 0:
            continue
        acc = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += mask.mean() * abs(acc - conf)
    return float(ece)
