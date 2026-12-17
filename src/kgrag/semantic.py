"""语义引导器：为每一跳估计关系先验分布 P(r_j | q).

本模块提供两种后端：

* ``LocalSemanticGuide``（默认，离线可复现）：基于“关系线索词 + 依存锚点对齐 +
  小样本关系转移先验”的轻量语义打分器，输出形状为 ``(hop, n_relations)`` 的
  概率矩阵；
* ``LLMGuide``（可选）：通过 OpenAI 兼容接口调用大语言模型，让模型直接给出
  每跳关系分布；未配置环境变量或调用失败时自动回退到本地实现。

锚点对齐规则（针对多跳问句的依存结构）：
1. 距主题实体最近的关系线索词 -> 第 1 跳（最先执行）；
2. 距疑问词最近的关系线索词 -> 最后一跳（疑问焦点）；
3. 其余线索词按位置从右到左依次填入中间跳；
4. 缺失跳用整句线索分布 + 关系转移先验补全。
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import urllib.request
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 关系线索词表：键为 MetaQA 关系名，值为 {线索词: 权重}
# ---------------------------------------------------------------------------
RELATION_CUES: Dict[str, Dict[str, float]] = {
    "directed_by": {
        "director": 1.0, "directors": 1.0, "directed": 1.0, "direct": 1.0,
        "directs": 1.0, "directing": 1.0, "direction": 0.8, "directorial": 0.8,
    },
    "written_by": {
        "written": 1.0, "write": 1.0, "writes": 1.0, "writer": 1.0,
        "writers": 1.0, "wrote": 1.0, "writing": 1.0, "screenwriter": 1.0,
        "screenwriters": 1.0, "scriptwriter": 1.0, "script": 0.9,
        "screenplay": 0.9, "author": 0.9, "authors": 0.9, "penned": 0.9,
    },
    "starred_actors": {
        "actor": 1.0, "actors": 1.0, "actress": 1.0, "actresses": 1.0,
        "star": 1.0, "stars": 1.0, "starred": 1.0, "starring": 1.0,
        "cast": 1.0, "acted": 1.0, "acts": 1.0, "acting": 1.0,
        "appear": 0.9, "appears": 0.9, "appeared": 0.9, "appearing": 0.9,
        "play": 0.7, "plays": 0.7, "played": 0.7, "role": 0.7,
        "roles": 0.7, "co-star": 0.9, "co-stars": 0.9,
    },
    "release_year": {
        "year": 1.0, "years": 1.0, "released": 1.0, "release": 1.0,
        "releases": 1.0, "date": 0.9, "dates": 0.9, "when": 0.9,
    },
    "has_tags": {
        "tag": 1.0, "tags": 1.0, "keyword": 1.0, "keywords": 1.0,
        "tagged": 1.0, "theme": 0.7, "themes": 0.7, "topic": 0.6,
        "topics": 0.6,
    },
    "in_language": {
        "language": 1.0, "languages": 1.0, "spoken": 1.0, "speak": 0.9,
        "speaks": 0.9, "tongue": 0.8, "audio": 0.6,
    },
    "has_genre": {
        "genre": 1.0, "genres": 1.0, "type": 0.9, "types": 0.9,
        "kind": 0.8, "kinds": 0.8, "category": 0.8, "categories": 0.8,
        "style": 0.7, "styles": 0.7,
    },
}

WH_WORDS = {"who", "what", "which", "when", "where", "whose", "whom", "how"}
ANSWER_TYPE_CUES: Dict[str, Sequence[str]] = {
    "person": ("who", "whom", "whose", "person", "people"),
    "year": ("when", "year", "years", "date", "dates"),
    "language": ("language", "languages"),
    "genre": ("genre", "genres", "type", "types", "kind", "kinds"),
    "tag": ("tag", "tags", "keyword", "keywords"),
    "movie": ("movie", "movies", "film", "films"),
}
TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def stem(word: str) -> str:
    """极简英文词干化：去屈折后缀并合并双写辅音与词尾 e."""
    w = word.lower().strip("'")
    if len(w) <= 3:
        return w
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    if len(w) >= 3 and w[-1] == w[-2] and w[-1] not in "aeiou":
        w = w[:-1]
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    return w


class _CueLexicon:
    def __init__(self, relations: Sequence[str]):
        self.relations = list(relations)
        self.rel2id = {r: i for i, r in enumerate(self.relations)}
        self.stem2rel: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
        for rel, cues in RELATION_CUES.items():
            if rel not in self.rel2id:
                continue
            rid = self.rel2id[rel]
            for w, wt in cues.items():
                self.stem2rel[stem(w)].append((rid, wt))
        # 未在词表中的关系：用关系名本身的词元兜底
        for r in self.relations:
            if r in RELATION_CUES:
                continue
            rid = self.rel2id[r]
            for tok in r.split("_"):
                if len(tok) > 2:
                    self.stem2rel[stem(tok)].append((rid, 0.5))

    def lookup(self, token: str) -> List[Tuple[int, float]]:
        return self.stem2rel.get(stem(token), [])


class SemanticGuide:
    """语义引导器基类."""

    def prior(self, question: str, topic: str, hop: int) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    @staticmethod
    def expected_answer_type(question: str) -> str:
        toks = [t.lower() for t in TOKEN_RE.findall(question)]
        low = question.lower()
        if "who" in toks or "whose" in toks or "whom" in toks:
            return "person"
        if "when" in toks:
            return "year"
        for typ, cues in ANSWER_TYPE_CUES.items():
            for c in cues:
                if re.search(r"\b" + re.escape(c) + r"\b", low):
                    return typ
        return "any"


class LocalSemanticGuide(SemanticGuide):
    """本地语义引导器（离线可复现，作为大模型语义先验的轻量代理）.

    Parameters
    ----------
    kg : KnowledgeGraph
    transition_prior : dict, optional
        由 ``estimate_transition_prior`` 在小样本训练集上估计的关系转移先验。
    tau : float
        关系分布的温度系数，越小分布越尖锐。
    """

    def __init__(self, kg, transition_prior: Optional[Dict] = None, tau: float = 0.22):
        self.kg = kg
        self.lex = _CueLexicon(kg.relations)
        self.tau = tau
        self.R = kg.n_relations
        self.trans = transition_prior or {}
        self.trans_w = float(self.trans.get("weight", 0.35)) if self.trans else 0.0
        self.pos_w = float(self.trans.get("pos_weight", 0.35)) if self.trans else 0.0

    # ------------------------------------------------------------- 线索抽取
    def _mentions(self, text: str, ent: Tuple[int, int] = (-1, -1)) -> List[Tuple[int, int, int, float]]:
        """返回 (token_index, char_start, rel_id, weight) 列表；实体名内部的词不计入线索."""
        toks = [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]
        out: List[Tuple[int, int, int, float]] = []
        for i, (tok, s, e) in enumerate(toks):
            if s >= ent[0] and e <= ent[1]:
                continue
            for rid, wt in self.lex.lookup(tok):
                out.append((i, s, rid, wt))
        # 简单短语："come/came out" -> release_year
        low = [t[0].lower() for t in toks]
        rel_year = self.lex.rel2id.get("release_year")
        if rel_year is not None:
            for i in range(len(low) - 1):
                if low[i] in ("come", "came") and low[i + 1] == "out":
                    out.append((i, toks[i][1], rel_year, 0.8))
        return out

    def _entity_span(self, text: str, topic: str) -> Tuple[int, int]:
        low = text.lower()
        t = topic.lower()
        c0 = low.find(t)
        if c0 < 0:
            return (len(text), len(text))
        return (c0, c0 + len(t))

    def _token_gap(self, mention_tok: int, tok_spans: List[Tuple[str, int, int]],
                   ent: Tuple[int, int]) -> Tuple[int, int]:
        """返回 (实体前的 token 间隔, 是否位于实体之前)."""
        _, s, e = tok_spans[mention_tok]
        if e <= ent[0]:
            gap = sum(1 for (_, ts, te) in tok_spans if te <= ent[0] and ts > e)
            return gap, 1
        gap = sum(1 for (_, ts, te) in tok_spans if ts >= ent[1] and te < s)
        return gap, 0

    # ------------------------------------------------------------- 主流程
    PREPS = {"by", "of", "in", "with", "at", "on", "from", "to", "for", "as"}
    NOUN_AFTER = {"movie", "movies", "film", "films", "actor", "actors", "actress",
                  "actresses", "director", "directors", "writer", "writers", "star", "stars"}

    def prior(self, question: str, topic: str, hop: int) -> np.ndarray:
        text = question.replace("[", "").replace("]", "")
        tok_spans = [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]
        lows = [t[0].lower() for t in tok_spans]
        ent = self._entity_span(text, topic)
        mentions = self._mentions(text, ent)
        R, k = self.R, hop
        raw = np.zeros((k, R), dtype=np.float64)

        # 整句线索分布（缺失跳的兜底）
        whole = np.zeros(R, dtype=np.float64)
        for _, _, rid, wt in mentions:
            whole[rid] += wt
        if whole.max() > 0:
            whole = whole / whole.max()
        else:
            whole[:] = 1.0 / R

        # 疑问词位置
        wh_pos = None
        for i, tok in enumerate(lows):
            if tok in WH_WORDS:
                wh_pos = i
                break

        # ---------------- 1) 疑问焦点 -> 最后一跳 ----------------
        focus_rel: Optional[int] = None
        focus_m = None
        if wh_pos is not None:
            # 疑问词本身是关系线索（如 when -> release_year）时直接作为焦点
            for rid, wt in self.lex.lookup(lows[wh_pos]):
                focus_rel = rid
                break
            if focus_rel is None and mentions:
                focus_m = min(mentions, key=lambda m: abs(m[0] - wh_pos))
                focus_rel = focus_m[2]

        # ---------------- 2) 距实体最近、依附性最强的线索 -> 第 1 跳 ----------------
        def attach_score(m) -> Tuple[float, int]:
            idx, s, rid, wt = m
            gap, before = self._token_gap(idx, tok_spans, ent)
            if before:
                if gap == 0:
                    return 3.2, 1
                if gap == 1 and idx + 1 < len(lows) and lows[idx + 1] in self.PREPS:
                    return 3.0, 1
                return 1.0 / (1.0 + gap), 1
            if gap == 0:
                nxt = lows[idx + 1] if idx + 1 < len(lows) else ""
                return (2.6 if nxt in self.NOUN_AFTER else 1.2), 0
            return 1.0 / (1.0 + gap), 0

        pool = [m for m in mentions
                if m is not focus_m and (focus_rel is None or m[2] != focus_rel)]
        if not pool:
            pool = [m for m in mentions if m is not focus_m]
        assigned: Dict[int, int] = {}
        used = set()
        if pool:
            m1 = max(pool, key=lambda m: (attach_score(m)[0], attach_score(m)[1], -abs(m[0] - (ent[0] // 4))))
            assigned[0] = m1[2]
            used.add(id(m1))

        # ---------------- 3) 疑问焦点写入最后一跳 ----------------
        if focus_rel is not None:
            if not (k == 1 and 0 in assigned and assigned[0] == focus_rel):
                assigned[k - 1] = focus_rel
            if focus_m is not None:
                used.add(id(focus_m))

        # ---------------- 4) 中间跳：剩余线索按位置从右到左填入 ----------------
        rest = sorted([m for m in mentions if id(m) not in used
                       and (focus_rel is None or m[2] != focus_rel)],
                      key=lambda m: -m[0])
        middle_hops = [j for j in range(1, k - 1) if j not in assigned]
        for j, m in zip(middle_hops, rest):
            assigned[j] = m[2]

        # ---------------- 5) 组装每跳原始分数 ----------------
        for j in range(k):
            if j in assigned:
                raw[j, assigned[j]] += 1.0
                for _, _, rid, wt in mentions:  # 同跳其它线索少量泄漏
                    if rid != assigned[j]:
                        raw[j, rid] += 0.06 * wt
            else:
                raw[j] += 0.55 * whole

        # ---------------- 7) softmax ----------------
        z = raw / self.tau
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p = p / p.sum(axis=1, keepdims=True)
        return p

    def debug_mentions(self, question: str, topic: str) -> List[Tuple[str, str, float]]:
        text = question.replace("[", "").replace("]", "")
        toks = [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]
        return [(toks[i][0], self.kg.relations[r], w) for i, _, r, w in self._mentions(text)]


# ---------------------------------------------------------------------------
# 小样本关系转移先验
# ---------------------------------------------------------------------------
def estimate_transition_prior(kg, qtypes: Sequence[Optional[Tuple[str, ...]]],
                              alpha: float = 0.5, weight: float = 0.35,
                              pos_weight: float = 0.35) -> Dict:
    """用少量训练问题的关系序列（qtype 映射）估计一阶关系转移先验.

    ``qtypes`` 中每一项为关系名元组，例如 ``("starred_actors", "directed_by")``。
    """
    R = kg.n_relations
    rid = {r: i for i, r in enumerate(kg.relations)}
    start = np.full(R, alpha)
    trans = np.full((R, R), alpha)
    for seq in qtypes:
        if not seq:
            continue
        ids = [rid[r] for r in seq if r in rid]
        if len(ids) != len(seq) or not ids:
            continue
        start[ids[0]] += 1
        for a, b in zip(ids[:-1], ids[1:]):
            trans[a, b] += 1
    logp_start = np.log(start / start.sum())
    logp = np.log(trans / trans.sum(axis=1, keepdims=True))
    # 按行中心化，使转移先验只表达“相对偏好”，不改变线索证据的绝对强度
    logp_c = logp - logp.mean(axis=1, keepdims=True)
    start_c = logp_start - logp_start.mean()

    # 位置先验：不同跳数下，第 j 跳关系的边际分布 P_pos[hop][j][r]
    pos_counts = {}
    for seq in qtypes:
        if not seq:
            continue
        ids = [rid[r] for r in seq if r in rid]
        if len(ids) != len(seq):
            continue
        mat = pos_counts.setdefault(len(ids), np.full((len(ids), R), alpha))
        for j, r in enumerate(ids):
            mat[j, r] += 1.0
    pos_log = {h: np.log(m / m.sum(axis=1, keepdims=True)) for h, m in pos_counts.items()}
    pos_log = {h: m - m.mean(axis=1, keepdims=True) for h, m in pos_log.items()}
    return {"logp": logp_c, "logp_start": start_c, "weight": weight,
            "pos_log": pos_log, "pos_weight": pos_weight, "count": len(qtypes)}


# ---------------------------------------------------------------------------
# 可选：LLM 后端
# ---------------------------------------------------------------------------
class LLMGuide(SemanticGuide):
    """OpenAI 兼容接口的大模型语义引导器（可选后端）.

    需要设置环境变量 ``KGRAG_LLM_BASE_URL``、``KGRAG_LLM_API_KEY``、
    ``KGRAG_LLM_MODEL``。任何异常都会回退到 ``fallback``。
    """

    def __init__(self, kg, fallback: SemanticGuide):
        self.kg = kg
        self.fallback = fallback
        self.base = os.environ.get("KGRAG_LLM_BASE_URL", "").rstrip("/")
        self.key = os.environ.get("KGRAG_LLM_API_KEY", "")
        self.model = os.environ.get("KGRAG_LLM_MODEL", "")

    @property
    def available(self) -> bool:
        return bool(self.base and self.key and self.model)

    def prior(self, question: str, topic: str, hop: int) -> np.ndarray:
        if not self.available:
            return self.fallback.prior(question, topic, hop)
        try:
            prompt = (
                "你是知识图谱问答的语义解析器。给定问题与主题实体，请为每一跳给出候选关系的概率分布。\n"
                f"可选关系: {', '.join(self.kg.relations)}\n"
                f"问题: {question}\n主题实体: {topic}\n跳数: {hop}\n"
                f"只输出 JSON: {{\"hops\": [[{{\"relation\": str, \"prob\": float}}, ...], ...]}}"
            )
            req = urllib.request.Request(
                self.base + "/chat/completions",
                data=json.dumps({
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {self.key}"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", content, flags=re.S)
            parsed = json.loads(m.group(0))
            P = np.full((hop, self.kg.n_relations), 0.02)
            for j, row in enumerate(parsed["hops"][:hop]):
                for item in row:
                    r = item.get("relation")
                    if r in self.kg.rel2id:
                        P[j, self.kg.rel2id[r]] += float(item.get("prob", 0.0))
            P = P / P.sum(axis=1, keepdims=True)
            return P
        except Exception:
            return self.fallback.prior(question, topic, hop)


class JointPrior(SemanticGuide):
    """联合先验：语义线索先验 × 结构先验（位置边际分布 + 关系转移）.

    ``logits[j, r] = log S_lex[j, r] + w_pos * pos_log[j, r] + w_trans * E_{r'~S_lex[j-1]}[log P(r | r')]``

    * ``S_lex`` 由 ``LocalSemanticGuide`` 或 ``LLMGuide`` 给出；
    * 结构先验由 ``estimate_transition_prior`` 在少量训练问题的关系序列上估计，
      仅表达“哪些关系序列在结构上合理”，不依赖测试问题的标注；
    * 当语义先验缺失（均匀分布）或置信错误时，结构先验与搜索模块负责恢复候选。
    """

    def __init__(self, lexical: SemanticGuide, trans: Dict, pos_weight: float = 0.5,
                 trans_weight: float = 0.5):
        self.lexical = lexical
        self.kg = getattr(lexical, "kg", None)
        self.trans = trans
        self.pos_weight = pos_weight
        self.trans_weight = trans_weight
        self.R = self.kg.n_relations if self.kg is not None else len(trans["logp"])
        self.tau = 1.0

    def prior(self, question: str, topic: str, hop: int) -> np.ndarray:
        S = np.clip(self.lexical.prior(question, topic, hop), 1e-9, 1.0)
        S = S / S.sum(axis=1, keepdims=True)
        k = S.shape[0]
        logits = np.log(S)
        pos_log = self.trans.get("pos_log", {}).get(k) if self.trans else None
        if pos_log is not None and self.pos_weight > 0:
            logits = logits + self.pos_weight * pos_log
        if self.trans and self.trans_weight > 0:
            start = self.trans["logp_start"]
            lp = self.trans["logp"]
            for j in range(k):
                if j == 0:
                    term = start
                else:
                    w = S[j - 1] / S[j - 1].sum()
                    term = w @ lp
                logits[j] = logits[j] + self.trans_weight * term
        logits = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(axis=1, keepdims=True)


class CorruptedLexicalGuide(SemanticGuide):
    """压力测试用：以概率 ``p`` 将词法先验替换为均匀分布（模拟语义解析失效）.

    仅破坏词法线索层；结构先验仍由 ``JointPrior`` 叠加，用于检验搜索框架在
    语义先验缺失时能否依靠结构先验与候选多样性恢复正确路径。
    """

    def __init__(self, base: SemanticGuide, p: float = 0.5, seed: int = 0):
        self.base = base
        self.p = p
        self.seed = seed
        self.kg = getattr(base, "kg", None)

    def prior(self, question: str, topic: str, hop: int) -> np.ndarray:
        import zlib
        key = zlib.crc32(f"{question}||{topic}||{self.seed}".encode("utf-8"))
        rng = random.Random(key)
        if rng.random() < self.p:
            R = self.kg.n_relations if self.kg is not None else 9
            return np.full((hop, R), 1.0 / R)
        return self.base.prior(question, topic, hop)
