"""知识图谱存储：类型化邻接索引、路径实现与实体类型推断.

设计要点
--------
1. 每个实体维护出边 ``out_edges[e] = [(rel_id, tail), ...]`` 与入边
   ``in_edges[e] = [(rel_id, head), ...]``。搜索时一次“动作”只由关系标签决定，
   方向由当前实体的可用边自然决定（同一关系可能同时存在正向与反向边）。
2. 实体类型由结构规则推断，用于语义引导的答案类型先验和特征抽取：
   ``movie / person / year / language / genre / tag / other``。
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

YEAR_RE = re.compile(r"^\d{4}$")

# MetaQA 知识库中以“电影”为主语的关系集合
MOVIE_OUT_RELATIONS = {
    "directed_by",
    "written_by",
    "starred_actors",
    "release_year",
    "has_tags",
    "in_language",
    "has_genre",
}
PERSON_RELATIONS = {"directed_by", "written_by", "starred_actors"}


@dataclass
class KnowledgeGraph:
    """带双向邻接索引的知识图谱."""

    entities: List[str] = field(default_factory=list)
    relations: List[str] = field(default_factory=list)
    ent2id: Dict[str, int] = field(default_factory=dict)
    rel2id: Dict[str, int] = field(default_factory=dict)
    out_edges: List[List[Tuple[int, int]]] = field(default_factory=list)
    in_edges: List[List[Tuple[int, int]]] = field(default_factory=list)
    triple_set: Set[Tuple[int, int, int]] = field(default_factory=set)
    ent_type: List[str] = field(default_factory=list)
    type2ids: Dict[str, List[int]] = field(default_factory=dict)
    _realize_cache: Dict[Tuple[int, Tuple[int, ...]], List[Tuple[int, ...]]] = field(
        default_factory=dict, repr=False
    )

    # ------------------------------------------------------------------ 构建
    @classmethod
    def from_triples(cls, triples: Iterable[Tuple[str, str, str]]) -> "KnowledgeGraph":
        kg = cls()
        for h, r, t in triples:
            h, r, t = h.strip(), r.strip(), t.strip()
            if not h or not r or not t:
                continue
            if h not in kg.ent2id:
                kg.ent2id[h] = len(kg.entities)
                kg.entities.append(h)
            if t not in kg.ent2id:
                kg.ent2id[t] = len(kg.entities)
                kg.entities.append(t)
            if r not in kg.rel2id:
                kg.rel2id[r] = len(kg.relations)
                kg.relations.append(r)
            hi, ri, ti = kg.ent2id[h], kg.rel2id[r], kg.ent2id[t]
            if (hi, ri, ti) in kg.triple_set:
                continue
            kg.triple_set.add((hi, ri, ti))
        n = len(kg.entities)
        kg.out_edges = [[] for _ in range(n)]
        kg.in_edges = [[] for _ in range(n)]
        for hi, ri, ti in kg.triple_set:
            kg.out_edges[hi].append((ri, ti))
            kg.in_edges[ti].append((ri, hi))
        kg._infer_types()
        return kg

    @classmethod
    def from_kb_file(cls, path: str) -> "KnowledgeGraph":
        triples = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("|")
                if len(parts) < 3:
                    continue
                triples.append((parts[0], parts[1], parts[2]))
        return cls.from_triples(triples)

    # ------------------------------------------------------------------ 类型
    def _infer_types(self) -> None:
        n = len(self.entities)
        movie_rels = {self.rel2id[r] for r in MOVIE_OUT_RELATIONS if r in self.rel2id}
        person_rels = {self.rel2id[r] for r in PERSON_RELATIONS if r in self.rel2id}
        lang_rel = self.rel2id.get("in_language", -1)
        genre_rel = self.rel2id.get("has_genre", -1)
        tag_rel = self.rel2id.get("has_tags", -1)

        types: List[str] = ["other"] * n
        for e in range(n):
            name = self.entities[e]
            if YEAR_RE.match(name):
                types[e] = "year"
                continue
            if any(r in movie_rels for r, _ in self.out_edges[e]):
                types[e] = "movie"
                continue
            obj_rels = {r for r, _ in self.in_edges[e]}
            if obj_rels & person_rels:
                types[e] = "person"
            elif lang_rel in obj_rels:
                types[e] = "language"
            elif genre_rel in obj_rels:
                types[e] = "genre"
            elif tag_rel in obj_rels:
                types[e] = "tag"
        self.ent_type = types
        self.type2ids = defaultdict(list)
        for e, t in enumerate(types):
            self.type2ids[t].append(e)

    # ------------------------------------------------------------------ 查询
    @property
    def n_entities(self) -> int:
        return len(self.entities)

    @property
    def n_relations(self) -> int:
        return len(self.relations)

    def degree(self, e: int) -> int:
        return len(self.out_edges[e]) + len(self.in_edges[e])

    def entity_id(self, name: str) -> Optional[int]:
        return self.ent2id.get(name)

    def relation_id(self, name: str) -> Optional[int]:
        return self.rel2id.get(name)

    # ------------------------------------------------------------- 路径实现
    def step(self, e: int, rel: int) -> List[int]:
        """从实体 e 出发沿关系 rel 一步可达的全部实体（正向 + 反向）."""
        res: List[int] = []
        for r, t in self.out_edges[e]:
            if r == rel:
                res.append(t)
        for r, h in self.in_edges[e]:
            if r == rel:
                res.append(h)
        return res

    REALIZE_CAP = 2048  # 单个 (e0, relseq) 缓存的最大路径数

    def clear_cache(self) -> None:
        """清空路径实现缓存（评测时每个问题调用一次，保证结果与调用历史无关）."""
        self._realize_cache.clear()

    def realize(
        self, e0: int, relseq: Sequence[int], max_paths: int = 256
    ) -> List[Tuple[int, ...]]:
        """枚举从 e0 出发、关系序列为 relseq 的实体路径.

        返回的每条路径是长度为 len(relseq)+1 的实体 id 元组。为避免重复实体
        造成环路爆炸，同一条路径中不允许出现重复实体。缓存按 (e0, relseq) 保存
        最多 ``REALIZE_CAP`` 条完整结果，调用方按 ``max_paths`` 截取，因此不同
        调用顺序不会改变返回结果。
        """
        key = (e0, tuple(relseq))
        cached = self._realize_cache.get(key)
        if cached is None:
            paths: List[Tuple[int, ...]] = []
            frontier: List[Tuple[int, ...]] = [(e0,)]
            cap = self.REALIZE_CAP
            for rel in relseq:
                nxt: List[Tuple[int, ...]] = []
                seen = set()
                for p in frontier:
                    last = p[-1]
                    for nb in self.step(last, rel):
                        if nb in p:
                            continue
                        np = p + (nb,)
                        if np in seen:
                            continue
                        seen.add(np)
                        nxt.append(np)
                        if len(nxt) >= cap:
                            break
                    if len(nxt) >= cap:
                        break
                frontier = nxt
                if not frontier:
                    break
            cached = frontier
            self._realize_cache[key] = cached
        return cached[:max_paths]

    def endpoints(self, e0: int, relseq: Sequence[int], max_paths: int = 2048) -> Set[int]:
        return {p[-1] for p in self.realize(e0, relseq, max_paths=max_paths)}

    def stats(self) -> Dict[str, int]:
        return {
            "triples": len(self.triple_set),
            "entities": self.n_entities,
            "relations": self.n_relations,
        }
