"""MetaQA 数据集读取.

文件格式（vanilla）::

    which person directed the movies starred by [John Krasinski]\tNancy Meyers|Sam Mendes|...

问题中的主题实体用方括号标出，多个答案用 ``|`` 分隔；qtype 文件与问题逐行对应，
形如 ``actor_to_movie_to_director``，可用于分类型统计与小样本转移先验估计。
"""
from __future__ import annotations

import os
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

ENTITY_RE = re.compile(r"\[([^\]]+)\]")

# qtype 中的实体/关系词 -> 关系名（"movie" 表示回到上一跳关系）
QTYPE_REL_MAP = {
    "actor": "starred_actors",
    "director": "directed_by",
    "writer": "written_by",
    "year": "release_year",
    "language": "in_language",
    "genre": "has_genre",
}


@dataclass
class QAItem:
    qid: int
    question: str            # 带方括号的原始问题
    text: str                # 去掉方括号的问题文本
    topic: str               # 主题实体名
    answers: Tuple[str, ...] # 标准答案集合
    hop: int
    qtype: str = ""

    def gold_ids(self, ent2id: Dict[str, int]) -> set:
        return {ent2id[a] for a in self.answers if a in ent2id}


def parse_question_line(line: str, qid: int, hop: int, qtype: str = "") -> Optional[QAItem]:
    line = line.rstrip("\n")
    if not line.strip():
        return None
    if "\t" in line:
        q, a = line.split("\t", 1)
    else:
        q, a = line, ""
    m = ENTITY_RE.search(q)
    if not m:
        return None
    topic = m.group(1).strip()
    text = ENTITY_RE.sub(r"\1", q).strip()
    answers = tuple(x.strip() for x in a.split("|") if x.strip())
    return QAItem(qid=qid, question=q.strip(), text=text, topic=topic,
                  answers=answers, hop=hop, qtype=qtype.strip())


def load_metaqa(data_dir: str, hop: int, split: str = "test",
                limit: Optional[int] = None, seed: int = 0) -> List[QAItem]:
    """读取 ``<data_dir>/<hop>-hop/vanilla/qa_<split>.txt`` 及对应 qtype 文件."""
    qa_path = os.path.join(data_dir, f"{hop}-hop", "vanilla", f"qa_{split}.txt")
    qt_path = os.path.join(data_dir, f"{hop}-hop", f"qa_{split}_qtype.txt")
    qtypes: List[str] = []
    if os.path.exists(qt_path):
        with open(qt_path, encoding="utf-8") as fh:
            qtypes = [x.strip() for x in fh if x.strip()]
    items: List[QAItem] = []
    with open(qa_path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            item = parse_question_line(line, i, hop, qtypes[i] if i < len(qtypes) else "")
            if item is not None:
                items.append(item)
    if limit is not None and limit < len(items):
        rng = random.Random(seed)
        # 按问题类型分层抽样，保证类型分布与全集一致
        by_type: Dict[str, List[QAItem]] = defaultdict(list)
        for it in items:
            by_type[it.qtype].append(it)
        total = len(items)
        quota = {t: max(1, round(limit * len(v) / total)) for t, v in by_type.items()}
        sampled: List[QAItem] = []
        for t, v in by_type.items():
            idx = list(range(len(v)))
            rng.shuffle(idx)
            sampled.extend(v[i] for i in idx[: quota[t]])
        rng.shuffle(sampled)
        items = sampled[:limit]
    return items


def qtype_to_relations(qtype: str, hop: int) -> Optional[Tuple[str, ...]]:
    """把 qtype 字符串映射为关系序列（用于小样本转移先验估计）.

    ``movie_to_actor_to_movie`` -> (starred_actors, starred_actors)
    ``actor_to_movie_to_director`` -> (starred_actors, directed_by)
    """
    parts = [p for p in qtype.split("_to_") if p]
    if len(parts) - 1 != hop:
        return None
    seq: List[str] = []
    for a, b in zip(parts[:-1], parts[1:]):
        # 相邻两个节点类型确定一条关系：取非 movie 一侧的类型名
        key = a if a != "movie" else b
        if key not in QTYPE_REL_MAP:
            return None
        seq.append(QTYPE_REL_MAP[key])
    return tuple(seq)


def sample_by_qtype(items: Sequence[QAItem], limit: int, seed: int = 0) -> List[QAItem]:
    rng = random.Random(seed)
    by_type: Dict[str, List[QAItem]] = defaultdict(list)
    for it in items:
        by_type[it.qtype].append(it)
    total = len(items)
    out: List[QAItem] = []
    for t, v in by_type.items():
        k = max(1, round(limit * len(v) / total))
        idx = list(range(len(v)))
        rng.shuffle(idx)
        out.extend(v[i] for i in idx[:k])
    rng.shuffle(out)
    return out[:limit]
