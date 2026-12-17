"""命令行演示：输入问题（用 [实体] 标注主题实体）与跳数，输出答案、置信度与证据.

示例::

    python -m kgrag.cli --data data/MetaQA --question "who directed the movies starred by [John Krasinski]" --hops 2
"""
from __future__ import annotations

import argparse
import os
import sys

from .data import load_metaqa, parse_question_line, sample_by_qtype
from .kg import KnowledgeGraph
from .pipeline import HybridKGQA
from .semantic import JointPrior, LocalSemanticGuide, estimate_transition_prior
from .data import qtype_to_relations


def build_system(data_dir: str, calibrator_path: str | None = None):
    kg = KnowledgeGraph.from_kb_file(os.path.join(data_dir, "kb.txt"))
    train2 = load_metaqa(data_dir, 2, "train", limit=250, seed=1)
    train3 = load_metaqa(data_dir, 3, "train", limit=250, seed=2)
    seqs = [s for it in train2 + train3 if (s := qtype_to_relations(it.qtype, it.hop))]
    trans = estimate_transition_prior(kg, seqs, alpha=1.0, weight=0.30, pos_weight=0.35)
    guide = JointPrior(LocalSemanticGuide(kg), trans, pos_weight=0.8, trans_weight=0.8)
    qa = HybridKGQA(kg, guide, lam=0.5, tau=0.5, use_contrastive=True)
    if calibrator_path and os.path.exists(calibrator_path):
        import json
        from .features import PlattCalibrator
        qa.calibrator = PlattCalibrator.from_dict(json.load(open(calibrator_path, encoding="utf-8")))
    else:
        dev = (sample_by_qtype(load_metaqa(data_dir, 2, "dev"), 25, seed=11)
               + sample_by_qtype(load_metaqa(data_dir, 3, "dev"), 25, seed=12))
        qa.fit(dev, method="hybrid", budget=120)
        qa.tune_threshold(dev, method="hybrid", budget=120)
    return kg, guide, qa


def main():
    ap = argparse.ArgumentParser(description="HybridKGQA 命令行演示")
    ap.add_argument("--data", default="data/MetaQA")
    ap.add_argument("--question", required=True, help='问题，用 [实体] 标注主题实体')
    ap.add_argument("--hops", type=int, default=2)
    ap.add_argument("--budget", type=int, default=120)
    ap.add_argument("--calibrator", default="results/calibrator.json")
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()
    kg, guide, qa = build_system(args.data, args.calibrator)
    item = parse_question_line(f"{args.question}\t", 0, args.hops)
    if item is None:
        print("问题格式错误：请用 [实体] 标注主题实体")
        sys.exit(1)
    res = qa.answer(item, method="hybrid", budget=args.budget, top_show=args.top)
    print("=" * 72)
    print("问题:", res.question, f"({res.hop}-hop)")
    print("预期答案类型:", res.expected_type)
    print("-" * 72)
    if res.abstained:
        print("答案: 【证据不足，拒绝作答】")
    else:
        print("答案:", "；".join(res.answers[:20]) + (" ..." if len(res.answers) > 20 else ""))
    print(f"置信度: {res.confidence:.3f}    搜索单元消耗: {res.expansions}")
    print("-" * 72)
    print("候选路径模式 (Top-%d):" % len(res.candidates))
    for i, c in enumerate(res.candidates, 1):
        print(f"  [{i}] {' -> '.join(c['relseq'])}")
        print(f"      概率={c['prob']:.3f} 重排分={c['score']:.3f} 间隔={c['margin']:+.3f} "
              f"来源={','.join(c['sources'])} 路径数={c['n_paths']} 终点数={c['n_endpoints']}")
        ev = qa.evidence(c)
        if ev:
            print("      证据: " + " ; ".join(ev[:4]))
    print("=" * 72)


if __name__ == "__main__":
    main()
