"""生成论文配图（读取 results/*.json 与真实运行结果）.

用法::

    python scripts/make_figures.py --data data/MetaQA --results results --out docs/figures
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9

C = {"navy": "#1f3a5f", "blue": "#2f6fb0", "teal": "#2a9d8f", "orange": "#e76f51",
     "gold": "#e9c46a", "gray": "#8d99ae", "red": "#c0392b", "green": "#2d6a4f"}



def save_rgb_png(fig, out: str, dpi: int = 220):
    """以纯 RGB（无 alpha）8 位 PNG 保存，避免部分 Office/PDF 渲染器把透明通道渲染异常."""
    import io, struct, zlib
    import matplotlib.image as mpimg
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white", dpi=dpi)
    buf.seek(0)
    img = mpimg.imread(buf)
    arr = (np.clip(img[..., :3], 0, 1) * 255 + 0.5).astype(np.uint8)
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    open(out, "wb").write(png)


# ---------------------------------------------------------------------------
def fig_framework(out: str):
    fig, ax = plt.subplots(figsize=(7.4, 3.9), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#ffffff", ec=C["navy"], fs=8.2, bold=False, tc="#1f2430"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2",
                           fc=fc, ec=ec, lw=1.1, zorder=2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color=tc, zorder=3, linespacing=1.35)

    def arrow(x1, y1, x2, y2, color=C["navy"], style="-|>", ls="-", lw=1.2, rad=0.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=10,
                                     lw=lw, color=color, linestyle=ls,
                                     connectionstyle=f"arc3,rad={rad}", zorder=1))

    # 输入
    box(1, 22, 12, 10, "问题 q\n主题实体 e0\n跳数 k", fc="#eef3fa", bold=True)
    # 联合先验
    box(17, 30, 20, 20, "", fc="#f3f7fc")
    ax.text(27, 47.2, "联合先验 S（k×R）", ha="center", fontsize=8.4, fontweight="bold", color=C["navy"])
    box(18.5, 38.5, 17, 6.2, "语义引导器\n线索锚点对齐 / LLM 后端", fc="#ffffff", ec=C["blue"], fs=7.6)
    box(18.5, 31.2, 17, 5.8, "结构先验（小样本）\n位置边际 + 关系转移", fc="#ffffff", ec=C["blue"], fs=7.6)
    ax.text(27, 36.6, "×", ha="center", fontsize=10, color=C["navy"], fontweight="bold")

    # 搜索模块
    box(41, 36.5, 20, 7.2, "① A* 召回\n语义代价 + 一致启发式", fc="#eaf4ef", ec=C["green"], fs=7.8)
    box(41, 26.2, 20, 7.2, "② MCTS 深挖\nPUCT 先验引导模拟", fc="#eaf4ef", ec=C["green"], fs=7.8)
    box(41, 15.9, 20, 7.2, "③ 遗传算法重组\n交叉 / 变异 / 修复", fc="#eaf4ef", ec=C["green"], fs=7.8)
    arrow(13.3, 29, 16.8, 36, rad=-0.15)
    arrow(37.2, 40, 40.8, 40)
    arrow(37.2, 30, 40.8, 29.8)
    arrow(37.2, 20, 40.8, 19.5)
    arrow(51, 36.3, 51, 33.6)
    arrow(51, 26.0, 51, 23.3)

    # 候选池
    box(64.5, 21, 13, 18, "候选池\n按关系序列\n聚合去重\n路径模式 × 支撑路径", fc="#fdf6e3", ec=C["gold"], fs=7.6, bold=False)
    arrow(61.2, 40, 64.2, 33)
    arrow(61.2, 29.8, 64.2, 30)
    arrow(61.2, 19.5, 64.2, 26)

    # 打分
    box(80.5, 36.5, 18, 7.2, "14 维特征抽取\n语义/结构/共识/支撑", fc="#fdeee9", ec=C["orange"], fs=7.8)
    box(80.5, 26.2, 18, 7.2, "小样本校准\n逻辑回归 + 温度缩放", fc="#fdeee9", ec=C["orange"], fs=7.8)
    box(80.5, 15.9, 18, 7.2, "对比证据重排\n难负例间隔 + 拒答", fc="#fdeee9", ec=C["orange"], fs=7.8)
    arrow(77.7, 33, 80.2, 39.5)
    arrow(89.5, 36.3, 89.5, 33.6)
    arrow(89.5, 26.0, 89.5, 23.3)
    # 输出
    box(80.5, 3.0, 18, 8.6, "答案集合 + 置信度\n证据路径 / 拒答", fc="#eef3fa", bold=True)
    arrow(89.5, 15.7, 89.5, 11.8)

    # 校准拟合箭头（小样本 dev）
    box(41, 3.0, 20, 8.6, "少量标注问题（dev）\n50 题 → 校准器 / 阈值", fc="#f3f0fa", ec="#6d5bd0", fs=7.6)
    arrow(61.2, 7.3, 80.2, 28.5, color="#6d5bd0", ls="--", rad=-0.25, lw=1.1)
    ax.text(65.5, 8.2, "小样本拟合", fontsize=7.4, color="#6d5bd0")

    ax.text(50, 52.5, "", fontsize=1)
    plt.tight_layout(pad=0.2)
    save_rgb_png(fig, out)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_main(res: dict, out: str):
    methods = ["greedy", "beam", "astar", "mcts", "ga", "hybrid"]
    names = {"greedy": "贪心", "beam": "束搜索", "astar": "A*", "mcts": "MCTS", "ga": "遗传算法", "hybrid": "混合框架"}
    colors = [C["gray"], "#b8c0cc", C["blue"], C["teal"], C["gold"], C["orange"]]
    sets = [("ntm_2hop", "NTM 2-hop"), ("ntm_3hop", "NTM 3-hop")]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), dpi=220, sharey=True)
    for ax, (key, title) in zip(axes, sets):
        x = np.arange(len(methods))
        f1 = [res[m]["sets"][key]["f1"] for m in methods]
        rk = [res[m]["sets"][key]["recall_k"] for m in methods]
        ax.bar(x - 0.19, f1, width=0.36, color=[c for c in colors], alpha=0.95, label="F1")
        ax.bar(x + 0.19, rk, width=0.36, color=[c for c in colors], alpha=0.45, hatch="//",
               edgecolor="#555555", linewidth=0.4, label="Recall@K")
        for xi, (a, b) in enumerate(zip(f1, rk)):
            ax.text(xi - 0.19, a + 0.012, f"{a:.2f}", ha="center", fontsize=6.4, color="#333333")
            ax.text(xi + 0.19, b + 0.012, f"{b:.2f}", ha="center", fontsize=6.4, color="#333333")
        ax.set_xticks(x)
        ax.set_xticklabels([names[m] for m in methods], fontsize=7.6)
        ax.set_title(title, fontsize=9, color=C["navy"])
        ax.set_ylim(0.40, 1.08)
        ax.grid(axis="y", ls=":", lw=0.6, color="#cccccc")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("得分", fontsize=8.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.14))
    plt.tight_layout(pad=0.4)
    save_rgb_png(fig, out)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_budget(res: dict, out: str):
    methods = ["astar", "mcts", "ga", "hybrid"]
    names = {"astar": "A*", "mcts": "MCTS", "ga": "遗传算法", "hybrid": "混合框架"}
    colors = {"astar": C["blue"], "mcts": C["teal"], "ga": C["gold"], "hybrid": C["orange"]}
    budgets = sorted(int(b) for b in res.keys())
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), dpi=220, sharey=True)
    for ax, (key, title) in zip(axes, [("ntm_2hop", "NTM 2-hop"), ("ntm_3hop", "NTM 3-hop")]):
        for m in methods:
            ys = [res[str(b)][m][key]["recall_k"] for b in budgets]
            ax.plot(budgets, ys, marker="o", ms=4, lw=1.6, color=colors[m], label=names[m])
        g = [res[str(b)]["greedy"][key]["recall_k"] for b in budgets]
        ax.plot(budgets, g, ls="--", lw=1.1, color=C["gray"], label="贪心（固定）")
        ax.set_xscale("log", base=2)
        ax.set_xticks(budgets)
        ax.set_xticklabels([str(b) for b in budgets])
        ax.set_xlabel("搜索预算（单元）", fontsize=8.5)
        ax.set_title(title, fontsize=9, color=C["navy"])
        ax.grid(ls=":", lw=0.6, color="#cccccc")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Recall@K", fontsize=8.5)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.06))
    plt.tight_layout(pad=0.4)
    save_rgb_png(fig, out)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_calibration(rel: dict, rc: dict, out: str):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), dpi=220)
    ax = axes[0]
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#999999", label="理想校准")
    for key, name, col, mk in [("raw", "校准前（启发式分数）", C["gray"], "s"),
                               ("calibrated", "校准后（Platt + 温度缩放）", C["orange"], "o")]:
        bins = np.array(rel[key]["conf"])
        acc = np.array(rel[key]["acc"])
        ax.plot(bins, acc, marker=mk, ms=4, lw=1.5, color=col, label=f"{name}  ECE={rel[key]['ece']:.3f}")
    ax.set_xlabel("预测置信度", fontsize=8.5)
    ax.set_ylabel("实际正确率", fontsize=8.5)
    ax.set_title("(a) 可靠性曲线（NTM 2/3-hop 合并）", fontsize=8.8, color=C["navy"])
    ax.legend(fontsize=6.8, frameon=False, loc="upper left")
    ax.grid(ls=":", lw=0.6, color="#cccccc")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    ax = axes[1]
    for key, name, col in [("hybrid", "混合框架 + 校准", C["orange"]), ("greedy", "贪心 + 校准", C["gray"])]:
        cov = [x["coverage"] for x in rc[key]]
        err = [x["error_among_answered"] for x in rc[key]]
        ax.plot(cov, err, marker="o", ms=3, lw=1.5, color=col, label=name)
    ax.set_xlabel("覆盖率（作答比例）", fontsize=8.5)
    ax.set_ylabel("已回答问题中的错误率", fontsize=8.5)
    ax.set_title("(b) 风险–覆盖率曲线", fontsize=8.8, color=C["navy"])
    ax.invert_xaxis()
    ax.legend(fontsize=6.8, frameon=False)
    ax.grid(ls=":", lw=0.6, color="#cccccc")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    plt.tight_layout(pad=0.4)
    save_rgb_png(fig, out, dpi=190)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_stress(res: dict, out: str):
    methods = ["greedy", "beam", "astar", "mcts", "hybrid"]
    names = {"greedy": "贪心", "beam": "束搜索", "astar": "A*", "mcts": "MCTS", "hybrid": "混合框架"}
    colors = {"greedy": C["gray"], "beam": "#b8c0cc", "astar": C["blue"], "mcts": C["teal"], "hybrid": C["orange"]}
    ps = sorted(float(p) for p in res.keys())
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), dpi=220, sharey=True)
    for ax, metric, title in [(axes[0], "f1", "(a) F1"), (axes[1], "recall_k", "(b) Recall@K")]:
        for m in methods:
            ys = [res[str(p)][m][metric] for p in ps]
            ax.plot(ps, ys, marker="o", ms=4, lw=1.6 if m == "hybrid" else 1.2,
                    color=colors[m], label=names[m])
        ax.set_xlabel("词法先验失效概率 p", fontsize=8.5)
        ax.set_title(title, fontsize=8.8, color=C["navy"])
        ax.grid(ls=":", lw=0.6, color="#cccccc")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("得分", fontsize=8.5)
    axes[1].legend(fontsize=7, loc="lower left", frameon=False)
    plt.tight_layout(pad=0.4)
    save_rgb_png(fig, out)
    plt.close(fig)


# ---------------------------------------------------------------------------
def compute_reliability(data_dir: str, n_per_hop: int = 500):
    from kgrag.data import load_metaqa, parse_question_line, qtype_to_relations, sample_by_qtype
    from kgrag.features import expected_calibration_error
    from kgrag.kg import KnowledgeGraph
    from kgrag.evaluate import evaluate_method
    from kgrag.pipeline import HybridKGQA
    from kgrag.semantic import JointPrior, LocalSemanticGuide, estimate_transition_prior

    kg = KnowledgeGraph.from_kb_file(os.path.join(data_dir, "kb.txt"))
    train2 = load_metaqa(data_dir, 2, "train", limit=250, seed=1)
    train3 = load_metaqa(data_dir, 3, "train", limit=250, seed=2)
    seqs = [s for it in train2 + train3 if (s := qtype_to_relations(it.qtype, it.hop))]
    trans = estimate_transition_prior(kg, seqs, alpha=1.0, weight=0.30, pos_weight=0.35)
    guide = JointPrior(LocalSemanticGuide(kg), trans, pos_weight=0.8, trans_weight=0.8)
    dev = (sample_by_qtype(load_metaqa(data_dir, 2, "dev"), 25, seed=11)
           + sample_by_qtype(load_metaqa(data_dir, 3, "dev"), 25, seed=12))
    qa = HybridKGQA(kg, guide, lam=0.5, tau=0.05)
    qa.fit(dev, method="hybrid", budget=120)

    def load_ntm(hop):
        qt = [l.strip() for l in open(os.path.join(data_dir, f"{hop}-hop", "qa_test_qtype.txt"), encoding="utf-8")]
        items = []
        with open(os.path.join(data_dir, f"{hop}-hop", "ntm", "qa_test.txt"), encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                it = parse_question_line(line, i, hop, qt[i] if i < len(qt) else "")
                if it is not None:
                    items.append(it)
        return sample_by_qtype(items, n_per_hop, seed=0)

    items = load_ntm(2) + load_ntm(3)
    r_cal = evaluate_method(kg, items, "hybrid", budget=120, calibrator=qa.calibrator, tau=0.05,
                            use_contrastive=True, guide=guide, collect=True)
    r_raw = evaluate_method(kg, items, "hybrid", budget=120, calibrator=None, tau=0.5, lam=0.0,
                            use_contrastive=False, guide=guide, collect=True)

    def bins_of(records):
        p = np.array([x["prob"] for x in records])
        y = np.array([x["y"] for x in records])
        edges = np.linspace(0, 1, 11)
        conf, acc = [], []
        for i in range(10):
            m = (p > edges[i]) & (p <= edges[i + 1]) if i > 0 else (p >= edges[i]) & (p <= edges[i + 1])
            if m.sum() >= 5:
                conf.append(float(p[m].mean()))
                acc.append(float(y[m].mean()))
        return {"conf": conf, "acc": acc, "ece": expected_calibration_error(y, p), "n": int(len(y))}

    rel = {"raw": bins_of(r_raw["probs"]), "calibrated": bins_of(r_cal["probs"])}
    return rel, qa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "MetaQA"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "figures"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    R = lambda name: json.load(open(os.path.join(args.results, name), encoding="utf-8"))
    fig_framework(os.path.join(args.out, "fig1_framework.png"))
    fig_main(R("e1_main.json"), os.path.join(args.out, "fig2_main.png"))
    fig_budget(R("e2_budget.json"), os.path.join(args.out, "fig3_budget.png"))
    rel, qa = compute_reliability(args.data)
    json.dump(rel, open(os.path.join(args.results, "reliability.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(qa.calibrator.to_dict(), open(os.path.join(args.results, "calibrator.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    fig_calibration(rel, R("e4_calibration.json")["risk_coverage"], os.path.join(args.out, "fig4_calibration.png"))
    fig_stress(R("e5_stress.json"), os.path.join(args.out, "fig5_stress.png"))
    # 同步导出 JPEG（论文排版使用；Pillow 为可选依赖）
    try:
        from PIL import Image
        for name in ("fig1_framework", "fig2_main", "fig3_budget", "fig4_calibration", "fig5_stress"):
            png = os.path.join(args.out, name + ".png")
            Image.open(png).convert("RGB").save(os.path.join(args.out, name + ".jpg"), "JPEG", quality=95, subsampling=0)
    except Exception as exc:  # pragma: no cover
        print("skip jpg export:", exc)
    print("figures saved to", args.out)


if __name__ == "__main__":
    main()
