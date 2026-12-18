# HybridKGQA：知识图谱多跳推理的混合路径搜索与幻觉抑制

面向知识图谱多跳问答（KGQA）的混合推理框架：**语义引导的 A\* 搜索 + 蒙特卡洛树搜索（MCTS）+ 遗传算法（GA）** 三阶段路径搜索，配合 **小样本特征校准**、**对比式证据重排** 与 **拒答机制**，在有限搜索预算内给出可溯源、可校准置信度的答案。

- 论文：《面向知识图谱多跳推理的混合路径搜索与幻觉抑制方法》
- 数据集：MetaQA（vanilla 与 NTM 改写，2-hop / 3-hop）
- 依赖：Python ≥ 3.10，`numpy`（绘图另需 `matplotlib`），Web 演示与测试仅用标准库

---

## 1. 方法概览

```
问题 q + 主题实体 e0 + 跳数 k
        │
        ▼
联合先验 S ∈ R^{k×R}  =  语义引导器（线索锚点对齐 / LLM 后端）
                       × 结构先验（小样本位置边际 + 关系转移）
        │
        ├─► ① A* 召回：语义代价 c_j(r)=1−S[j][r] + 一致启发式，束宽剪枝
        ├─► ② MCTS 深挖：PUCT 选择 + 先验引导模拟 + 无监督回报
        └─► ③ GA 重组：路径级交叉（共享实体拼接 / 关系序列交叉并修复）+ 变异
        │
        ▼
候选池（按关系序列聚合，含支撑路径与三元组证据）
        │
        ▼
14 维特征 → 小样本 Platt 校准（默认 50 个 dev 问题）→ 对比式难负例间隔重排
        │
        ▼
Top-1 路径模式置信度 ≥ τ ？ ── 是 ─► 精确枚举该模式的终点集合（附证据路径）
                            └─ 否 ─► 拒答（证据不足）
```

### 代码结构

```
kg-hybrid-rag/
├── src/kgrag/
│   ├── kg.py            知识图谱存储、双向邻接索引、实体类型推断、路径实现（带缓存）
│   ├── data.py          MetaQA 读取、qtype → 关系序列映射、分层抽样
│   ├── semantic.py      词法语义引导器（锚点对齐）、JointPrior 联合先验、LLM 后端、失效模拟
│   ├── astar.py         语义代价 A*（beam + 每个关系序列限流）
│   ├── mcts.py          PUCT 引导的蒙特卡洛树搜索
│   ├── ga.py            路径级遗传算法（交叉 / 变异 / 修复）
│   ├── baselines.py     语义贪心、语义束搜索
│   ├── hybrid.py        三阶段预算调度与候选池合并
│   ├── features.py      14 维特征、Platt 校准（IRLS）、温度缩放、ECE
│   ├── contrastive.py   难负例对比间隔重排、拒答选择
│   ├── pipeline.py      HybridKGQA 端到端流水线
│   ├── evaluate.py      指标与评测循环
│   └── cli.py           命令行演示
├── app/server.py        前端 + 后台 Web 演示（标准库 HTTP 服务）
├── scripts/
│   ├── download_metaqa.py  下载并解压 MetaQA 到 data/MetaQA
│   ├── run_experiments.py  一键复现 E1–E6 全部实验
│   └── make_figures.py     生成论文全部配图与校准器文件
├── tests/test_kgrag.py  单元测试（unittest）
├── results/             实验输出（e1_main.json … e6_cases.json、calibrator.json）
├── docs/figures/        论文配图
└── data/                MetaQA 数据（已随仓库提供，见 .gitignore 说明）
```

> 说明：`data/` 已加入 `.gitignore`，不随仓库提交（约 73 MB）。克隆仓库后先运行 `python scripts/download_metaqa.py` 获取 MetaQA（kb.txt、2/3-hop vanilla 与 NTM 测试集、dev 集及 qtype 文件），再运行后续命令。

## 2. 快速开始

```bash
pip install -r requirements.txt          # numpy（绘图再加 matplotlib）
pip install -e .                         # 以可编辑方式安装 kgrag，注册 python -m kgrag.cli 与 hybridkgqa 命令

# 0) 一键演示（录屏用）：[1/3] 命令行推理 → [2/3] 启动 Web 并自动打开浏览器 → 回车 → [3/3] 单元测试
python scripts/demo.py --play
# Windows 下若 `python` 指向微软商店占位程序（敲命令没反应），直接运行 demo.bat（会自动寻找本机 Python）
demo.bat

# 1) 命令行演示（问题中用 [实体] 标注主题实体）
python -m kgrag.cli --question "who directed the movies starred by [John Krasinski]" --hops 2
python -m kgrag.cli --question "the films that share actors with the film [Creepshow] were in which languages" --hops 3

# 首次使用先下载数据（约 44 MB 压缩包，解压出 73 MB 数据）
python scripts/download_metaqa.py --out data/MetaQA

# 2) Web 演示（前端 + 后台，默认 http://127.0.0.1:7860）
python app/server.py --port 7860

# 3) 单元测试
python -m unittest discover -s tests -v

# 4) 复现全部实验（约 2–3 分钟，500 题/设置）
python scripts/run_experiments.py --data data/MetaQA --out results --n-main 500

# 5) 重新生成配图与校准器
python scripts/make_figures.py --data data/MetaQA --results results --out docs/figures
```

> 命令行与 Web 演示默认读取 `results/calibrator.json`（由 `make_figures.py` 生成）；若文件不存在，会在启动时用 dev 集现拟合一个校准器。

## 3. 主要实验结果（MetaQA，500 题/设置，预算 120）

| 方法 | vanilla 2-hop F1 | vanilla 3-hop F1 | NTM 2-hop F1 | NTM 2-hop R@K | NTM 3-hop F1 | NTM 3-hop R@K | 平均搜索单元 |
|---|---|---|---|---|---|---|---|
| 贪心 | 1.000 | 0.950 | 0.890 | 0.932 | 0.825 | 0.878 | 2 / 3 |
| 束搜索 | 0.977 | 0.825 | 0.881 | 0.974 | 0.710 | 0.816 | 4 / 15 |
| A* | 0.990 | 0.870 | 0.891 | 0.990 | 0.760 | 0.880 | 5 / 24 |
| MCTS | 0.996 | 0.888 | 0.849 | 0.960 | 0.759 | 0.828 | 120 / 120 |
| 遗传算法 | 1.000 | 0.950 | 0.903 | 0.932 | 0.822 | 0.858 | 116 / 125 |
| **混合框架** | **1.000** | 0.931 | **0.903** | **1.000** | 0.802 | **0.948** | 81 / 100 |

- **候选召回（R@K）**：混合框架在四个设置下均为最高（NTM 2/3-hop 为 1.000 / 0.948）。
- **先验失效压力测试**（词法先验以概率 p 置为均匀分布）：p=0.5 时混合框架 F1=0.649，贪心 0.485、MCTS 0.370、A* 0.645、束搜索 0.585；p=1.0 时混合框架 F1=0.475、R@K=0.859。
- **小样本校准**：仅 50 个标注问题，候选级 ECE 由 0.143 / 0.235 降至 0.054 / 0.060；n 从 20 增至 200，ECE 持续下降（0.107→0.069，0.087→0.051）。
- **拒答**：覆盖率由 99.5% 降至 92.2% 时，已回答问题错误率由 10.2% 降至 6.0%。
- **消融**：去掉 A* 或 GA 分别使 NTM 3-hop 的 R@K 由 0.948 降至 0.884 / 0.898；去掉结构先验使 3-hop F1 由 0.802 降至 0.781。

完整数值见 `results/*.json`，论文表 2–表 6。

## 4. 数据与许可

- 知识图谱与问答数据：MetaQA（Zhang et al., AAAI 2018），遵循 CC 许可，见 `data/MetaQA/LICENSE.txt`。
- 代码：MIT License。

## 5. 引用

```
Zhang Y, Dai H, Kozareva Z, et al. Variational reasoning for question answering with knowledge graph[C]//AAAI, 2018.
```
