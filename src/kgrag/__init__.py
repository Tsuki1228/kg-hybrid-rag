"""HybridKGQA: 知识图谱多跳推理的混合路径搜索与幻觉抑制框架.

模块一览
--------
kg         知识图谱存储、邻接索引与实体类型推断
data       MetaQA 数据集读取
semantic   语义引导器（本地词法-转移先验实现 + 可选 LLM 后端）
astar      语义引导的 A* 路径搜索
mcts       语义引导的蒙特卡洛树搜索
ga         遗传算法路径优化
hybrid     A* -> MCTS -> GA 混合调度与候选池
features   路径模式特征抽取与小样本逻辑校准
contrastive 对比式证据重排与拒答
pipeline   端到端问答流水线
evaluate   评测指标与实验运行器
"""

__version__ = "1.0.0"
