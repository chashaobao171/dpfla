# 09_Shakespeare_LSTM_Plan.md — Shakespeare + LSTM 的 DPFLA 验证计划

<!-- 创建：2026-12-16 -->
<!-- 目标：在 Shakespeare 数据集上只跑 DPFLA 本算法，不再跑对比算法；基础模型换成 LSTM。 -->

## 0. 结论先行

- `origin/PFLlib` 是旧项目快照分支，里面带一个完整的 `PFLlib/` 目录：
  - 已带 LEAF Shakespeare 原始 JSON（train 63M / test 6.2M，118 个客户端）
  - 已带 `generate_Shakespeare.py`
  - 已带 `LSTMNet` / `BiLSTM_TextClassification`
  - **没有 DPFLA**，需要把当前 `dev` 的 `federated_learning/fl_algorithm/DPFLA.py` 移植成 PFLlib 的 server 端算法
- 不建议直接 merge `origin/PFLlib`：该分支基于旧项目状态，会把已清理的 `FedAIoT-main/`、`docs/`、checkpoints、旧脚本等重新带回来。
- 正确做法：从当前 `main`（738eb08）开新分支，只把 `origin/PFLlib:PFLlib/` 目录取进来。

## 1. 分支与目录

- [ ] 从 `main` 创建 `feat/shakespeare-lstm-dpfla`
- [ ] 只导入 PFLlib 子目录：
  ```bash
  git switch -c feat/shakespeare-lstm-dpfla main
  git checkout origin/PFLlib -- PFLlib
  ```
- [ ] 目录约定：
  - 代码：`PFLlib/system/`
  - 数据生成：`PFLlib/dataset/`
  - 原始数据：`PFLlib/dataset/utils/LEAF/data/shakespeare/`
  - 输出：`log/shakespeare/`、`tb/`、`/root/tf-logs/`（沿用现有日志规范）

## 2. 数据准备（用户无需下载）

> **硬规则（2026-12-16 用户确认）**：Shakespeare 原始数据、生成的 `.npz`、subset 全部放 **`/root/autodl-tmp/data/`**，利用数据盘快速读写；仓库内只放符号链接，禁止把大数据集放回 overlay 根盘。

- [ ] 直接使用分支内已有的 LEAF JSON，不下载外网数据。
- [ ] 原始 JSON 复制到数据盘：
  ```bash
  mkdir -p /root/autodl-tmp/data/shakespeare/raw
  cp -r PFLlib/dataset/utils/LEAF/data/shakespeare/data/* /root/autodl-tmp/data/shakespeare/raw/
  ```
- [ ] 生成 PFLlib 格式（输出直接指向数据盘）：
  ```bash
  cd PFLlib/dataset
  python generate_Shakespeare.py --out_dir /root/autodl-tmp/data/shakespeare
  ```
  若脚本暂不支持 `--out_dir`，先生成到 `PFLlib/dataset/Shakespeare`，再整体 `mv` 到 `/root/autodl-tmp/data/shakespeare`，最后放符号链接：
  ```bash
  ln -s /root/autodl-tmp/data/shakespeare PFLlib/dataset/Shakespeare
  ```
- [ ] **20 客户端子集**（用户定稿）：
  - 从 118 个说话人中按 `seed=0` 随机抽 20 个，重新编号为 `0..19`
  - 输出到 `/root/autodl-tmp/data/shakespeare20/{train,test}/`
  - 符号链接：`ln -s /root/autodl-tmp/data/shakespeare20 PFLlib/dataset/Shakespeare20`
  - 训练时用 `-data Shakespeare20 -nc 20`
- [ ] 校验：
  - 全量：train/test 各 118 个文件；子集：各 20 个
  - `x` 为字符索引序列，`y` 为下一个字符标签
  - 标签范围 0–79（`NUM_LETTERS=80`）
- [ ] **兼容补丁**：当前环境没有 `torchtext`，而 `dataset/utils/language_utils.py` 顶层 import 了它。Shakespeare 实际不用 tokenizer，改为 lazy import / try-except，避免为它安装已停止维护的 torchtext。
- [ ] 若以后换机器且分支里没有 LEAF JSON，再执行：
  ```bash
  git checkout origin/PFLlib -- PFLlib/dataset/utils/LEAF/data/shakespeare
  ```
  或从 LEAF 官方仓库下载相同文件。

## 3. 模型与训练参数

- [ ] 使用 PFLlib 自带 `LSTMNet`：
  - `-m LSTM`
  - `-vs 80`（vocab_size）
  - `-nb 80`（num_classes）
  - `-fd 512`（hidden_dim）
  - `-ml 200`（max_len，占位，Shakespeare 实际按序列长度 pack）
- [ ] 默认训练参数（与 PFLlib 一致，先不做额外调参）：
  - `-lbs 10`：batch size
  - `-ls 1`：local epochs
  - `-lr 0.005`：SGD 学习率
  - `-jr 1.0`：每轮全客户端参与
  - `-gr 50`：先跑 50 轮
  - `-dev cuda`
- [ ] 客户端数（用户定稿）：**20 个随机客户端**（从 118 个中按 seed 0 抽样并重新编号），训练命令用 `-nc 20`；118 全量只作为可选敏感性实验。

## 4. DPFLA 移植

- [ ] 新增 `PFLlib/system/flcore/servers/serverdpfla.py`：
  - 继承 `Server`
  - 每轮收集 `uploaded_models`
  - 调用 `DPFLA.score(...)` 计算客户端权重
  - 用 DPFLA 权重替代 FedAvg 的样本数权重做聚合
- [ ] 适配 LSTM：
  - `model_name='LSTM'`
  - 分类器层为 `fc.weight` / `fc.bias`（shape `[80, 512]` / `[80]`）
  - 优先复用当前 DPFLA 的 **SVD + KMeans** 主路径；验证集评分作为 fallback
- [ ] 新增 `PFLlib/system/flcore/clients/clientdpfla.py`（或直接复用 `clientAVG`）：
  - 保持 PFLlib 的 `train()` / `set_parameters()` 接口
  - 增加恶意客户端标记和标签翻转入口
- [ ] 标签翻转攻击（仅用于攻击实验）：
  - 恶意比例 `--malicious_ratio 0.3`
  - 恶意客户端 ID 固定（seed 决定），例如 `[0, 3, 6]`
  - 翻转规则：`y' = (y + 40) % 80`（可配置 `--flip_shift`）
  - 仅训练 batch 翻转，测试集保持干净
- [ ] 在 `PFLlib/system/main.py` 注册：
  - `-algo DPFLA`
  - 新增参数：`--malicious_ratio`、`--attack_type`、`--flip_shift`、`--seed`
- [ ] 日志：
  - 每轮保存 test accuracy / train loss
  - 保存每轮 DPFLA 权重/异常分数（CSV/JSON）
  - 写入 `log/shakespeare/`，TB 写入 `tb/` 与 `/root/tf-logs/`

## 5. 实验矩阵（用户 2026-12-16 定稿）

| 编号 | 场景 | 聚合 | 客户端 | 恶意比例 | 轮数 | 目的 |
|---|---|---|---|---|---|---|
| S1 | 干净 Shakespeare | **FedAvg（普通 LSTM，无防御）** | 20 | 0% | 50 | 无攻击上限参考 |
| S2 | 标签翻转 | **DPFLA** | 20 | 30% | 50 | 主实验：攻击下 DPFLA 表现 |

> **口径说明（回答用户疑问）**：S1/S2 只是场景编号，S1=干净、S2=标签翻转 30%。
> 用户质疑“干净场景不需要 DPFLA，基础 LSTM 就够”，实测支持该判断：clean 冒烟中 DPFLA 的 SVD+KMeans 把 2 个诚实客户端（10、18）权重压到 0.006（正常 ~0.055），属于误杀。
> 因此 **S1 改成普通 LSTM + 样本数加权 FedAvg**（`-algo FedAvgClean`，与 DPFLA 共用数据/客户端/全局评估管线，只换聚合）。
> 用户明确 **不加攻击场景的无防御对照**，S2 只跑 DPFLA。报告中结论限定为“DPFLA 在攻击下的绝对表现”，不写“优于 FedAvg”。

- 不跑 FedAvg / MKrum / NormClip 等对比算法（S1 的 FedAvg 是无攻击上限参考，不是对比算法）。
- 每个设置先跑 seed 0；时间允许再补 seed 1/2。
- 若 50 轮曲线末 10 轮仍在涨（>1%），再议续跑 100 轮。

## 5b. 实测单轮耗时与完成时间预测（2026-12-16，RTX 4080 SUPER 32GB）

分段计时（20 客户端、`-lbs 10`、`-ls 1`、50 轮）：

| 阶段 | 耗时 |
|---|---|
| 20 个客户端本地训练 | 125.0 s |
| DPFLA SVD+KMeans 打分 + 聚合 | 1.9 s |
| 全局测试集评估（缓存 + batch 256） | 6.3 s |
| **单轮合计** | **133.2 s** |

- 评估原来 53 s（每客户端逐个 80 类 AUC + batch 10），已改为测试集缓存 + 大 batch，降到 6.3 s；**只影响评测，不影响训练协议**。
- **50 轮 ≈ 1.9 小时/条**；S1 + S2 共 2 条 ≈ **3.8 小时**。
- 主瓶颈是客户端本地训练（占 94%）；如需提速只能改 `-lbs`（10→32/64）或 `-fd`，但会偏离 PFLlib 的 Shakespeare 默认口径，暂不改。

## 6. 交付物

- `PFLlib/results/`：`Shakespeare20_*_goal_0.h5`（每轮 acc/loss）+ `Shakespeare20_DPFLA_goal_0_scores.json`（每轮 DPFLA 权重）
- `log/shakespeare/S1_clean_fedavg/`、`S2_label_flip_dpfla/`：stdout 训练日志
- `MEMORY/01_Facts.md` / `03_History.md`：新增 Shakespeare 结果段
- 新分支 `feat/shakespeare-lstm-dpfla` 提交并推送；完成后更新快照分支
- 默认不保存 checkpoint（与 2026-12-16 清理口径一致）；`models/` 只保留最后一个

## 7. 验收标准（2026-12-16 已全部达成）

- [x] `generate_Shakespeare.py` 成功生成 118×2 个 `.npz`，并派生 20 客户端子集；标签 0–79
- [x] 1 轮 smoke test（DPFLA，20 客户端）无 shape/dtype 错误，accuracy > 1.25%（80 类随机）
- [x] S1（FedAvgClean，干净）跑满 50 轮：R50 **48.06%**、末5 47.77%
- [x] S2（DPFLA，标签翻转 30%）跑满 50 轮：R50 **37.66%**、末5 37.18%；恶意端 R10 起权重 0.0015 vs 诚实 0.0708
- [x] 所有结果只涉及 DPFLA（外加 S1 的无攻击 FedAvg 上限参考），不出现对比算法结论

## 8. 风险与备注

- PFLlib 是较旧代码；当前 `numpy 2.2.6` 可能与其推荐 `numpy<2` 不完全兼容。若报错，优先建独立 conda 环境（`numpy<2`），不改主环境。
- DPFLA 原为视觉模型调参；LSTM 的 `fc.weight` 只有 80×512，SVD/KMeans 的聚类形态可能不同，需先看 S1 的权重分布再决定是否调整。
- Shakespeare 是天然 non-IID（按说话人切分）；20 个随机客户端与 118 全量客户端的结果可能差异较大，报告中必须写清楚客户端选择方式。
- 该项目只跑 DPFLA，没有 FedAvg 对照，因此不能做“优于某算法”的结论；只能报告 DPFLA 在 Shakespeare 上的绝对表现与攻击前后变化。
