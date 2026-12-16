# 00_Current_State.md — 当前状态

<!-- 最后更新：2026-12-16（新任务：Shakespeare + LSTM 的 DPFLA 适配，正式队列运行中） -->
<!-- ⚠️ 本文件会过期。与 01_Facts.md 冲突时，以 01_Facts.md 的实测数据为准 -->

## 当前任务（2026-12-16 起）：Shakespeare + LSTM

- 分支 `feat/shakespeare-lstm-dpfla`；数据集 Shakespeare20（20 客户端，seed=0 抽样）；模型 `LSTMNet(80→512, 2 层)`；50 轮。
- **分支策略（2026-12-16 用户定稿）**：`main` / `dev` 保持 `738eb08` 的“刚完工、最简洁”状态，**不合并本任务**；Shakespeare 仅作为额外顺带跑的任务，全部改动只留在 `feat/shakespeare-lstm-dpfla` 分支。
- 矩阵：**S1 干净 → FedAvgClean（普通 LSTM，无防御，上限参考）**；**S2 标签翻转 30% → DPFLA**（恶意 ID `[1,8,10,17,18,19]`，shift=40）。不加无防御对照。
- 实测单轮 ≈133s（客户端训练 125s + DPFLA 打分 1.9s + 全局评估 6.3s），50 轮 ≈1.9h/条，两条 ≈3.8h。
- 数据全部在 `/root/autodl-tmp/data/{shakespeare,shakespeare20}`；仓库内只放符号链接。
- 计划与口径见 `09_Shakespeare_LSTM_Plan.md`。

## 前序项目（已完工）：VisDrone + YOLO 的 DPFLA

**DPFLA**：联邦学习投毒防御项目，落地场景 **VisDrone + YOLO26s** 目标检测（历史阶段为 YOLOv8m/v8s）。

- 原目标（无攻击联邦基线 mAP@0.5 ≥ 32%）→ ✅ **已超额**：**v8m @1280 跑满 25 轮 → 峰值 47.64%（R13）、平台 ≈47%**（见 `01_Facts.md` §1c）。
- **项目状态（2026-12-16）：已完工。** VisDrone 26s 九条矩阵全部合格：MinMax DPFLA **35.40**（领先 FedAvg +6.12 / MKrum +19.57 / NormClip +6.61）；标签翻转 DPFLA **35.30**（领先 FedAvg +3.41 / MKrum +1.21 / NormClip +3.50）。CIFAR 除 05 NormClip 峰值 +1.01 未达 +2、按用户决定暂按收录通过外，其余 8 条合格；分布式 26s 可用性 PASS（50/50 轮，mAP 13.72% 不作结论）。
- **归档快照**：分支 `archive/2026-12-16-project-complete` 已更新到清理后的最终提交；tag `project-complete-20261216` 保留清理前完整状态（aed21e9），新增 tag `project-complete-20261216-clean` 指向清理后状态。两者均已推送 origin。
- **仓库清理（2026-12-16 完成）**：删除 `checkpoints/`、`docs/`、`FedAIoT-main/`、`refs/`、`logs_3/`、`logs_screen/`、`logs_dist_smoke/`、`cache/`、`runs/`、`dist_run/`、`queue*/`、旧 `run-test` 历史方法脚本与旧 `scripts` supervisor；保留核心代码、`MEMORY/`、`log/`、`tb/`、`logs_dist_full/`（含 26s 原始分布式日志，已纳入 git）、`orthogonal_matrices/`（DPFLA 复现缓存）。复现方式见 `run-test/README.md` 与 `log/README.md`。

## 高层路线（2026-10-23 用户定稿 → 详见 `08_Roadmap.md`）

1. **P1 CIFAR10 有攻防 ≥65%**：✅ **已达标（2026-10-23 实测）** —— 标签翻转 **70.00%**、高斯 **67.99–69.50%**（ResNet18CIFAR / 15 轮 / 不放大）。
2. **P2 DPFLA 审计**：✅ 已确认 **SVD + KMeans 都在用，k=2（固定）**，详见 `08_Roadmap.md` §3。
3. **P3 对比 Multi-Krum / Trimmed-Mean**：✅ **已达标** —— CIFAR 15 轮（MinMax：DPFLA 69.25%，末5 +37.90/+13.43）与 50 轮全量复核均通过；VisDrone 50 轮全量两条攻击线均满足“领先两防御 ≥1”（MinMax 38.36 / IPM 38.32）。50 轮数据见本页「最新进度（2026-11-02）」表与 `01_Facts.md` §8。
4. **P4 分布式改造**：✅ **可用性验证已完成** —— CIFAR 10 端 × 50 轮 PASS（last 69.98）；VisDrone 10 端 × 50 轮完成 **42/50** 后因 12h 超时中断（R42 server 36.53%，无 checkpoint），最新提交已把超时提到 18h，待复跑。分布式只做可用性验证，不用于 accuracy/mAP 对比。

## 最新进度（2026-11-02，50 轮全量）★

**非分布式 18/18 全部跑满 50 轮**（CIFAR 9 + VisDrone 9），主口径末 5 轮均值；完整数据见 `01_Facts.md` §8，归档索引见 `log/README.md`。

| 数据集 / 攻击 | 基线 | FedAvg | **DPFLA** | Multi-Krum | Trimmed-Mean |
|---|---:|---:|---:|---:|---:|
| CIFAR 标签翻转 M5（48 step） | 73.74 | 55.66 | **70.25** | 67.52 | 66.85 |
| CIFAR MinMax（24 step） | 71.24 | 56.58 | **68.12** | 17.77 | 49.51 |
| VisDrone MinMax（12 step） | 39.65 | 30.23 | **38.36** | 14.09 | 28.12 |
| VisDrone IPM（12 step） | 39.65 | 35.87 | **38.32** | 26.17 | 32.55 |

- 末 5 轮：CIFAR 标签线 DPFLA 领先 MKrum **+2.88**、TMean **+6.08**；MinMax 线 **+47.96 / +18.71**；VisDrone MinMax **+23.99 / +10.15**、IPM **+12.44 / +5.91**。
- ⚠️ **口径**：CIFAR 标签线为 **M5 全类循环 + 48 step/轮**、基线 73.74；MinMax 线为 **24 step/轮**、基线 71.24，两线不可直接横比。VisDrone 为 **12 step/轮**（50×12=600 step ≈ 历史 5 轮），基线 39.65 低于历史 5 轮 45.08 / 25 轮 47.64，**不可与 15/25 轮口径直接比较**。
- 分布式（只验证可用性，不作指标结论）：CIFAR 10 端 × 50 轮 **PASS**（last 69.98）；VisDrone **42/50** 因 12h orchestrator 超时中断（R42 server 36.53%），已把超时提到 18h，待复跑。

## 当前主任务（2026-11-09 起）：YOLO26s 迁移 ★

- **背景**：课题落地场景是**边缘终端**；YOLOv8m 在边缘设备上做联邦训练不现实，必须换成更轻的模型。用户 2026-11-09 明确：**优先 YOLO26s**（比 YOLOv8s 更小、算力更低、VisDrone 公开 mAP50 更高）；YOLOv8s 仅作为 YOLO26s 集成失败时的备选。
- **快照**：YOLOv8m 阶段成果已封存到只读分支 **`archive/2026-11-09-yolov8m-complete`**（`4f6866c`），不再修改。
- **开源核验（2026-11-09）**：YOLO26 于 2026-01-14 由 Ultralytics 发布，**AGPL-3.0 + Enterprise**；本地 `ultralytics 8.4.50` 已含 `yolo26.yaml`；`yolo26s.pt` 已下载到项目根（19.48MB）。【实测】80 类 10,009,784 参数；24 层、Detect 在 layer 23、`reg_max=1, end2end=True`；换 10 类头后 9,955,604 参数；1280/BS1 前向+反传通过（E2ELoss，GPU reserved ≈0.66GB）。
- **硬性要求**：VisDrone 检测实验使用 **YOLO26s**；CIFAR10 仍用 `ResNet18CIFAR`。
- **必须继续达标的目标**（沿用此前定稿）：
  1. VisDrone 无攻击联邦基线 mAP@0.5 **≥32%**。
  2. VisDrone 在 MinMax / IPM 两条攻击线下，DPFLA **≥35%**，且比 Multi-Krum / Trimmed-Mean **高 ≥1%**。
  3. CIFAR10 回归目标不变：有攻防 **≥65%**，DPFLA 比 Multi-Krum / Trimmed-Mean **高 ≥2%**。
- **主硬门槛**：VisDrone **攻击 + DPFLA ≥35%**。因 DPFLA 在攻击下通常比无攻击基线低约 **1.2 点**，Phase 1 的无攻击基线**预门槛设为 ≥36.2%**；达不到先调训练配方，不进入攻击矩阵。CIFAR 65% 当前有 3–5 点余量，不是瓶颈。
- **约束**：恶意率仍固定 30%、IID、不放大梯度、单变量；不复用 v8m/v8s 的数值结论，必须重跑 YOLO26s 自己的基线/攻击/防御矩阵。
- **计划**：见 `MEMORY/10_YOLO26s_Plan.md`；**Phase 0 已完成（2026-11-09）**——代码参数化 + 1280 端到端冒烟通过：基线 R1 5.06%、MinMax+DPFLA R1 5.03%（1 轮×1 epoch，仅链路验证），攻击/DPFLA/评估均无 KeyError/NaN/OOM。
- **Phase 2 MinMax 线（2026-11-09）**：**YOLO26s 11×3 + LR1e-3 + MinMax + DPFLA：R10=35.23%、R11=35.69% → 攻击 + DPFLA ≥35% 已达成**（基线 R10=36.02，仅低 0.79；恶意端权重 0.020，无 NaN/OOM）。日志/TB 已入库。
- **攻击规则变更（2026-11-13 用户定稿）**：CIFAR10 与 VisDrone **都必须支持两类攻击，标签翻转必须包含**；**VisDrone 舍弃 IPM**，两类攻击改为 **标签翻转 + MinMax**。20:33 用户再次更新：**停止基线，直接做部分标签翻转筛选**，每条上限 50 轮；先 5 轮筛策略，候选 10–11 轮，必要时 50 轮；确认达不到“DPFLA 比 MKrum/TMean 高 ≥1%”就停止换策略。22:42 再次更新：筛选顺序 **DPFLA → TMean → MKrum**；若 DPFLA 对 TMean 不达标（<TMean+1 或 <30）**跳过 MKrum 直接换下一个类数**；`FL_FLIP_RATIO` 固定 1.0，翻转类数 **1→2→3→4**；四种都不行才考虑替换 TMean。**one_class / two_class 均判定不通过（DPFLA 30.63 / 30.58 vs TMean 30.84 / 30.78，未领先 ≥1）→ 均跳过 MKrum。**
- **2026-11-14 06:25 配方变更（用户要求，便于展示）**：后续改用**小步多轮**：**20 轮 × 1 epoch、LR 8e-4**（训练量≈旧 5×3），目标 **R20 ≈ 旧 R5（≈30.6）**；判定点改为 R20，门槛不变。checkpoint 带 `_r20x1` 后缀；通过者续到 50 轮展示 ≥35 曲线。
- **2026-11-14 10:48 标签翻转筛选终止（用户指令）**：1→4 类全部试完，DPFLA R20 = 30.63 / 30.58 / 30.68 / 30.58；TMean = 30.84 / 30.78 / 30.74（four_class 仅 R1–R2 即中止）。**全部差距 −0.2 ~ −0.06，无 pattern 通过**。根因：TMean 的 `trim_ratio` 默认=恶意率 0.30，10 端每端裁 3，正好裁掉 3 个攻击者，结构上近似最优；调参/换类数无解。
- **下一步（2026-11-14 20:22 用户定稿）**：TMean 已弃用，当前只测 **FoolsGold**；每个防御按 **one_class（42 轮）→ full_cycle（40 轮）** 顺序，跑完一个立即与 DPFLA 同轮比较；one_class 通过则跳过 full_cycle；DPFLA 只跑 one_class（R42=35.03），full_cycle 不跑 DPFLA，用 one_class R42=35.03 作代理基准。FoolsGold 不行后再逐个本地化下一个防御（NormClip → FLDetector → FLAME），同样先 one_class 后 full_cycle，不提前做。
- **2026-11-14 22:34 自动队列扩展（已撤回）**：NormClip 曾接入 `DEFENSES`，但用户 22:36 定稿：**FoolsGold full_cycle 跑完即停，不自动跑 NormClip**；NormClip 留到后续。队列只保留 FoolsGold。FoolsGold full_cycle 因意外关机停在 R12，已从 checkpoint 续跑 R13。
- **2026-11-15 00:37 队列最终结果**：FoolsGold one_class R42=**35.32** vs DPFLA 35.03 → **FAIL**（lead −0.29）；FoolsGold full_cycle R40=**0.84** vs DPFLA one_class 代理 35.03 → **PASS**（lead +34.19）；队列选中 FoolsGold 并退出。**注意：full_cycle 0.84% 是攻击本身几乎打崩模型，不是 FoolsGold 有效的证据；该 PASS 仅按用户指定的代理口径成立，不能与 one_class 的 FAIL 混为一谈。**
- **2026-11-16 诊断：FoolsGold full_cycle 0.84% 的直接原因**：**FoolsGold 权重退化**——每轮一个恶意客户端权重 **1.0**，其余（含全部诚实端）**0.0**；R40 日志示例：Bad 1.0 / Bad 0.0 / Bad 0.0 / Good 全 0。IID 下诚实端余弦相似度也高，full_cycle 又让 3 个恶意更新高度相似，max-similarity 归一化饱和，聚合退化为“单恶意客户端”；模型每轮被该客户端的循环错标更新覆盖，mAP 因此塌到 0.84%（test loss 400+）。**这是 FoolsGold 在 IID + full_cycle 下的失效，不是攻击太强或日志错误；该 full_cycle PASS 不能作为有效防御结果。** 同攻击 one_class 的结论仍是 FoolsGold 35.32 > DPFLA 35.03，不满足领先 ≥1。
- **2026-11-24 FoolsGold + four_class 40×1 完成**：R40=**33.95%**、末5=**34.14%**、末10=33.83%、best=34.72%（R39），总耗时 201.2 min，无 NaN/OOM。按 DPFLA one_class 代理 35.03：**R40 领先 +1.08（≥1），末5 领先 +0.89（<1）** → **单轮口径 PASS、末5 主口径 FAIL（差 0.11）**，属门槛边缘。checkpoint `checkpoints/label_flip_four_class_foolsgold_r20x1.pt` 已保存。
- **2026-11-25 用户决定：放弃 FoolsGold**，下一个待测防御 = **NormClip**（脚本已本地化）；随后依次 **FLDetector → FLAME**。FoolsGold 的四类结果保留为“门槛边缘”证据，不再补 full_cycle 等臂。
- **对照结构澄清（2026-11-25）**：方案要求 **两个防御对照** 与 DPFLA 比较。**MKrum 已固定为第 1 个**（无需再找，但需补 YOLO26s r20x1 的 four_class / MinMax 当前口径数据）；**第 2 个**原为 TMean，因标签翻转上结构性太强（`trim_ratio`=恶意率，正好裁掉 3 个攻击者）而待替换，候选顺序 **NormClip → FLDetector → FLAME**。
- **2026-11-25 断点到位**：从 `origin/dev` 的 `f47dd3f` 拉取并放入 `checkpoints/`——**one_class R42=35.03**（116MB）/ **two_class R41=35.04**（77MB），均 `model_family=26, size=s`、50 轮计划、含 DPFLA 状态，可续跑；**没有 four_class 断点**。
- **2026-11-25 实验计划（用户定稿）**：MinMax 改用 **40 轮 ×1 epoch / LR8e-4**（总训练量≈旧 11×3 的 30 epoch，`FL_STOP_MAP=35` 到 35 停）。
  1. **DPFLA + MinMax**：跑到首次 ≥35 停，checkpoint 可续；
  2. **NormClip + MinMax**：同口径，跑到 DPFLA 停止的同一轮数，比较峰值，DPFLA 需领先 ≥1；
  3. 若通过 → **NormClip + two_class 标签翻转**（41 轮，对齐 DPFLA two_class R41=35.04），再比峰值；领先 ≥1 则选 NormClip；若 two_class 峰值 >34.04（不达标）→ **NormClip + full_cycle 41 轮**，再比峰值；
  4. **2026-11-25 追加（优先）**：NormClip full_cycle 跑完后，**把 MinMax 下 DPFLA 与 NormClip 都补到 50 轮**，比较 50 轮峰值；若 DPFLA 领先 ≥1 → **NormClip full_cycle 与 DPFLA full_cycle 都补到 50 轮**，做同轮峰值比较；两条都符合则最终选 **NormClip**；
  5. FLDetector 兜底暂缓（仅在上述 50 轮复核不通过时再由用户决定）。
  - **执行状态（2026-11-25 21:35 停止）**：用户要求今天先停，supervisor/训练已停止。**DPFLA MinMax：R43=35.04%（peak 35.04）**；**NormClip MinMax：43 轮 peak 27.95，领先 +7.09 PASS**；**NormClip full_cycle：41 轮 peak 30.72，lead +4.32 PASS**；**NormClip two_class 已舍弃**。Phase 5a 停在 R43（未完成 R44）。有效断点：`minmax_DPFLA_r20x1.pt`（R43）/ `minmax_normclip_r20x1.pt`（R43）/ `label_flip_full_cycle_normclip_r20x1.pt`（R41）。**已提交并推送 dev：`f5b2706`（LFS 3 个断点，1.4GB）。**
  - **Phase 5 最终结果（2026-12-01 完成）**：supervisor 07:58 重启并续跑，四段全部跑满 50 轮——
    - **MinMax 50**：DPFLA **35.40%**（R49，末5 35.17）vs NormClip **28.79%**（R50）→ **lead +6.61 PASS**；
    - **full_cycle 50**：DPFLA **35.30%**（R50，末5 35.14，R42 首次 ≥35）vs NormClip **31.80%**（R49）→ **lead +3.50 PASS**；
    - 两条线 DPFLA 均 **≥35** 且领先 ≥1 → **NormClip 选为第 2 个防御对照**；`defense_plan_state.json` 为 `status=done, selected=normclip`。明细见 `01_Facts.md` §12.6。
    - 产物：4 个 50 轮 checkpoint；日志/TB 已按“合并到最新时间戳”规则合并（详见 §12.6 与 `03_History.md` 2026-12-01）。
    - **日志归档（2026-12-01）**：`log/visdrone` 保持 9 行矩阵——IPM 位改为标签翻转、TMean 由 NormClip 替换；IPM 4 条 + v8m 2 条 + 碎片日志/TB 全部归档到 `/root/dpfla_archive_20261201/`（未删除，提交前可删），清单见 `05_Environment.md` §7。06/08（标签翻转 FedAvg/MKrum）待 26s 跑后补。
- **矩阵补齐与分布式补跑（2026-12-12/13，已完成）**：`scripts/matrix_fill_supervisor.py` 串行执行 8 条（CIFAR NormClip 2 → VisDrone 5 → 分布式 1），**8/8 完成、无失败**。VisDrone 九条全部 26s；明细见 `01_Facts.md` §12.7 与 `log/README.md`。
  - **VisDrone MinMax**：DPFLA **35.40**；领先 FedAvg 29.28 **+6.12**、MKrum 15.83 **+19.57**、NormClip 28.79 **+6.61**。
  - **VisDrone 标签翻转 full_cycle**：DPFLA **35.30**；领先 FedAvg 31.89 **+3.41**、MKrum 34.09 **+1.21**、NormClip 31.80 **+3.50**（MKrum 最紧，仍 ≥1）。
  - **CIFAR NormClip**：05 peak **69.48**（DPFLA 70.49，+1.01；末5 +1.57）；09 peak 56.86（DPFLA 68.12，+11.26）。05 未达 +2，按用户决定暂按“收录通过”处理。
  - **分布式 26s**：50/50 轮、每轮 10 client、无报错 → 可用性 PASS；沿用旧 12 step/轮，peak 13.72%，**不作 mAP 结论**。
  - 产物：5 个新 checkpoint；`log/visdrone` 九条 26s（06 两段拼接）；`tb/` 与 `/root/tf-logs/` 各 29 个正式 run（VisDrone 9 + 分布式 11 + CIFAR 9），06 TB 已合并 1–50。
- **代码改造清单（已完成）**：`yolo_wrapper`（family/换头/E2ELoss/device）、`model.py`、`DPFLA`（动态 layer22/23）、`fl_core`（评估子进程/TB family/每轮 checkpoint）、`server`（全实验自动 checkpoint）、分布式 CLI、50 轮队列、VisDrone 入口默认值、标签翻转 pattern 参数化 + MKrum/TMean 入口、CIFAR flip_ratio 修复。历史 v8m/v8s 复现需显式 `YOLO_MODEL_FAMILY=8`。

## 历史进度（2026-10-23，15/5 轮口径）

| 项 | 状态 |
|---|---|
| CIFAR10 P1 | ✅ 标签 70.00 / 高斯 67.99–69.50（≥65）|
| CIFAR10 P3 | ✅ **MinMax 15 轮：DPFLA 69.25 vs MKrum 29.19 / TMean 57.01**（末5 +37.90/+13.43）；标签线 +3.00/+2.1~2.2；高斯线已不作为 +2 依据（04_Retracted R13）|
| DPFLA 算法 | ✅ 四处增强 + **协同重复检测**（相对距离 <0.01 → 权重 0.02）|
| 攻击实现 | ✅ `attack_alg/server_attacks.py`：MinMax / IPM / ALIE / SignFlipping（服务端注入），CIFAR + VisDrone 共用；`FL_IPM_SCALE` / `FL_ALIE_ZMAX` 可调 |
| VisDrone（MinMax） | ✅ DPFLA **43.85** / FedAvg **41.17** / TMean **40.17** / MKrum **29.30**（均 5 轮）→ DPFLA 领先 TMean +3.68、MKrum +14.55 |
| VisDrone（SignFlipping） | ⚠️ 四臂完成：DPFLA **43.37** / MKrum **42.91** / TMean 39.46 / FedAvg 35.05 → **仅领先 MKrum +0.46（<1，未达标）**，不能作为第二攻击 |
| VisDrone（IPM） | ✅ 四臂完成：DPFLA **43.93** / TMean **41.46** / MKrum **34.88** / FedAvg 42.85 → 领先 **+2.47 / +9.05**，达标 |
| ALIE（备选） | DPFLA 5 轮 43.87；探针 TMean 18.59 / MKrum 18.10（伤害仅约 2 点，力度偏低）|
| VisDrone 验收 | ✅ **MinMax 与 IPM 两条攻击线均满足：DPFLA 领先 TMean/MKrum ≥1%，且 DPFLA ≥35%** |
| 攻击组合 | CIFAR = 标签反转 + MinMax；**VisDrone = MinMax + IPM**；高斯、SignFlipping 已排除 |
| TB 对照 | VisDrone 共 10 个目录：9 条最终 + 基线前 5 轮切片 `..._20261021_1421_first5`（21.21/37.05/41.44/43.82/45.08）|
| 存档分支（只读） | ✅ `archive/2026-10-27-full`（`dba6888`，含 yolo 权重/cache/runs）/ `archive/2026-10-27-lean`（`61119a0`，去掉 FedAIoT-main、refs、死代码）—— 均已推 GitHub，**不再修改** |
| 本地 zip 备份 | ✅ `/root/chashaobao/data.zip`（2.2G，原始数据）/ `/root/chashaobao/DPFLA-master.zip`（366M，含 .git）|
| 下一篇 | ✅ **50 轮全量已完成（2026-11-02）**：非分布式 18/18、分布式 CIFAR 50/50 PASS、VisDrone 42/50（超时，待 18h 复跑）；见上方新表与 `01_Facts.md` §8/§9。本表其余行为 2026-10-23 历史快照。 |
| dev 推送 | ✅ 见 `git log origin/dev -1`；存档与 zip 流程已入 `06_Git_Workflow.md` |

## 进度快照（2026-10-17）

| 项 | 状态 |
|---|---|
| VisDrone 基线 | ✅ **47.64%**（R13；R25 45.73%；v8m @1280 / BS=16 / AMP，**25 轮已跑满**；R1–R5 与旧 5 轮逐位一致）|
| VisDrone 攻击+无防御 | 🟢 **② 已达标**：高斯 **σ=0.02** 跑满 10 轮，**R10 32.37%**（基线同期 **47.22%**，**−14.85**），R4–R10 稳定在 27–32% → **可用攻击档**（已归档 `log/visdrone/02_...`）；标签翻转线仍为 −6 点稳态偏移 |
| VisDrone 攻击+DPFLA | ✅ **5 轮探针已完成**（2026-10-23，5 轮：R1–R5 = 21.16/35.97/41.11/43.04/43.79，基线同期 21.21/37.05/41.44/43.82/45.08 → 平均 −0.71）；后续 50 轮全量见上方新表 |
| MNIST / CIFAR10 | ✅ MNIST 三份齐全；**CIFAR10 已换 ResNet18CIFAR 新口径**（旧 CNN 产物已删，数值见 `01_Facts` §5b；新结果见 §5c）|
| 日志归档 | ✅ 新建 `log/`（只放合格日志；原始日志在 `logs_3/`）|

## 本阶段任务：VisDrone 攻击/防御三实验

> 以下为 2026-10-23 的 5/15 轮口径命令，保留作复现参考；50 轮全量入口与结果见 `09_Full_Run_Plan.md` 与上方新表。

**统一口径（必须与基线一致，否则不可比）**：`v8m` + `imgsz=1280` + `BS=16` + `AMP` + 10 客户端 + **攻击率 30%（=3 个恶意客户端）** + IID。

```bash
cd /root/chashaobao/DPFLA-master      # 确认在 dev 分支

COMMON="YOLO_MODEL_SIZE=m FL_IMG_SIZE=1280 FL_TRAIN_BATCH_SIZE=16 FL_AMP=1 FL_TEST_BATCH_SIZE=64 FL_DATALOADER_WORKERS=4"

# ① 基线（已完成，如需复现）
./scripts/run_fl_tmux.sh run_no_attack_baseline       $COMMON

# ② 有攻击 + 无防御（FedAvg）—— 预期 mAP 明显下降
./scripts/run_fl_tmux.sh run_no_defense_label_flipping $COMMON FL_MALICIOUS_RATE=0.3

# ③ 有攻击 + DPFLA 防御 —— 预期接近基线
./scripts/run_fl_tmux.sh run_dpfla_label_flipping      $COMMON FL_MALICIOUS_RATE=0.3
```

- 观测：`tmux attach -t fl`（Ctrl-b d 脱离）／`tail -f logs_3/visdrone/<新日志>`
- 攻击设置：**多标签反转**（映射随实验递进，②③ 同用同一映射；当前为全类循环 `{i:(i+1)%10}`）；**行为率 100%**；30% 恶意客户端（3 个）
- ⚠️ **攻击强度主杠杆 = `FL_GRADIENT_SCALE`**（[client.py:522-543](file:///root/chashaobao/DPFLA-master/federated_learning/client.py#L522-L543)，**代码默认 15**：上传前把恶意客户端的权重 delta 放大 15×；**代码默认值不要改**，用环境变量覆盖）
- `FL_FLIP_RATIO` 只控制投毒**数量**（默认 1.0 = 全翻源类；<1 只翻一部分）
  - 2026-10-14 实测：默认 ×15 → **R1 即崩**（mAP 0.00%、测试损失 9412/10866，远超未训练的 902）；且把 `flip_ratio` 从 1.0 降到 0.1 **完全无效** → 见 `04_Retracted.md` R10 / R11
  - **实验②已跑结果**（详见 `01_Facts.md` §1d）：×15 → R1 崩到 0%（损失 9412/10866）；×1 单标签 → R1 19.88%、R4 43.24%（基线 43.82%）几乎无效；**多标签递进（覆盖 34.3%→83.5%→100%）→ R1 17.53→16.47→15.09，且全类循环仅 R2 下探 27.23 后 R3 回弹 35.45 → 纯映射已饱和**
  - ✅ **高斯线已定档（2026-10-21）**：σ=0.005 无效、σ=0.05 崩、**σ=0.02 可用**（10 轮 R10 32.37%，基线同期 47.22%，−14.85）。→ **下一步：用该口径跑 ③ DPFLA 防御**（`run_dpfla_*` 同映射/同 σ，验证防御能否拉回接近基线）。口径固定：v8m@1280 / **恶意率 30%（任务硬要求不可调）** / 行为率 100% / 不放大。
  - 标签翻转线若继续，「仅改映射」已满（覆盖面 100% / 行为率 1.0 / `FL_FLIP_RATIO` 1.0），需换 `FL_GRADIENT_SCALE=2~3`（×1 降 6 点 / ×15 崩，跨度大）。
- **产出后**：达标即复制进 `log/visdrone/02_...` 与 `03_...`，并更新 `log/README.md` 索引

## 关键上下文（新会话必读）

1. **环境**：两台 autodl 主机交替用（新机 4090 48G / 20 核 / **90G 内存**；老机 4080S 32G / 12 核 / **62G 内存**）。**跑 GPU 必须非沙箱**。详见 `05_Environment.md` §1。
2. **路径**：VisDrone 路径**唯一来源是 `server.py:98-100`**（恒为 `/root/autodl-tmp/data/visdrone`），与 `data/images|labels` 无关。
3. **代码基线口径**：FedAvgM / 梯度裁剪均 env 门控、**默认关**；`FL_IMG_SIZE` 默认 640。
4. **已完成里程碑**：32% → 35.92%（1024/v8s，R15）→ **47.64%**（1280/v8m，R13 峰值；25 轮平台 ≈47%）。两次都**非单变量**，若要写进论文需补归因臂。
5. **"换聚合模型"已证伪**（`04_Retracted.md` R1）；**轮数增加已排除**（曲线已收敛）。

## 已知未决 / 风险（2026-12-02）

- ✅ **标签翻转线防御对照已定（2026-12-01）**：NormClip 为第 2 个防御（full_cycle 50：DPFLA 35.30 vs 31.80，+3.50）。TMean 结构性不可胜、FoolsGold 已放弃、FLDetector/FLAME 暂缓。
- ✅ **26s 九条矩阵数据已补齐（2026-12-13）**：01/02/04/06/08 均完成 50 轮，Multi-Krum 两条、无攻击基线、两条 FedAvg 均有 checkpoint/TB/日志；旧“数据缺失”问题关闭。详见 `01_Facts.md` §12.7。
- ✅ **VisDrone 分布式 26s 可用性 PASS（2026-12-13）**：50/50 轮、每轮 10 client、无 Traceback；峰值 13.72%、末5 13.60%。因沿用旧 v8m 的 **12 step/轮**，26s 欠拟合，**仅作可用性结论，不作 mAP 结论**。若要让分布式也到 ~35，需改 41 step/轮（1 epoch）重跑，预计 15–25h（取决于是否保留 11 条 client 评估）。
- ⚠️ **VisDrone 单机 26s r20×1 与旧 v8m/12-step 口径不可横比**：现矩阵为 1 epoch/轮、LR8e-4、50 轮；旧 12-step 数值仅作历史参考。
- ⚠️ **CIFAR 两条攻击线基线不同**：标签线为 M5 + 48 step/轮（基线 73.74），MinMax 线为 24 step/轮（基线 71.24），跨线比较必须先对齐口径。
- ⚠️ **47.64% 归因仍未做**：历史 25 轮基线同时改了模型(s→m)+分辨率(1024→1280)+batch(32→16)，无法单独归因；且无集中式 oracle @1280 外部参照。
- ⚠️ [fl_core.py](file:///root/chashaobao/DPFLA-master/federated_learning/fl_core.py#L199-L202) 评估权重的类别名第 5/6 位写反（truck/tricycle 对调）——不影响 mAP 数值，仅影响按类读数，待修。
- 训练循环仍为手写版：缺 EMA / warmup / 原生增强（AMP 已有，默认关）。

## 铁律

1. **单变量**：一次只改一个变量（`03_History.md` / `04_Retracted.md` 教训）。
2. **不手搓**：优先用原生/现成实现；大改前先调研并出清单。
3. **落库**：实验结论先写 `01_Facts.md` 再推 dev；`logs_3/` 原始日志**也入库**（2026-10-16 用户要求，见 `06_Git_Workflow.md`）。
4. 硬约束见 `05_Environment.md` §冻结红线（DPFLA=SVD+KMeans；指标=YOLO 原生 val mAP@0.5；聚合 float32）。
5. **开关审计**：做防御测试时若同时开了 **DP 与高斯攻击**开关，必须先核实两者**不是同一段代码路径**（2026-10-20 用户要求）。
6. **恶意客户端比例固定 30%**（项目任务要求，2026-10-21 用户明确）：**不要再建议/询问调高恶意占比**（如 30%→50%），攻击强度只能从映射 / 放大 / 加噪 / 攻击范式等方向调。
7. **轮数按当前阶段计划执行**：2026-10-23 的“15 轮上限”已不适用于 YOLO26s 阶段；标签翻转筛选为 20×1（r20×1），候选续跑 42/50 轮，50 轮全量为历史口径。
