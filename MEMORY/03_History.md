# 03_History.md — 时间线（改动与回退）

<!-- 最后更新：2026-12-16（新任务：Shakespeare + LSTM 的 DPFLA 适配，正式队列启动） -->
<!-- 追加式：新事件加在最上方。回退/证伪的事件保留，不删除。 -->
<!-- 结论性判断请以 01_Facts.md 为准；本文件只记"做了什么、结果如何"。 -->

## 2026-12-16（下午）— 新任务：Shakespeare + LSTM

- **TB 处理（晚）**：两条跑完后从 h5/scores 回填 TB；网页 `/root/tf-logs` 原 29 条整体移到 `/root/tf-logs_archive_20261216/`，网页只留 2 条 Shakespeare；仓库 `tb/` 新增 `tb/shakespeare20/` 两条。为后续运行新增 `flcore/servers/tbwriter.py`（纯标准库 TFRecord Event 写入，不 import tensorboard，避免 2GB 内存上限下 OOM），`serverdpfla` 每轮写 `test_acc`/`train_loss`，DPFLA 另写恶意/诚实端平均权重；入口参数 `--tb_logdir`、`--run_tag`。

- **分支**：`feat/shakespeare-lstm-dpfla`，从 `main` 738eb08 起，只取 `origin/PFLlib` 的 `PFLlib/` 目录。
- **数据落盘**：LEAF Shakespeare 原始 JSON → `/root/autodl-tmp/data/shakespeare/raw`；`generate_Shakespeare.py` 生成 118×2 个 `.npz`（78M）；`prepare_shakespeare20.py` 按 seed=0 抽 20 客户端（ID `[108,49,97,113,53,5,33,65,62,51,117,100,106,38,61,45,74,114,116,27]`）→ `/root/autodl-tmp/data/shakespeare20/`（2.7M）；仓库内仅符号链接 `PFLlib/dataset/Shakespeare{,20}`。
- **兼容补丁**：`language_utils.py` 的 `torchtext` 顶层 import 改 lazy（环境无 torchtext）；`main.py` 只 import FedAvg / DPFLA / FedAvgClean，删除 `MemReporter`（依赖 `calmsize`）。
- **移植 DPFLA**：`dpfla_core.py`（复制 `federated_learning/fl_algorithm/DPFLA.py`，`orthogonal_matrices` 走符号链接）；`clientdpfla.py`（恶意标记 + `y=(y+shift)%num_classes`）；`serverdpfla.py`（SVD+KMeans 打分 → 加权聚合）。
- **新增干净基线**：`serverclean.py` 的 `FedAvgClean(DPFLA)`，只把聚合换成样本数加权，数据/客户端/评估管线与 DPFLA 完全一致。
- **决策（用户）**：S1 干净场景用普通 LSTM + FedAvg（实测 clean 下 DPFLA 会把诚实客户端 10/18 权重压到 0.006，属实误杀，印证"干净不需要 DPFLA"）；S2 标签翻转 30% 只跑 DPFLA，**不加无防御对照**。
- **评估提速**：`serverdpfla.evaluate` 改为测试集缓存 + batch 256；单轮评估 53s → 6.3s（仅评测，不动训练协议）。
- **实测单轮**：客户端训练 125–131s + DPFLA 打分 1.9s + 评估 6.3s ≈ **133s**；50 轮 ≈ 1.9h/条，两条 ≈ 3.8h。
- **正式队列启动（09:46）**：S2（DPFLA，恶意 ID `[1,8,10,17,18,19]`，flip_shift=40）→ S1（FedAvgClean）；日志写入 `log/shakespeare/`。

## 2026-12-16

- **项目完工确认**：用户确认任务已彻底完工。最终状态见 `00_Current_State.md` / `01_Facts.md` §12.7；VisDrone 26s 九条全部合格，CIFAR 05 NormClip 的 +2 门槛按用户决定暂挂，分布式 26s 仅可用性结论。
- **保存归档快照**：在完工记录提交上创建分支 `archive/2026-12-16-project-complete` 与 tag `project-complete-20261216`，推送 origin；后续清理以该快照为回退点，不修改快照本身。
- **仓库清理完成**：删除 `checkpoints/`（9.9G）、`docs/`、`FedAIoT-main/`、`refs/`、`logs_3/`、`logs_screen/`、`logs_dist_smoke/`、`cache/`、`runs/`、`dist_run/`、`queue*/`、旧 `run-test` 历史方法脚本与旧 `scripts` supervisor；保留核心代码、`MEMORY/`、`log/`、`tb/`、`logs_dist_full/`、`orthogonal_matrices/`、`yolo26s.pt`。分布式 26s 原始日志已通过 `.gitignore` 例外纳入 `logs_dist_full/` 并提交。
- **快照更新**：`archive/2026-12-16-project-complete` 分支更新到清理后提交；新增 tag `project-complete-20261216-clean`；原 tag `project-complete-20261216` 保留清理前完整状态（aed21e9）。

## 2026-12-13

- **06 标签翻转 FedAvg 完成（12-12 22:11）**：50 轮 peak **31.89**、末5 29.56、R50 28.12。
- **08 标签翻转 MKrum 完成（12-13 01:40）**：50 轮 peak **34.09**、末5 33.59、R50 34.09；DPFLA 35.30 → 领先 **+1.21 peak / +1.55 末5**（≥1，矩阵最紧）。
- **分布式 26s 完成（01:40–11:29）**：50/50 轮、每轮 10 client、无 Traceback → 可用性 PASS；peak **13.72%**、末5 13.60%。沿用旧 v8m 12 step/轮，26s 欠拟合，**mAP 不作结论**。
- **队列 8/8 完成、无失败**：CIFAR NormClip 2 + VisDrone 5 + 分布式 1；state `logs_screen/matrix_fill_state.json` 为 `done`。
- **日志归档**：`log/visdrone` 补入 01/02/04/06/08 的 26s 日志（06 由 18:38+21:45 两段拼接），旧 v8m 01/02/04 移至 `/root/dpfla_archive_20261213/log_visdrone_v8m/`；CIFAR 05/09 由 TMean 换为 NormClip 日志，旧 TMean 两条移至 `log_cifar10_tmean/`。
- **TB 归档**：`tb/` 与 `/root/tf-logs/` 各保留 29 个正式 run（VisDrone 26s 9 + 分布式 11 + CIFAR 9）；06 两段 event 合并为 1–50 单文件；旧 v8m/FoolsGold/TMean/探针 64 个目录移至 `/root/dpfla_archive_20261213/tf_logs_old_20261213/`，06 旧 event 移至 `tb_06_segments/`。
- **文档**：`log/README.md`、`01_Facts.md` §12.7、`00_Current_State.md` 已同步；CIFAR 05 NormClip 按用户决定暂按收录通过。

## 2026-12-12

- **log 矩阵逐行核对**：CIFAR 9 条缺 2（05/09 的 TMean→NormClip），VisDrone 9 条缺 5（01/02/04 仍 v8m，06/08 为空），合计 **7 条**待跑；03/05/07/09 与 CIFAR 其余 7 条均已有结果。
- **自动队列 `scripts/matrix_fill_supervisor.py`**：7 条串行（CIFAR 2 → VisDrone 5），每条独立 checkpoint + `FL_RESUME=1`，支持崩溃/重启后续跑；`--dry-run` 可查看计划与断点状态。静态预估总时长 ≈21.4h。
- **分布式 50 轮暂缓**：模型已换 26s，旧 v8m 42/50 作废，后续按 26s 口径从头复跑，不进入本轮队列。
- **checkpoints LFS 规则补齐**：fedavg / mkrum / baseline / cifar10_r50 新产物纳入 LFS。
- **CIFAR 05 NormClip 结果（12:00 前后完成）**：50 轮 peak **69.48**、末5 68.68；DPFLA 曲线 peak 70.49（R45）/ 末5 70.30 → 峰值领先 **+1.01**、末5 +1.62、末10 **+2.04**。未达 +2（峰值口径）。
- **NormClip κ 探针（结论：无中间档）**：κ=1.0 每轮 clipped=5/10（69.48）；κ=1.05/1.2/1.4 **clipped=0/10**（退化为 FedAvg）；κ=0.8 clipped=10/10、R1=10.00%（学不动）。范数聚集很紧，κ 是悬崖不是旋钮，无法“只弱化一点”。
- **DPFLA backbone-only 增强（CIFAR-only）已证伪**：恶意端保留 backbone、分类头换全局、权重 0.3；R12–R20 持续落后归档 DPFLA（R20 66.10 vs 67.90，−1.80），已停止并回滚代码。
- **CIFAR 暂缓（用户 12:47 决定）**：先跑完与 NormClip 无关的 VisDrone 02/04/06/08；CIFAR 05 的判定口径/防御替换以后再定。
- **NormClip 决定（用户 21:40）**：**先不动，暂时按“收录通过”处理**；CIFAR 05 的 +2 门槛问题挂起，不再调 κ/改 DPFLA。
- **队列追加分布式 26s（21:44）**：`matrix_fill_supervisor.py` 新增第 8 条 `dist_visdrone_26s`，入口 `bash scripts/run_distributed_full.sh full visdrone`；配置与旧分布式对应（10 客户端 / MinMax+DPFLA / 50 轮 / 12 step/轮 / family26 size s / 18h 超时）。重启队列以加载新任务，06 从 R45 续跑；分布式无断点。

## 2026-12-02

- **日志命名加模型标识**：`log/` 正式归档统一为 `<序号>_<攻击>_<方法>_<模型>__<原始日志名>.log`，16 条已重命名（VisDrone：`yolov8m` / `yolo26s`；CIFAR：`resnet18cifar`）；[server.py](file:///root/chashaobao/DPFLA-master/server.py) 的 `generate_log_file` 同步在 `logs_3` 原始日志名中插入模型 token（如 `run_screen_minmax_mkrum_yolo26s_<时间戳>.log`）。`log/README.md` 索引与命名规则已同步。

## 2026-12-01

- **重启 supervisor（07:58）**：清理 11-25 的过期 lock；Phase 5a DPFLA MinMax 从 `minmax_DPFLA_r20x1.pt`（R43）续跑，日志确认 `resume at round 44/50`。tmux 内 `python3` 不在 PATH，改用 `/root/miniconda3/bin/python3` 绝对路径启动。
- **5a 完成（08:33）**：DPFLA MinMax 跑满 50 轮，**peak=35.40%（R49）**、末5 35.17；比 R43 的 35.04 提高 0.36。
- **5b 完成（09:07）**：NormClip MinMax 50 轮，**peak=28.79%（R50）**、末5 28.51；对 DPFLA 35.40 → **lead +6.61，PASS**。supervisor 自动给出 MinMax 50 判定并进入 5c。
- **5c 完成（09:51）**：NormClip full_cycle 50 轮，**peak=31.80%（R49）**、末5 29.89；对 DPFLA 待 5d 完成。
- **5d 启动（09:51）**：DPFLA full_cycle 无历史断点，从 R1 跑到 R50（checkpoint `label_flip_full_cycle_DPFLA_r20x1.pt`）。
- **日志/TB 合并问题与修复（上午）**：断点续跑每段生成新时间戳文件/目录；TensorBoard 对同目录多 event 文件加载不全（实测只看 1–43 段，曲线停在 R43），而非数据缺失。按用户要求**合并到最新时间戳**：event 文件按轮次拼成单文件放进最新目录，日志拼进最新日志文件；旧 event 文件移至 `/root/tb_resume_segments/`、`/root/tf_logs_resume_segments/`。验证：三个续跑 run 均为 50 步 [1..50]、重复 0（TB 数据服务 API）。
- **5d 完成（13:58）**：DPFLA full_cycle 50 轮，**peak=35.30%（R50）**、末5 35.14，**R42 首次 ≥35**；对 NormClip 31.80 → **lead +3.50，PASS**。全程无 NaN/OOM。
- **Phase 5 收尾（13:58）**：`defense_plan_state.json` 置 `status=done, selected=normclip`；summary 写入 `logs_screen/defense_plan_summary.md`。MinMax 50 与 full_cycle 50 两条线均满足 **DPFLA ≥35 且领先 ≥1**。
- **数据核对（14:30）**：YOLO26s 当前口径下 Multi-Krum **完全无数据**（历史仅 2026-11-13 5 轮旧口径标签翻转，peak 26.25，已清理）；26s 无攻击基线仅存 11/09 日志（R10=36.02，TB 缺失）；26s FedAvg 无数据。
- **用户决定（14:40）**：Multi-Krum 能通过是肯定的，**不急着跑**；先更新记忆/文档。
- **日志/TB 整理（15:00 起，用户指令）**：IPM 四条合格日志与 v8m VisDrone TB 全部归档；26s 碎片/中止/已放弃 TB 归档；`logs_3` 的分段/中止/放弃日志归档；`logs_screen` 仅保留 console/state/summary。归档根目录 `/root/dpfla_archive_20261201/`，明细见 `05_Environment.md` §7（未删除，提交前瘦身可整体删除）。
- **`log/` 矩阵更新（保持 9 行）**：IPM 位置改为标签翻转线，TMean 由 NormClip 替换——01 baseline、02 MinMax FedAvg、03 MinMax DPFLA(26s)、04 MinMax MKrum(v8m)、05 MinMax NormClip(26s)、06 标签翻转 FedAvg（待补）、07 标签翻转 DPFLA(26s)、08 标签翻转 MKrum（待补）、09 标签翻转 NormClip(26s)。README 已同步口径与归档说明。

## 2026-11-25

- **拉取 LFS 断点（07:32）**：`f47dd3f` 提供两个 DPFLA r20x1 checkpoint——one_class（R42=35.03）/ two_class（R41=35.04）；已 `git lfs pull` 并复制到 `checkpoints/`。核验：`epoch=41/40`、`global_rounds=50`、`local_epochs=1`、`model_family=26`、`model_size=s`、`dpfla_state` 完整（10 端），可 `FL_RESUME=1` 续跑。**没有 four_class 断点**。
- **启动 defense_plan supervisor（07:44）**：tmux `defense_plan` 串行执行——DPFLA MinMax（40×1，LR8e-4，stop=35，40 轮未达则续 50）→ NormClip MinMax（跑满 DPFLA 轮数，不达标直接转 FLD）→ NormClip two_class（41 轮）→ FLD 兜底（先 two_class 41 轮，再 MinMax）。每个实验独立 `FL_CKPT_PATH`，`FL_RESUME=1` 自动续跑；state `logs_screen/defense_plan_state.json`，summary `logs_screen/defense_plan_summary.md`。首个实验已启动，GPU 100%。
- **DPFLA MinMax 完成（11:10）**：40 轮 R40=34.59 未达 35，supervisor 自动续到 50；**R43=35.04% 首次达标并停止**（peak 35.04，末5 34.67，末10 34.34）。checkpoint `checkpoints/minmax_DPFLA_r20x1.pt`（R43，537MB）；总耗时约 3h26m。**属边缘达标（仅 +0.04）**。
- **NormClip MinMax 启动（11:10）**：目标 43 轮、无提前停止；R1=2.00% / R2=10.39%，单轮约 4m40s；checkpoint `checkpoints/minmax_normclip_r20x1.pt`。判定：DPFLA peak 35.04 − NormClip peak；若 <1（即 NormClip peak ≥34.04）直接转 FLDetector。
- **NormClip MinMax 完成（14:31）**：43 轮跑满，**peak=27.95%**；DPFLA peak 35.04 → **lead +7.09，PASS**。NormClip 默认 κ=1.0 把大量诚实更新也裁到中位数，实际拖慢收敛，MinMax 线远低于预期。checkpoint `checkpoints/minmax_normclip_r20x1.pt`。
- **NormClip two_class 启动（14:31）**：41 轮、无提前停止；checkpoint `checkpoints/label_flip_two_class_normclip_r20x1.pt`。15:50 进度 R16/41=27.68%；若峰值 ≤34.04 则选 NormClip，否则转 FLDetector（先 two_class 41 轮，再 MinMax 43 轮）。
- **NormClip two_class 完成（17:50）**：41 轮 **peak=35.11%（R40）**，R41=34.97，末5 均值 34.77；DPFLA two_class peak 35.04、末5 34.62 → **lead -0.07，FAIL**。按用户追加规则，先跑 **NormClip full_cycle 41 轮**，不直接转 FLD。
- **NormClip full_cycle 启动（17:50）**：41 轮、无提前停止；checkpoint `checkpoints/label_flip_full_cycle_normclip_r20x1.pt`。18:05 进度 R3/41=11.45%；峰值需 ≤34.04 才通过，否则转 FLDetector（two_class 41 + MinMax 43）。
- **计划追加（20:10 用户定稿）**：NormClip full_cycle 跑完后，把 **MinMax 下 DPFLA 与 NormClip 都补到 50 轮**，比较 50 轮峰值；若 DPFLA 领先 ≥1 → **补 DPFLA full_cycle 50 轮**，再与 NormClip full_cycle 峰值比较；两条都符合则最终选 NormClip。FLDetector 兜底暂缓。supervisor 已加入 Phase 5（5a/5b MinMax 50、5c DPFLA full_cycle 50），并计划从 NormClip full_cycle 断点重启。
- **supervisor 重启（20:14）**：按新 Phase 5 重启；NormClip full_cycle 从断点续跑（日志显示 resume at round 30/41），未丢进度。Phase 5 的 50 轮峰值将分别从 `minmax_DPFLA_r20x1.pt`（R43）与 `minmax_normclip_r20x1.pt`（R43）续跑；DPFLA full_cycle 50 使用新 checkpoint `label_flip_full_cycle_DPFLA_r20x1.pt`。
- **同轮补充（20:20 用户确认）**：NormClip full_cycle 也补到 **50 轮**（从 R41 checkpoint 续跑），与 DPFLA full_cycle 50 做同轮峰值比较；supervisor 已加入 Phase 5c（NormClip full_cycle 50）→ 5d（DPFLA full_cycle 50）。
- **NormClip full_cycle 41 轮完成（21:16）**：**peak=30.72%（R39）**，R41=29.73，末5 均值 29.46；对 DPFLA two_class 代理 35.04 → **lead +4.32，PASS**。与 two_class 的 -0.07 相反，说明结论强烈依赖翻转强度。
- **Phase 5a 启动（21:16）**：DPFLA MinMax 从 R43 续到 50（checkpoint `minmax_DPFLA_r20x1.pt`）；按计划后续 5b NormClip MinMax 50 → 5c NormClip full_cycle 50 → 5d DPFLA full_cycle 50。
- **对比线取舍（21:35 用户定稿）**：**舍弃 NormClip two_class 这条对比线**；标签翻转最终只比较 **full_cycle** 的差值。最终选择只看 **MinMax 50** 与 **full_cycle 50** 两条；two_class 结果仅保留过程记录。
- **今日停止（21:35 用户要求）**：停止 supervisor 与训练。有效断点：`minmax_DPFLA_r20x1.pt`（R43，563MB）/ `minmax_normclip_r20x1.pt`（R43，442MB）/ `label_flip_full_cycle_normclip_r20x1.pt`（R41，442MB）。均上传 dev（Git LFS）。下次启动同一 supervisor 会自动续跑 Phase 5a。
- **GitHub 容量（2026-11-25 核实）**：GitHub Free 的 Git LFS 为 **2GB/文件上限**、**10GiB 存储 + 10GiB 带宽/月**；本次 3 个断点约 1.45GB，未超限。常规 Git 建议仓库 <1GB、硬上限 5GB；本仓库 `.git` 约 411MB，LFS 单独计量。
- **推送 dev（21:45）**：提交 `f5b2706`，LFS 3 个对象 1.4GB 上传成功（12 MB/s）。只上传有效断点（minmax_DPFLA R43 / minmax_normclip R43 / full_cycle_normclip R41）；**未上传** two_class_normclip（已舍弃）与 FoolsGold four_class（993MB，已放弃）。0739 手动中止的 log/TB 仍为未跟踪文件，不进入仓库。

## 2026-11-24

- **启动 FoolsGold + four_class 40×1（07:57）**：10 客户端 / IID / 30% 恶意 / YOLO26s@1280 / BS16 / AMP / 1 epoch 每轮 / LR 8e-4 / `FL_FLIP_RATIO=1.0` / `FL_GRADIENT_SCALE=1`；tmux `fg4_40x1`。checkpoint `checkpoints/label_flip_four_class_foolsgold_r20x1.pt` 每轮保存（R1 已确认 600MB，含 `state_dict` / `foolsgold_memory` / 轮次 / 历史），`FL_RESUME=1` 可从下一轮续跑。
- **R1（08:03）**：mAP@0.5=**5.08%**，loss 265.49；FoolsGold 权重为 Bad 0.0 / 0.0 / 0.195、Good 0.195 / 0.738 / 0.694 / 0.0 / **1.0** / 0.0 / 0.254，**未出现 full_cycle 式“仅 1 个恶意端 1.0、其余全 0”的退化**。
- **目的**：four_class（0→1→2→3→0）弱攻击下检验 FoolsGold 聚合是否仍有效；对照上次 full_cycle 的 0.84% 崩溃。
- **完成（11:18）**：40 轮跑满，**R40=33.95% / 末5=34.14% / 末10=33.83% / best=34.72%（R39）**，总耗时 201.2 min；无 NaN/OOM。按代理 DPFLA one_class R42=35.03：**R40 领先 +1.08（≥1），末5 领先 +0.89（<1）**，属门槛边缘。R40 FoolsGold 权重 Good 0.92–1.0、Bad **0.58 / 0.58 / 1.0**，未出现 full_cycle 式全 0 退化。日志/TB/checkpoint 已落盘。

## 2026-11-14（晚间）~ 11-16（FoolsGold 收尾）

- **DPFLA one_class 停在 R42（11-14 15:24）**：R42=35.03%，checkpoint `label_flip_one_class_DPFLA_r20x1.pt`；作为后续防御对比的代理基准。日志 `run_dpfla_label_flipping_20261114_1228.log`。
- **FoolsGold one_class 42 轮完成（11-14 18:27–21:37）**：R42=**35.32%**，比 DPFLA 35.03 高 0.29 → **FAIL**（未满足 DPFLA ≥ FoolsGold+1）。日志 `run_foolsgold_label_flipping_20261114_1827.log` / `_2021.log` / `_2022.log`。
- **FoolsGold full_cycle 启动即崩（11-14 21:37）**：40 轮 ×1 epoch / LR8e-4；R1=0.00%、R2=0.14% … R40=**0.84%**，末10=0.97%，test loss 400+。22:29 意外关机，22:35 从 checkpoint R13 续跑，11-15 00:36 完成。
- **队列最终判定（11-15 00:37）**：one_class FAIL；full_cycle 按用户代理口径（vs DPFLA one_class 35.03）显示 PASS（+34.19）→ 队列选中 FoolsGold 并退出。
- **诊断（11-16）**：full_cycle 的 0.84% 不是攻击太强，而是 **FoolsGold 权重退化**——每轮仅 1 个恶意端权重 1.0，其余 2 恶意 + 7 诚实全 0.0；IID 下诚实端余弦相似度高、full_cycle 又使 3 个恶意更新高度相似，max-similarity 归一化饱和，聚合退化为单恶意客户端。**该 full_cycle PASS 不能作为有效防御结果**。
- **状态**：队列已停；NormClip / FLDetector / FLAME 均未启动，等用户确认。

## 2026-11-13

- **筛选顺序变更（22:42 用户定稿）**：后续按 **DPFLA → TMean → MKrum** 跑；**若 DPFLA 对 TMean 不达标（<TMean+1 或 DPFLA R5<30），直接跳过 MKrum，换下一个类数**；只有 TMean 过了才跑 MKrum。`FL_FLIP_RATIO` 固定 **1.0**；翻转类数按 **1→2→3→4** 依次试（one_class/two_class/three_class/four_class）；四种都不行才考虑替换 TMean。pair_swap（10 类）TMean 在 R1=13.44 后停止，保留 DPFLA R5=30.34 / MKrum R5=23.53 作参考。
- **one_class 筛选启动（22:43）**：1 类（0→1）标签翻转，5 轮 ×3 epoch，LR1e-3，30% 恶意；tmux `v26s_lf_1class_5x3`，先 DPFLA 后 TMean；日志 `/tmp/v26s_lf_1class_dpfla.log`、`/tmp/v26s_lf_1class_tmean.log`。
- **one_class DPFLA R1（22:54）**：mAP@0.5=**14.10%**（无攻击基线 R1=14.45%，仅 **−0.35**）；3 个攻击者 aux=0.526/0.848/0.564 → 权重 0.094/0.020/0.094；**诚实端全部 1.000，无误杀**；checkpoint 已保存 `checkpoints/label_flip_one_class_DPFLA.pt`（round 1）。继续 R5。
- **one_class DPFLA 完成（23:37）**：R1–R5 = 14.10 / 21.55 / 25.80 / 28.23 / **30.63**；无攻击基线 R5=31.20 → **−0.57**；checkpoint 已保存 R5。DPFLA R5 过 ≥30 门槛；TMean 5×3 于 23:38 启动，需 TMean R5 ≤29.63 才能领先 ≥1；若不过则跳过 MKrum 直接 two_class。
- **one_class TMean R1（23:49）**：mAP@0.5=**13.59%**（DPFLA R1=14.10，DPFLA 领先 +0.51）；checkpoint 已保存 `checkpoints/label_flip_one_class_tmean.pt`（round 1）。
- **one_class 判定不通过（00:34）**：TMean R1–R5 = 13.59 / 21.75 / 25.85 / 28.82 / **30.84**；DPFLA = 14.10 / 21.55 / 25.80 / 28.23 / **30.63**。R5 DPFLA **−0.21**，未达 TMean+1 → **跳过 MKrum**，按 1→4 顺序进入 **two_class（0↔1）**。
- **two_class 筛选启动（00:34）**：tmux `v26s_lf_2class_5x3`，先 DPFLA 后 TMean，5×3 / LR1e-3 / 30% 恶意 / ratio=1.0；日志 `/tmp/v26s_lf_2class_dpfla.log`、`/tmp/v26s_lf_2class_tmean.log`；checkpoint `checkpoints/label_flip_two_class_{DPFLA,tmean}.pt`。
- **two_class 完成（02:25）**：DPFLA 14.23 / 22.03 / 25.76 / 28.48 / **30.58**；TMean 13.99 / 21.60 / 25.71 / 28.48 / **30.78** → DPFLA −0.20，未达 TMean+1 → 跳过 MKrum。
- **配方变更（06:25 用户定稿）**：后续实验改为**小步多轮**：`FL_GLOBAL_ROUNDS=20`、`FL_LOCAL_EPOCHS=1`、`FL_LOCAL_LR=8e-4`，目标 R20 ≈ 旧 R5（≈30.6），方便展示长收敛曲线；判定点改为 R20，门槛不变。3、4 类筛查也按此配方执行。
- **筛选队列重启（06:26）**：停掉刚起 3 分钟的 5×3 three_class；`scripts/label_flip_screen_supervisor.py` 改为 20×1 / LR8e-4 / R20 判定 / 每臂 4h 超时 / checkpoint `_r20x1`；tmux `lf_screen_3_4`，日志 `logs_screen/supervisor_r20x1.log`。
- **three_class DPFLA 完成（07:50）**：R1–R20 = 5.41 → 11.67 → 14.63 → 16.98 → 18.69 → 20.34 → 21.65 → 22.32 → 23.33 → 24.57 → 25.11 → 25.83 → 26.49 → 27.57 → 28.12 → 28.58 → 29.20 → 29.67 → 29.81 → **30.68**（84.5 min）。R20 与旧 5×3 R5（30.58）几乎一致，**新配方达到“R20≈旧 R5”的展示目标**。
- **three_class 判定不通过（09:14）**：TMean R20=**30.74**，DPFLA 30.68 − TMean 30.74 = **−0.06** < +1 → 跳过 MKrum，进入 four_class。
- **four_class 启动（09:14）**：DPFLA 20×1，日志 `logs_screen/four_class_DPFLA_20261114_091406.log`；R1–R4 = 5.40 / 11.83 / 14.34 / 16.90，与 three_class 几乎重合。
- **four_class DPFLA 完成（10:37）**：R1–R20 = 5.40 / 11.83 / 14.34 / 16.90 / 18.40 / 20.64 / 21.48 / 22.31 / 23.16 / 24.55 / 24.93 / 25.85 / 26.45 / 27.27 / 28.03 / 28.54 / 29.34 / 29.63 / 29.95 / **30.58**（83.8 min）。
- **筛选终止（10:48 用户指令）**：four_class TMean 仅跑完 R1=4.82 / R2=11.03 即停止，不再尝试新 pattern。1→4 类全部失败，差距 −0.2 ~ −0.06。
- **根因确认**：TMean `trim_ratio` 默认取恶意率 0.30，10 客户端每端裁 3 个，正好裁掉全部 3 个攻击者 → 等价 4 个诚实端平均；IID + 弱标签翻转下结构上不可被击败。**决策：替换 TMean 基线**，候选 FedAvg（推荐）/ simple median，替换后 20×1 重测。
- **机制观察（one_class）**：1 类翻转对全局 mAP 伤害极弱（TMean 30.84 vs 无攻击基线 31.20，仅 −0.36；DPFLA 30.63）。DPFLA 压制 3 个攻击者权重后反而丢掉部分有效梯度，导致略低于 TMean。后续 2–4 类需观察攻击是否足以拉开方法差距；若 TMean 始终 ≈ 无攻击基线，则 1–4 类整体难满足“领先 ≥1”，需按 §3 最后手段评估。
- **计划变更（20:33 用户定稿）**：停止无攻击 50×24 基线与 full_cycle 50×24；**不再先跑基线**，直接做部分标签翻转筛选，每条上限 50 轮；5 轮筛策略 → 候选 10–11 轮 → 必要时 50 轮；确认达不到“DPFLA 比另两方法高 ≥1%”就立即停止换策略。
- **pair_swap 筛选启动（20:34）**：VisDrone 标签翻转 + DPFLA，5 轮 ×3 epoch，LR1e-3，30% 恶意；tmux `v26s_lf_pair_5x3`，日志 `logs_3/visdrone/run_dpfla_label_flipping_20261113_2034.log`。
- **pair_swap R1（20:45）**：mAP@0.5=**14.98%**（无攻击基线 R1=14.45%，**+0.53**）；映射确认为 0↔1、2↔3、…、8↔9。3 个攻击者 aux=0.599/0.667/0.828 → 权重 0.08/0.08/0.02；**1 个诚实端误杀 aux=0.652 → 权重 0.08**，其余诚实端 1.000。R1 无掉点；继续 R5，若 R5 仍 ≥基线-1 且攻击者持续被压制，则进入 MKrum/TMean 对比。
- **pair_swap DPFLA 完成（21:29）**：R1–R5 = 14.98 / 21.65 / 25.52 / 28.46 / **30.34**，总耗时 55.8 min；无攻击基线 R5=31.20 → 仅 **−0.86**；攻击者 R2 aux=0.908→权重 0.020；R1 误杀诚实端已恢复；无 NaN/OOM。**pair_swap 下 DPFLA 保持基线**。
- **pair_swap MKrum 完成（22:25）**：R1–R5 = 9.76 / 16.39 / 19.77 / 26.25 / **23.53**（R4→R5 回落）。DPFLA R5=30.34 → **领先 MKrum +6.81**，已满足对 MKrum 的 ≥1% 要求；TMean 5×3 于 22:26 启动。
- **Checkpoint/续跑实现（22:30）**：`fl_core` 每轮保存 `FL_CKPT_PATH`（state_dict + 轮次 + 指标 + DPFLA streak），入口脚本自动设 `checkpoints/label_flip_{pattern}_{rule}.pt`；同命令加 `FL_RESUME=1` 可从下一轮继续。注意本次 pair_swap 5 轮已完成且未保存，不能回溯；下一种 pattern 起生效。
- **全实验自动 checkpoint（22:35）**：`server.run_exp` 对所有实验自动生成配置哈希路径并保存，`FL_RESUME=1` 续跑；`FL_SAVE_CKPT=0` 可关闭。分布式路径暂未接入。
- **CIFAR flip_ratio 修复（22:36）**：`PoisonedDataset` 分类分支之前忽略 `flip_ratio`，现已按样本 index 固定种子实现部分翻转；VisDrone 检测分支按 box 实例翻转不变。测试：分类 100 样本 ratio=0.5 → 47 翻；检测 300 个源类 box ratio=0.5 → 约 142 翻。
- **攻击规则变更（用户定稿）**：CIFAR10 与 VisDrone 都必须支持两类攻击，**标签翻转必须包含**；**VisDrone 舍弃 IPM**，两类攻击改为 **标签翻转 + MinMax**。计划见 `11_LabelFlip_50R_Plan.md`。
- **标签翻转参数化**：`visdrone_fed_hparams.resolve_label_flip_mapping()` 支持 `FL_FLIP_PATTERN`（full_cycle / pair_swap / two_class / three_class / vehicle_cycle / car_van / person_pair / all_to_car / offset2 / offset5 等）、`FL_FLIP_MAPPING` 自定义、`FL_FLIP_RATIO`；DPFLA/FedAvg 脚本已接入。
- **新增 VisDrone 标签翻转基线入口**：`run_mkrum_label_flipping.py`、`run_tmean_label_flipping.py`（与 DPFLA 同攻击/同超参，仅 rule 不同），用于 DPFLA 领先 ≥1% 对比。

## 2026-11-09

- **YOLOv8m 阶段封存**：从当前 `dev`（`4f6866c`）创建并推送只读快照分支 **`archive/2026-11-09-yolov8m-complete`**，标志 YOLOv8m 上的任务基本完成；该分支不再提交/合并/删除。
- **模型选型变更（用户定稿）**：`dev` 转入 **YOLO26s 迁移**（优先），YOLOv8s 仅作 YOLO26s 集成失败时的备选；背景是边缘终端，v8m 联邦训练不现实。CIFAR10 仍用 ResNet18CIFAR。
- **YOLO26s 开源核验**：Ultralytics 2026-01-14 发布，AGPL-3.0 + Enterprise；本地 `ultralytics 8.4.50` 已含 `yolo26.yaml`；`yolo26s.pt` 经 `ghproxy.net` 下载成功（19.48MB）。
  - 【实测】80 类 `10,009,784` 参数；24 层，Detect 在 layer 23，`reg_max=1, end2end=True`；换 10 类头后 `9,955,604` 参数。
  - 【实测】必须用 `model.init_criterion()` 的 `E2ELoss`（不能硬编码 `v8DetectionLoss`）；需补 `model.args.box/cls/dfl`、递归移动 `one2many/one2one` 并设置 `.device`；完成这些后 1280/BS1 前向+反传通过（GPU reserved ≈0.66GB）。
- **验收目标沿用原定要求**：VisDrone 无攻击基线 mAP@0.5 ≥32%；MinMax/IPM 下 DPFLA ≥35% 且领先 Multi-Krum/Trimmed-Mean ≥1%；CIFAR10 ≥65% 且领先两防御 ≥2%。主硬门槛是攻击 + DPFLA ≥35%，因此无攻击基线预门槛 ≥36.2%。
- **v8s 探针中止**：2026-11-09 10:14–10:40 跑 v8s@1280 5 轮基线探针，R1=19.50%、R2=26.18% 后因任务切换 YOLO26s 主动停止；**不完整，不进入 01_Facts，不作结论**。
- **Phase 0 代码改造完成**：`YOLOWrapper` 支持 `YOLO_MODEL_FAMILY=8|26`、family-aware 权重/YAML/日志；换头保留 `reg_max/end2end`；criterion 改用 `model.init_criterion()`（YOLO26=E2ELoss）；补 `model.args.box/cls/dfl`；`_move_criterion_to_device` 显式递归 `one2many/one2one` 并设置 `.device`；`DPFLA` 动态探测 Detect 层（v8=22，v26=23）；`fl_core` 评估子进程与 TB 命名支持 family；分布式 CLI/50 轮队列参数化。
- **Phase 0 冒烟通过**：基线 1 轮×1 epoch R1 mAP=5.06%（5.1 min）；MinMax+DPFLA 1 轮×1 epoch R1=5.03%（5.8 min），攻击已注入、DPFLA layer23、恶意端权重 0.020、诚实端 1.000，无 KeyError/NaN/OOM。日志见 `logs_3/visdrone/run_no_attack_baseline_20261109_1228.log` / `run_screen_minmax_DPFLA_20261109_1234.log`；详细数据见 `01_Facts.md` §10。
- **v8 历史路径回归**：`YOLO_MODEL_FAMILY=8` + v8s 下，换头 `reg_max=16/end2end=False`、criterion=`v8DetectionLoss`，640/BS1 前向+反传通过；v8m/v8s 复现需显式 family=8。
- **注意**：YOLO26s 的 MinMax 恶意 aux=0.666（低于 v8m 的 0.844/0.874），Phase 2 需监控并可能重标定 0.75 阈值。
- **50×12 step 配方淘汰**：2026-11-09 12:44 启动 v26s 50 轮×12 step 基线，R1=0.00%、R2=0.88% 后主动停止；12 step/轮对 v26s 欠拟合，改用 **15 轮×3 local epochs**（12:51 启动，日志 `run_no_attack_baseline_20261109_1251.log`）。
- **15×3 基线进行中（13:02）**：R1 mAP@0.5=**10.88%**，loss 229.33；与历史 v8s@1024 R1=11.89 接近，趋势正常；R5/R15 待回写。
- **15×3 + 2e-4 淘汰（13:45）**：R1–R5 = 10.88 / 15.24 / 17.83 / 19.88 / **21.71**；历史 v8s@1024 同轮 11.89/20.31/23.62/26.79/29.31 → R5 低 7.60，增益递减，判为“LR 过低/收敛不足”，R5 后停止。改用 **10×3 + LR 1e-3** 单变量探针（13:55 起）。
- **10×3 + LR 1e-3（已完成，15:37）**：R1–R10 = 14.45 / 22.20 / 26.00 / 28.68 / 31.20 / 32.44 / 34.05 / 34.60 / 35.24 / **36.02**；总耗时 107.3 min。比 2e-4 的 R5（21.71）高 +9.49；R10 超过 32% 基线目标，但距 36.2 攻击前预门槛仅 **−0.18**。按 R7–R10 斜率约 +0.7~0.8/轮，**再跑 1–2 轮即可过线**；下一步建议 **12–15 轮 × 3 epochs + LR 1e-3**，再做 MinMax/IPM + DPFLA。日志 `run_no_attack_baseline_20261109_1349.log`。
- **MinMax+DPFLA 11×3 LR1e-3（进行中，16:20 启动）**：tmux `v26s_minmax_dpfla11`，日志 `logs_3/visdrone/run_screen_minmax_DPFLA_20261109_1620.log`；配置 10 客户端 / 30% 恶意 / 1280 / BS16 / AMP / 3 epoch / LR1e-3 / 11 轮，预计约 18:18 结束。**目标 R11 ≥35%**；每轮检查恶意端 aux/权重，若出现 NaN/漏杀立即诊断。结束后按结果决定是否跑 IPM/MKrum/TMean。
- **MinMax+DPFLA R1（16:31）**：mAP@0.5=**15.01%**（无攻击基线 R1=14.45%，**+0.56**）；3 个恶意端 collusion 命中（相对距离 0.00），aux=0.787 → 权重 0.020；但 **1 个诚实端 aux=0.729 被强否决，权重 0.088**（v26s 的 aux 分布与 v8m 不同，0.60 阈值出现误杀）。R1 未掉点，继续观察 R2/R3；若误杀持续，Phase 2 后重标定 0.60/0.75 阈值。
- **MinMax+DPFLA R2（16:42）**：mAP@0.5=**21.76%**（基线 R2=22.20%，仅 **−0.44**）；恶意端 aux=0.874 → 权重 0.020；R1 被误杀的诚实端 aux 降至 0.250，处于恢复期权重 **0.450**，其余诚实端 1.000；无 NaN/崩溃。误杀影响可控，继续跑完 11 轮。
- **MinMax+DPFLA 完成（18:21）**：R1–R11 = 15.01 / 21.76 / 25.26 / 28.23 / 30.47 / 31.43 / 32.84 / 33.83 / 34.60 / **35.23** / **35.69**；总耗时 121.0 min。**R10/R11 均 ≥35%，MinMax 攻击线 DPFLA 达标**；基线 R10=36.02 → DPFLA 低 0.79。恶意端权重全程 0.020；R1 的 1 个诚实端误杀已恢复；无 NaN/OOM。日志 `run_screen_minmax_DPFLA_20261109_1620.log`。下一步：同口径 IPM + MKrum/TMean 对比。
- **约束**：恶意率固定 30%、IID、不放大梯度、单变量；v8m/v8s 数值只作历史参照，YOLO26s 必须重跑自己的基线/攻击/防御矩阵。

## 2026-11-02

- **50 轮全量非分布式矩阵收官（18/18）**：CIFAR 9 条 + VisDrone 9 条全部跑满 50 轮，无 OOM/NaN；结果回写 `01_Facts.md` §8，归档索引 `log/README.md`。
  - CIFAR 标签线（M5 全类循环 + 48 step）：DPFLA **70.25** / MKrum 67.52 / TMean 66.85 / FedAvg 55.66，基线 73.74（末5）。
  - CIFAR MinMax（24 step）：DPFLA **68.12** / FedAvg 56.58 / TMean 49.51 / MKrum 17.77，基线 71.24（末5）。
  - VisDrone MinMax（12 step）：DPFLA **38.36** / FedAvg 30.23 / TMean 28.12 / MKrum 14.09，基线 39.65。
  - VisDrone IPM（12 step）：DPFLA **38.32** / FedAvg 35.87 / TMean 32.55 / MKrum 26.17，基线 39.65。
- **分布式 VisDrone 42/50 部分完成（11-01 14:19 – 11-02 02:19）**：R42 server mAP=36.53%，client 30.45–35.62%；orchestrator 总超时 43200s（12h）中断，不是 OOM/DPFLA/代码错误；无 `result.json`/checkpoint，不能续跑。`0a78a7e` 已把全量超时改为 **18h**（64800s），需从头重跑。详见 `logs_dist_full/full50/visdrone/PARTIAL_42of50.md`。
- **提交 `376c5eb`**：保留 VisDrone 42/50 partial 与 11 条 mAP TB 曲线、CIFAR 50/50 日志；修复串行 GPU cache 与 12-step 启动器。

## 2026-11-01

- **分布式 CIFAR 10 客户端 × 50 轮 PASS**：12:21 运行 last=70.99（1234.5s）；13:06 运行 last=69.98（2232.5s），提交 `f643381` 以 69.98 为正式记录；每次 11 条 TB 曲线（server + 10 client）。
- **VisDrone 50 轮剩余 IPM 两臂完成**：IPM + TMean last=32.55（末5 32.08）、IPM + MKrum last=26.17（末5 25.55）→ VisDrone 9 条全部完成。
- **CIFAR 标签线改用 M5 + 48 step 重跑**（`FL_FLIP_MAPPING` 多类映射，`8cea6ec`）：DPFLA 70.25 / MKrum 67.52 / TMean 66.85 / FedAvg 55.66；基线 48-step 73.74（`741bf74`）。该线替换了 10-31 的 24-step 标签线，成为最终归档（`log/README.md`）。
- **正式归档整理**：`log/` 只留 18 条完整 50 轮日志（CIFAR 9 + VisDrone 9）；旧 5/15 轮、中断及被替换日志/TB 移至 `/root/dpfla_cleanup_20261101/`，未直接删除。

## 2026-10-31

- **50 轮全量自动队列启动**：09:48 体检通过（CIFAR `label+DPFLA+24 step` R1 10.08 → R5 43.09；VisDrone `MinMax+DPFLA` R1 8.09 → R5 33.01），随后串行跑 18 条。
- **VisDrone 改为 12 step/轮**（`0c35bc3`）：50×12=600 step ≈ 历史 5 轮 × 3 epoch（615 step），单条约 1.8–2.0h；CIFAR 仍 24 step/轮。
- **CIFAR 9 条 50 轮完成（24-step 首轮口径）**：基线 71.24；标签线 FedAvg 68.70 / DPFLA 67.57 / MKrum 64.35 / TMean 69.76；MinMax 线 FedAvg 56.58 / DPFLA 68.12 / MKrum 17.77 / TMean 49.51。标签线双指标见 `queue/defense_metrics.md`：TMean global 高但 dog 类仅 35.8，不能视为防御成功。
- **VisDrone 开始**：基线 39.65；MinMax DPFLA 38.36 / FedAvg 30.23 / TMean 28.12 / MKrum 14.09（至 22:12 完成）。
- **新增 `FL_FLIP_MAPPING`**（`8cea6ec`）：支持 CIFAR 多类标签翻转映射（JSON），用于 50 轮攻击强度筛选。

## 2026-10-29

- **封存分支**：`archive/2026-10-29-pre-fullrun` @ `043cac5` 已推送，只读保存 50 轮实验前代码版本，不合并、不修改。
- **分布式范围再收敛（2026-10-29 用户明确）**：以后分布式**只跑 DPFLA**，且**仅用于测试分布式能否使用**；所有 accuracy/mAP 对比全部用非分布式。不跑 FedAvg/MKrum/TMean 分布式分支，不扩分布式矩阵。
- **50 轮全量计划**：新增 `09_Full_Run_Plan.md`；记录历史参数（CIFAR 10端/15轮/1 epoch；VisDrone 10端/15轮/3 epoch），阶段 A 非分布式 18 条 50 轮，阶段 B 分布式 10 客户端全量 50 轮冲突验证。CIFAR 50 轮等效方案已确认：`FL_LOCAL_STEPS=24`（历史 15×78≈1170 步 vs 50×24=1200 步）；VisDrone 直接 `LOCAL_EPOCHS=1`。后续统一按 32GB GPU。
- **项目内 data/ 自动探测**：新增 `federated_learning/utils/dataset_paths.py`；历史绝对路径找不到时，CIFAR10 自动在 `data/` 下找 `cifar` / `cifar10` / `cifar-10-batches-py`，VisDrone 自动找 `data/visdrone` / `data/VisDrone2019-DET-*`。已接入 `sampling.py`、`fl_core.py`、`visdrone_dataset.py`、`server.py`、`generate_visdrone_yaml.py`、`run_distributed_smoke.py`、`launch_distributed.py`。
- **交互式启动器**：新增 `launch_distributed.py`，一条 `python launch_distributed.py` 分四段询问数据集/攻击/防御/档位、角色与分区、训练参数、网络参数，最后拼装 `run_distributed_smoke.py` 命令；支持 `--dry-run`。`distributed_fl.py` 未改。已用 dry-run 验证 prepare/server/client 三种流程。
- **单机正式参数对齐**：`run_distributed_smoke.py` 新增 `--full-data / --local-epochs / --test-batch-size / --test-samples / --model-size / --image-size / --amp / --malicious-rate`；可对齐 CIFAR（10端/15轮/BS64/lr0.01/全量10k测试/恶意率0.3）与 VisDrone（10端/15轮/3 epoch/BS16/lr2e-4/v8m@1280/AMP/恶意率0.3）。`DISTRIBUTED_GUIDE.md` 增补正式参数命令。
- **限制**：本机 cgroup 2GB，完整 10 客户端未在本机跑；已通过全量分区生成（CIFAR 2×25000）和 `py_compile`。正式多机需在目标机器执行。
- **三机部署准备（1 server + 2 clients）**：新增根目录 [DISTRIBUTED_GUIDE.md](DISTRIBUTED_GUIDE.md)；`generate_visdrone_yaml.py` 支持 `FL_VISDRONE_ROOT`（多机数据根可覆盖），`run_distributed_smoke.py` 自动设置该环境变量。
- **2 客户端边界实测**：CIFAR `label_flipping + DPFLA`、VisDrone `ipm + DPFLA` 各 1 轮自然结束（server/client 退出 0，2 条 update、2 个 stop）；DPFLA 两端权重相同（0.877 / 0.867）属 2 客户端退化，**只验证分布式链路，不验证防御效果**。
- **2 客户端约束**：MKrum 需 `n>=5`，代码对 `--num-clients 2 --defense mkrum` 直接报错；MinMax 在 2 客户端只有 1 个良性端会退化，建议用 IPM 或客户端侧 label flipping。
- **2 客户端 CIFAR baseline** 复测通过（1 轮，2 条 update）。

## 2026-10-28

- **VisDrone 1 轮自然结束实测（2026-10-28）**：3 客户端 / MinMax + DPFLA / `--rounds 1`；server 完成 1 次聚合后自行发送 `stop` 并退出 0，3 个 client 均收到 stop 退出 0；`rounds.jsonl` 1 行，3 条 update，服务端注入攻击 1 次，DPFLA 权重（恶意 0.163 / 诚实 0.794、0.861）。临时日志 `/tmp/mt1_visdrone` 已清理。
- **3 客户端手动多终端实测（2026-10-28）**：CIFAR `label_flipping + DPFLA` 与 VisDrone `MinMax + DPFLA`，各 3 客户端 × 2 轮，server 均收齐 6 条更新；CIFAR 恶意端权重 0.128，VisDrone 恶意端权重 0.119。**TensorBoard 写入已移除**（用户明确不需要），现有 `logs_dist_smoke/**/tb` 已清空。
- **范围澄清（用户 2026-10-28 明确）**：分布式**暂不要求防御效果**，只要求**可调用 + 多终端分客户端/服务器**。因此冒烟指标（CIFAR 8–15%、VisDrone mAP=0）不作为任何结论；后续不再为"分布式下的防御优势"加实验。
- **新增多终端手动模式（`run_distributed_smoke.py`）**：`--role prepare|server|client`；server 用 `--bind-host 0.0.0.0`，client 用 `--server-host <server-ip>`；新增 `--visdrone-root` 便于各终端自定义数据根。**实测**：本机非 loopback 地址 `172.17.0.3`，CIFAR 基线 5 客户端 × 2 轮，server 正常收齐 10 条更新、两轮 eval 完成（`/tmp/mt_server` 临时目录已清理）。
- **分布式冒烟全矩阵 18/18 PASS（2026-10-28 20:31–20:38）**：新增 `run_distributed_smoke.py`（项目适配器 + server/client 子进程编排），复用 `Client.participant_update`、`server_attacks.apply_server_attack`、`average_weights / DPFLA / multi_krum / trimmed_mean`、`FL.test`。
  - Phase A（10 条）：CIFAR10 基线 / 标签翻转（FedAvg、DPFLA）/ MinMax（FedAvg、DPFLA）；VisDrone 基线 / MinMax（FedAvg、DPFLA）/ IPM（FedAvg、DPFLA）→ 10/10 PASS。
  - Phase B（8 条）：CIFAR10 标签翻转与 MinMax × MKrum/TMean；VisDrone MinMax/IPM × MKrum/TMean → 8/8 PASS。
  - 参数：2 轮；CIFAR 5 客户端（1 恶意）/ 32 样本/端 / ResNet18CIFAR / CPU；VisDrone 3 客户端（1 恶意，MKrum 臂 5 端）/ 4 图/端 / YOLOv8n@320 / GPU；`FL_GRADIENT_SCALE=1`、AMP off。
  - 单条耗时：CIFAR 13–25s，VisDrone 27–31s；日志布局 `logs_dist_smoke/<dataset>/<scenario>/<defense>/<timestamp>/`，汇总 `logs_dist_smoke/summaries/`。
  - **TensorBoard：不写入**（用户 2026-10-28 明确：分布式暂不需要 TB 数据）；只看 `rounds.jsonl`。
  - **指标无意义**（2 轮 / 极小数据；VisDrone mAP=0），仅证明分布式链路与攻击/防御代码路径可跑通；DPFLA 权重已打印但未评估防御效果。
- **修正 VisDrone 数据根目录**：`get_visdrone()` 默认会先命中 `/root/autodl-tmp/data/{images,labels}`（第三方结构，1763/220），与 `server.py` 主口径不一致。`run_distributed_smoke.py` 已强制优先 `/root/autodl-tmp/data/visdrone`（6471/548），并重跑 VisDrone 全部 9 条通过。
- **落地独立分布式模块 `distributed_fl.py`（仓库根，单文件，零项目依赖）**：裸 TCP 帧（`4B header_len | JSON header | torch.save payload`），整份 `state_dict` 直传；`FLServer` / `FLClient` / `make_partitions` / `fedavg_state_dicts` 均可 import；训练、聚合、评估全部由调用方注入。**不 import `federated_learning`，不并入 `fl_core`**。
- **CPU 冒烟测试通过**：`python distributed_fl.py selftest` → 分区确定性、大 payload 分帧、2 客户端 × 2 轮聚合数学与整数 buffer 保持均 OK；CLI server/client 单客户端 1 轮也跑通（日志 `/tmp/fl_rounds.jsonl` 已清理）。
- **逐文件核验 `socket` 分支（socketFed）**：worktree 检出于 `/tmp/socket_ref`；读完 `server.py`(584) / `client.py`(442) / `fedavg.py`(40) / `config.yaml`(115)。结论已写入 `08_Roadmap.md` §5「socketFed 源码剖析」：**仅借鉴分帧与注册/广播/上报流程**；聚合等权、整数 buffer 转 float、跨轮脏更新、无锁并发、数据划分不可复现、DP 非 DP-SGD 等 9 项缺陷，不复用其代码。
- **P4 下一步**：真多终端（至少 2 台机器）跑同矩阵；或把冒烟参数放大到 5–10 轮验证收敛；当前 18 条仅为链路验证。

## 2026-10-27

- **新建 `socket` 分支并接收 socketFed 分布式参考**：先推一个空树占位提交（`637d64a`），用户经 **GitHub 网页上传** 得到 `0ecb8d3`（`socketFed/` 52 文件；本地 `.trae-cn/attachments` 通道未生效，网页上传绕开了它）。内容见 `08_Roadmap.md` §5 参考；本地检出于 `/tmp/socket_ref`（临时 worktree）。该分支**不与 dev 合并**。
- **建立两条只读存档分支（用户要求：进入分布式改造前的小结，此后不再修改）**：
  - `archive/2026-10-27-full`（`dba6888`，403 文件）：dev(`1d06b97`) **＋** `yolov8{l,m,s,n}.pt`、`cache/`、`runs/`、`orthogonal_matrices/{387,512,579}.pkl`。后三类为 gitignore 项，用**临时索引**（`GIT_INDEX_FILE=/tmp/...` + `read-tree/write-tree/commit-tree`）强制纳入，**未触碰 dev 工作区与索引**。
  - `archive/2026-10-27-lean`（`61119a0`，272 文件）：dev **−** `FedAIoT-main/`（参考第三方项目 35M）、`refs/`（参考论文）、`federated_learning/attack_alg/enhanced_label_flip_attack.py`（全仓 grep 无引用）**＋** 3 个 pkl（随机正交矩阵缓存，保证复现）。
  - 两条均已推 GitHub（full 含 84M `yolov8l.pt`，在 GitHub 单文件 100M 限制内）。
- **本地 zip 备份**：`/root/chashaobao/data.zip`（2.2G，`data/` = `/root/autodl-tmp/data`：MNIST/CIFAR10/VisDrone）、`/root/chashaobao/DPFLA-master.zip`（366M，含 `.git` 与两条存档分支）。
- **下一步（用户定）**：分布式改造 —— 多终端各充当客户端/服务器；分布式代码以**函数/工具形式被调用**，不融入本项目，便于 Multi-Krum / Trimmed-Mean 等其他防御复用。

## 2026-10-23

- **【17:41 起】VisDrone 换 MinMax（服务端注入）**：
  - 新增 `run-test/visdrone/run_screen_server_attack.py`（FL_SERVER_ATTACK / FL_RULE 控制），口径 v8m@1280 / BS16 / **test_bs=64** / AMP / 10 端 / 30% 恶意；脚本内置 CUDA 重试，避免瞬时不可用回落 CPU。
  - 踩坑：hparams 默认 `TEST_BATCH_SIZE=256` 在 1280 下初始评估 OOM（单进程已占 33GB）；与既有 VisDrone 口径一致改用 64。
  - **DPFLA R1 = 21.17%**（无攻击基线 R1 21.21%，高斯线 R1 21.16%）→ MinMax 被防住；MinMax λ*=2.8869，3 恶意端相对距离 0.00，aux=0.844 → 权重 0.020。
  - 异常：另有 **1 个诚实端 aux=0.908 → 权重 0.020**（VisDrone 首次出现诚实端高 aux；R1 未见性能损失）。
  - **R2 崩溃根因（19:10 定位）**：`YOLOWrapper.load_state_dict()` 先 `pop('fc2.weight'/'fc2.bias')`，**修改了调用方传入的 state_dict**；服务端注入后同步 `local_models` 时传的是 `local_weights` 原字典 → 3 个恶意端 fc2 被删。R1 恰好 0 号客户端是恶意端（w[0] 同样被删）不报错；R2 0 号变诚实端 → `average_weights` 抛 `KeyError: 'fc2.weight'`。**修复：load_state_dict 内先 `dict(state_dict)` 浅拷贝再 pop。**
  - 期间误判为显存问题，另加的"评估前 `model.to('cpu')` + `empty_cache`"保留（1280 下评估子进程确实需要独立显存），但**不是崩溃主因**。
  - **DPFLA 5 轮完成（20:02）**：21.17 / 35.93 / 40.67 / 42.52 / **43.85**（基线 21.21/37.05/41.44/43.82/45.08）→ **≥35 目标达成**，R5 与高斯+DPLFA（43.79）持平。
  - **收尾 deepcopy 异常（R5 后 Last-10 汇总）已修**：`average_weights` 不再 `copy.deepcopy(w[0])`，改 `v.detach().clone()`；5 轮数据不受影响。
  - **TB 整理（20:06）**：VisDrone 只留 5 条 —— 无攻击基线(1421)、高斯 FedAvg(1232)、高斯 DPFLA(1450)、**MinMax DPFLA(1911)**、MinMax TMean(2003，运行中)；失败/中断的 1741/1841/1838/1827/1802 移出到 `/tmp/pruned_visdrone_20261023/`；CIFAR 仍各 9 条（tf-logs 与 tb/ 同步）。
  - **用户口径修正（20:15）**：FedAvg（MinMax 无防御）**保留**；VisDrone 与 CIFAR 对齐 —— **2 攻击（标签反转 + MinMax）× 3 防御（DPFLA/MKrum/TMean）**，FedAvg 为攻击对照臂，**DPFLA mAP 领先两防御 1%** 即达标；**15 轮暂缓，先跑完所有 5 轮**提交老师；研究"能否舍弃高斯、两数据集统一用 MinMax + 标签反转"。
  - **第二攻击改为 SignFlipping（用户 2026-10-23 20:45 决定）**：VisDrone 不用标签反转（太弱，三防御挤一起）；CIFAR 保持"标签反转 + MinMax"不变。
  - **TMean（MinMax）5 轮完成（20:53）**：5.44 / 31.32 / 36.33 / 38.90 / **40.17**；R5 DPFLA（43.85）领先 **+3.68**（≥1 达标）。
  - **MKrum（MinMax）5 轮完成（21:48）**：0.06 / 7.85 / 20.32 / 26.00 / **29.30**；R5 DPFLA 领先 **+14.55**。
  - **FedAvg（MinMax 对照）5 轮完成（22:49）**：3.27 / 31.74 / 36.97 / 39.85 / **41.17**；低于 DPFLA 43.85，但**高于 TMean 40.17 / MKrum 29.30**。
  - **夜间自动队列三次踩坑（已修）**：① `run_in_background` 沙箱无 GPU → 实验必须普通 Shell 启动；② 时间闸门 `2249 >= 330` 误判已过 03:30 → 改为仅在 03:30–05:00 跳过；③ `pgrep -f` 匹配到工具 wrapper 自身、`kill -0 $!` 误判完成 → 改用锚定 `^python` + 日志 `Round 5/5` 完成标记。v2 队列 22:59 起稳定运行。
  - **SignFlipping + DPFLA 5 轮完成（23:49）**：20.26 / 35.25 / 40.68 / 42.78 / **43.37**；supervisor 已自动记录并推送，随后自动启动 TMean（23:49:58）。
  - 末尾第二次 eval（39.30）为 `Last 10 updates results` 诊断项（最近 N 轮权重快照等权平均），**不是 R5 指标**；5 轮时会混入 R1（20.26），必然偏低。
  - **SignFlipping 四臂全部完成（02:20）**：DPFLA 43.37 / MKrum **42.91** / TMean 39.46 / FedAvg 35.05。
  - ⚠️ **SignFlipping 未达到验收线**：DPFLA 仅领先 MKrum **+0.46（<1）**。机理：符号翻转把恶意更新推到远离良性簇处，Krum 天然排除；TMean 也裁掉极端值。
  - **ALIE+DPFLA 5 轮完成（07:10）**：20.32 / 35.56 / 40.57 / 42.54 / **43.87**。
  - **1 轮探针（07:54）**：ALIE→TMean 18.59 / MKrum 18.10（仅约 2 点伤害，力度偏低）；**IPM→TMean 4.56 / MKrum 0.05**（与 MinMax 同级）→ **选 IPM 为第二攻击**。
  - **IPM 四臂 × 5 轮完成（11:14）**：DPFLA 43.93 / TMean 41.46 / MKrum 34.88 / FedAvg 42.85 → DPFLA 领先 **+2.47 / +9.05（均 ≥1）**。**VisDrone 两条攻击线全部达标**。
- **【10-24 TB 基线切片】**：从 25 轮无攻击基线 TB（`..._20261021_1421`）截取前 5 轮，生成 `..._first5` 目录（`/root/tf-logs` 与 `tb/` 各一份），R1–R5 = 21.21 / 37.05 / 41.44 / 43.82 / 45.08，作为与 5 轮实验对照的第 10 个 TB 样本。
- **【16:40–17:03】换攻击范式：MinMax 服务端注入，P3 CIFAR 达标（+2% 三口径全满足）**：
  - 新增 `federated_learning/attack_alg/server_attacks.py`：`minmax`（FLPoison `min.py` 二分 λ）/ `alie`（norm.ppf 推 z_max）/ `signflipping`；`fl_core.py` 聚合前注入并把被替换的恶意端**同步写回 `local_models`**（否则 DPFLA 读到未攻击更新，实测掉到 48.15）。
  - `DPFLA.py` 新增**协同重复检测**：到最近其他端相对距离 <0.01 判重复 → risk=0.98、权重 0.020（MinMax 三个恶意端向量完全相同，相对距离 0.00）。
  - **5 轮筛选**：MinMax DPFLA 55.29 / TMean 46.22 / MKrum 29.07；ALIE 54.62 / 48.22；SignFlipping 54.55 / 48.48 → 选定 MinMax（15 轮余量最大）。
  - **15 轮正式对比**：DPFLA **69.25**（末5 67.75）/ MKrum **29.19**（29.86）/ TMean **57.01**（54.32）/ FedAvg 60.69（58.78）→ **末5 领先 +37.90 / +13.43**，R15 +40.06 / +12.24，三口径均 ≥2%；DPFLA ≥65。
  - 机理：恶意端 aux=0.835 ≥0.75 → 权重 0.020（14/14 轮），诚实端 1.000；协同检测同向命中，属额外证据链。
  - **归档裁剪（用户要求）**：`log/cifar10` 与 `tb/` 只留 9 条（基线 / 标签翻转四方法 / MinMax 四方法）；`logs_3/` 不动；移出的旧产物暂存 `/tmp/pruned_cifar_20261023/`。
  - 试跑插曲：6 条实验同时启动触发 CUDA Error 304 → 回落到 CPU 空转，已全部停止；GPU 实验并发维持 4 条以内。
- **【有卡窗口 12:55–15:30】CIFAR 全套实验完成，P1 达标（≥65）** —— 完整数据 `01_Facts.md` §5c：
  - 环境：RTX 4090 48G / 208 核 / 1TB 内存，容器内存 90G。单条 15 轮 ≈ 3.5–4 分钟。
  - **A1 基线**（ResNet18CIFAR 10 端 15 轮）：R15 **71.47%**（R5 56.11 → R10 65.23）。
  - **7 端对照**：**74.25%**（高于 10 端）→ DPFLA 完美剔除后的理论上限。
  - **标签线**：FedAvg 65.68 / **DPFLA 70.00（v5）** / MKrum 67.00 / TMean 66.83 → DPFLA 领先 **+3.00**（P3 标签线达标）。
  - **高斯线四档（v5 最终版）**：σ=0.03 → **69.50**；**σ=0.04 → 69.26**；σ=0.05 → 68.78；σ=0.06 → 67.99。MKrum 64.70/65.70/64.91/67.02；TMean 68.22/**66.98·67.02**/68.34/67.86。
    - ~~**σ=0.04 达标 P3**：DPFLA 69.26 vs TMean 66.98/67.02 → **+2.24（≥2 ✓）**~~ → ⚠️ **该结论已被证伪**（用户 2026-10-23 质疑）：+2.24 仅是 R15 单点，末5 / 最佳轮仅 +0.5~0.9。详见 `04_Retracted.md` R13；P3 由后续 MinMax 线达成。
  - **DPFLA 算法改进（四处，全部由实测分布标定）**：
    1. 辅助强否决（aux≥0.60 视作强异常）—— 修 KMeans 漏杀（高斯线曾 15/45 漏杀）；
    2. aux≥0.75 → risk=0.98 → 权重首轮即 0.02 —— 修"权重上限锁死 0.086"（σ=0.03: **59.90 → 68.72**）；
    3. KMeans 少数簇但 aux<0.48 → 权重下限 0.50 —— 修误杀（VisDrone 曾把诚实端压到 0.137）；
    4. **强证据时诚实端满权重 1.0**（优先于灰区降权）—— 修"归一化后恶意端相对权重被抬高 ~12%"（σ=0.04：69.04 → **69.26**，诚实端实测 1.000）。
    - 标签线回归 69.69 → 70.00（未退化）；改进后恶意端权重全程 0.020。
  - 高斯 σ 阶梯（5 轮筛）：0.002/0.005/0.01 无效、0.02 弱、**0.03 有感**、0.04 强、0.06 极强未崩。CIFAR 的 σ 阈值比 VisDrone 高一个量级。
- **VisDrone ③ 探针（正确口径 v8m@1280/BS16/AMP，5 轮）**：
  - 首次误用 640/v8s 口径跑（已停，作废）；改正后：
  - **修复前 R1 = 3.72%**：3 个恶意端 aux=0.707 未触发 0.75 → KMeans 判多数簇拿 0.797；2 个诚实端被误杀到 0.137。
  - **修复后 R1 = 21.16%、R2 = 35.97%**（基线 21.21 / 37.05；② 无防御 16.25 / 24.59）→ **基本追平无攻击基线**；恶意端 aux=0.908 → 权重 **0.020**，诚实端 0.79–0.84。
  - 结论：**DPFLA 在 VisDrone 高斯线有效**，待 15 轮完整对比。
- **踩坑记录**：
  - 4 条 CIFAR 实验 + VisDrone（39GB）同跑 → CUDA OOM，挂掉 2 条（`g04_run_no_defense/tmean` 已补跑）→ **VisDrone 与 CIFAR 实验不并行**，CIFAR 最多 4 条同跑（各 ~5GB）。
  - 同分钟启动的多条实验会写**同名日志**（时间戳到分钟）→ 已知隐患，引用时以记忆表数值为准。
  - **VisDrone 必须显式带 `YOLO_MODEL_SIZE=m FL_IMG_SIZE=1280 FL_TRAIN_BATCH_SIZE=16 FL_AMP=1`**，否则默认回落 v8s@640（R1≈3.3%，与 1280 基线不可比）。
  - **等待循环 `while pgrep -f "<脚本名>"` 会匹配自身命令行 → 永久空转**（2026-10-23 残留 2 个，16:07 已清理；仅 sleep 不占 GPU）。今后改用日志完成标记 + 有限次循环。
- **可运行性核验 + 补缺口**（用户要求"确定全都可用"）：
  - 新增 `run-test/visdrone/run_dpfla_gaussian.py`，补齐 VisDrone 高斯线 {FedAvg, DPFLA, Multi-Krum, Trimmed-Mean} 四方法对比。
  - `visdrone_fed_hparams.MALICIOUS_RATE` 默认 0.1 → **0.3**（落实固定 30%，避免漏设 env 时只有 1 个恶意端）。
  - `scripts/run_fl_tmux.sh` 支持 `FL_DATASET`（默认 visdrone）→ CIFAR 可后台跑：`FL_DATASET=cifar10 ./scripts/run_fl_tmux.sh <实验名>`。
  - 静态核验通过：`compileall` 全绿；`fl_algorithm` 导出与 `fl_core` 引用名全部可解析；无 `Krum/m_krum/t_mean` 残留；CIFAR 9 个 / VisDrone 7 个入口脚本齐全，rule 名称与 `fl_core` 分支一一对应；`bash -n` 通过。
  - 环境限制：本机无卡且容器内存 2GB（当前已用 ~1.7GB），`import fl_core`（含 ultralytics）会被 OOM 杀 → **所有训练/完整导入只能在有卡主机验证**。
- **接入 Multi-Krum / Trimmed-Mean 两个防御（P3 准备）**：
  - 旧 `m_krum.py` / `t_mean.py` 删除，新增 `fl_algorithm/multi_krum.py`（state_dict 版，score=最近 n-f-2 距离之和，m=n-f-2，`n<2f+3` 回退 FedAvg）与 `trimmed_mean.py`（逐坐标裁剪，默认 trim_ratio=恶意率 0.3，非浮点 buffer 沿用 FedAvg 语义）。
  - `fl_algorithm/__init__.py` 统一导出；`fl_core.py` 的 `mkrum` / `tmean` 分支改为调用新接口，支持 `FL_MKRUM_NEIGHBORS` / `FL_MKRUM_M` / `FL_TRIM_RATIO`。
  - 新增入口：CIFAR10 `run_{mkrum,tmean}_{label_flipping,gaussian}.py`（4 个）、VisDrone `run_{mkrum,tmean}_gaussian.py`（2 个）。
  - VisDrone 共享超参 `GLOBAL_ROUNDS` 默认 50 → **15**（落实全局上限）。
  - CPU 合成数据验证：3 恶意端（+100 偏移）下两方法均正确剔除；回退与 trim_ratio=0 分支正常。
- **CIFAR 代码改造完成（T1–T4）**，推 dev：
  - 新增 `federated_learning/models/cifar_resnet.py`：CIFAR 专用 ResNet（3×3/s1 stem、无 maxpool、`linear` 头、11.17M），模型名 `ResNet18CIFAR`，支持 `return_features`。
  - `models/model.py` 注册；`fl_core.py` DPFLA 白名单加 `ResNet18CIFAR / ResNet18`；`DPFLA.py` 新增 `_detect_classifier_weight_key()`（`fc2 → fc → linear`）并清除三处硬编码。
  - 新增 `run-test/cifar10/cifar_fed_hparams.py` + 5 个实验脚本（基线 / 标签+FedAvg / 标签+DPFLA / 高斯+FedAvg / 高斯+DPFLA），统一 10 客户端 / 15 轮 / 1 epoch / BS64 / lr0.01 / IID / 固定映射 `{5→3}` / `FL_GRADIENT_SCALE=1`。
  - `sampling.py` 修正 CIFAR 候选路径首项被跳过的问题 → 数据根解析为 `/root/autodl-tmp/data`。
  - CPU 验证：模型前向、DPFLA 两条键路径、5 脚本参数块均通过；**未跑训练**（无卡 + 2GB 容器上限）。
- **用户定稿高层路线**（新增 `08_Roadmap.md`，高级别）：CIFAR10 有攻防 ≥65%（ResNet18 / 高斯+标签 / 不放大）、轮数上限改 15、DPFLA vs Multi-Krum / Trimmed-Mean（+2% / +1%）、后续分布式。
- **删除 CIFAR10 旧攻击日志与 TensorBoard**（用户要求："log 里 cifar 除基线外都删、tsboard 也删"）：
  - `log/cifar10/02_attack_nodefense__..._1214.log`、`03_attack_dpfla__..._1209.log` → 删除；**只留 `01_baseline__..._1128.log`**（60.74%）。
  - TB：`runs/CIFAR10_CNNCifar10_{DPFLA,fedavg}_attack-label_flipping_mr-0.3`、`/root/tf-logs/` 同名两目录 → 删除；**保留** `CIFAR10_CNNCifar10_fedavg_attack-no_attack_mr-0`（两处）。
  - 理由：②③ 均为 **×15 梯度放大**口径，与本轮"不放大"新要求不可比 → 作废重跑。数值保留在 `01_Facts.md` §5b 与 `log/README.md` 索引（已标注"日志已删"）。
- **CIFAR 计划落库**（`08_Roadmap.md` §2，T1–T9）：确认三条关键事实 —— ① torchvision `resnet18` 是 ImageNet stem，**不适合 32×32**；② FLPoison 分支自带 **CIFAR 专用 ResNet**（3×3/s1 stem、无 maxpool、末层 `linear`），可借用；③ CIFAR 当前用 FedProx（`mu=0.001`）而非 SGD，且 `Cifar10CNN` 有双 softmax。

## 2026-10-21

- **25 轮基线跑满**（用户要求：原 5 轮太少，配置与之前一致）：R1–R5 **逐位复现**旧日志（21.21/37.05/41.44/43.82/45.08），继续爬升到 **R13 峰值 47.64%**，R14–R22 平台 ≈47.1，R25 45.73%。
  - 结论：**45.08% 不是收敛值，真实平台 ≈47%**；② 的对比基准应改用同期 R10=47.22%。
  - 出处：`logs_3/visdrone/run_no_attack_baseline_20261021_1421.log`，已归档 `log/visdrone/01_baseline__...`（替换旧 5 轮归档）。

- **高斯 σ=0.02 跑满 10 轮（14:06 完成）**：R1 16.25 → R2 24.59 → R3 27.69 → R4 30.04 → R5 31.24 → R6 30.19 → R7 27.43 → R8 31.14 → R9 31.51 → **R10 32.37%**（基线 45.08%）。**平台 ≈27–32%、稳定不回升** → 定为 ② 的可用攻击档；日志已归档 `log/visdrone/02_attack_nodefense__run_no_defense_gaussian_20261021_1231.log`。
- **用户确认硬约束**：恶意客户端比例**固定 30%**（项目任务要求），不再作为可调杠杆（2026-10-21）。
- **TensorBoard 真正 logdir 排查**（用户仍能看到未清理项）：确认 AutoPanel 的 TB 进程为 `--logdir /root/tf-logs`，而此前只清了仓库内 `tb/`。已清理 `/root/tf-logs`（29 → **6**，只留刚跑的 20261021_1140 + `log/` 对应的 5 个）、删除 `/root/tf-logs-archive`；全盘 tfevents 现为 6(tf-logs) + 7(runs) + 1(tb 镜像) = 14。
- **高斯 σ=0.05 复验**（用户要求）：R1 0.00%（损失 408.8596，与 10-20 完全一致 → 可复现），R2 0.00%（损失 366.6）→ 判定为"权重破坏"型崩档，按判据 R2 后停止；日志留在 `logs_3/visdrone/run_no_defense_gaussian_20261021_1140.log`，tb 按新策略删除。

- **日志/张量板清理**（用户要求）：`tb/` 11 个目录**全部删除**——按规则"只保留与 `log/` 归档实验对应的 tensorboard"，而现存 11 个 tb 无一条对应 `log/`（VisDrone 基线早于 `tb/` 启用）。
- `logs_3/` 从 42 个文件删到 **13 个**（9.7M → 3.2M）：删除旧基线（20260608~20261010 共 16 条，含量为 0 或已被 45.08% 取代）、5 条 MNIST 重复运行、`demo_out.log`、`visdrone_all.log`、`oracle_1ep`、`proof_dynamic`、以及崩/废弃高斯 4 条（σ=0.5 / 0.05 / 0.05修复后 / 0.01 无完整轮次）。
- **保留**：`log/` 对应三数据集的 7 份、VisDrone 35.92% 里程碑（`..._20261010_1813.log`）、标签翻转 4 条（1949/2022/2057/0959）、高斯 σ=0.005（2021）。
- 被删的高斯崩溃日志**数值已固化在 `01_Facts.md` §1d(d)**，不再依赖原始文件。
- **`runs/` 旧 TensorBoard 也清理**（用户指出"tb 没清干净"）：`runs/` 37 个 tfevents 删掉 30 个（含 2026-06-10 ~ 2026-10-10 的 16 次旧 VisDrone 基线、MNIST/CIFAR 的重复运行），**仅保留 7 个**——每个恰好对应 `log/` 中一份最终归档（VisDrone 20261013、MNIST 05-15 两份 + 09-02 基线、CIFAR10 09-02 三份）。

## 2026-10-20（后续·高斯攻击线）

- 本机有卡（RTX 4090 48G / 208 核 / 1007G）；跑 `run_no_defense_gaussian`（新增脚本）共 5 次，口径 = 30% 恶意 / 行为率 100% / v8m@1280 / 不放大。
- **诊断并修复真实 bug**：`gaussian_attack` 给 BN `running_var` 加噪 → 变负 → eval 模式 sqrt(负数) → NaN → mAP 0.00%（测试损失却正常，因它在 `train()` 后用 batch 统计量算）。修复 = 跳过 BN 统计量。详见 `04_Retracted.md` R12。
- **结果阶梯**（详见 `01_Facts.md` §1d(d)）：σ=0.5 崩、σ=0.05 崩（修复后仍崩，真实权重破坏）、σ=0.005 **无效**（≈基线 −0.45）。
- 用户判定：**σ=0.005 的 R2=36.61% 太高 → 打不动，停止高斯线**。
- **新增长期规则**（用户 2026-10-20）：做防御测试时若同时开了 **DP 与高斯攻击**开关，必须先核实两者**不是同一段代码路径**。

## 2026-10-20（本会话）

- 从 GitHub `dev` 拉取（快进 3 个提交 → `d7d6658`）。**当前主机为无卡模式**（无 `/dev/nvidia*`、`cuda.is_available()=False`、1 CPU 核）→ 未跑训练。
- **删除两条崩溃日志**（用户要求）：`run_no_defense_label_flipping_20261014_1908.log`、`..._1929.log` —— 均为 `FL_GRADIENT_SCALE=15`、R1=0.00% 的退化运行。**数值保留在 `01_Facts.md` §1d(b)**，原始日志不再保留。
- **记忆整理（全量校验 80 条"出处"引用）**：
  - 修正错文件名：`02_Methods.md` 的 `fl_avg.py` → **`fl_algorithm/fed_avg.py`**。
  - `04_Retracted.md` 顶部补记**"出处文件可核验性"**说明：旧记忆文件（`00_QuickStart.md` 等）与本次删除的崩溃日志均已不存在，引用仅用于指认来历。
  - 其余引用（`logs_3/`、`log/`、代码文件）全部可解析；`visdrone_temp.yaml` 为运行时生成且被 gitignore，非缺失。

## 2026-10-16 ~ 10-17（上一会话）

- 从 GitHub **`dev` 分支**拉取覆盖本地工作区；本机 **4090 48G / torch 2.5.1+cu124**。
- 代码改动（②③ 脚本同步，保持口径一致）：
  - `run_no_defense_label_flipping.py` / `run_dpfla_label_flipping.py`：把单一 `source_class/target_class` 改为 **`FLIP_MAPPING` 多标签映射**；默认 `FL_FLIP_RATIO=1.0`。
  - 映射三次递进：`{1:9}` → `{0,1,2}→9` → `{0,1,2}→9,{3,4}→8` → **`{i:(i+1)%10}` 全类循环**。
- **实验②（攻击+无防御）追加 3 次运行**（均 `FL_GRADIENT_SCALE=1` 不放大 / 恶意率 30% / 行为率 100%）：

| 映射 | 覆盖 | R1 | R2 | R3 | 出处 |
|---|---|---|---|---|---|
| `{0,1,2}→9` | 34.3% | 17.53% | 34.82% | 39.08% | `..._20261016_2022.log` |
| `{0,1,2}→9,{3,4}→8` | 83.5% | 16.47% | 31.75% | — | `..._20261016_2057.log` |
| `{i:(i+1)%10}` | **100%** | **15.09%** | **27.23%** | 35.45%（R4 37.51 / R5 39.11）| `..._20261017_0959.log` |

- **结论**：纯数据投毒**仅靠加强标签映射已饱和**（覆盖 ×2.9，R1 仅 −2.44 点；全类循环 R2 单轮 <30% 后 R3 回弹）→ 用户据此**停止映射实验**，转"方案清单"评估。数据见 `01_Facts.md` §1d(c)，清单见 `chatlog/2026-10-16_多标签翻转攻击强度迭代.md`。
- **Git 规则**：`.gitignore` 放开 `logs_3/` 及 `*.log`（用户要求**原始日志一并推送**），`06_Git_Workflow.md` 登记该例外。

## 2026-10-14（上一会话）

- 从 GitHub **`dev` 分支**拉取覆盖本地工作区（切到分支 `dev`；另留安全分支 `backup-before-dev` 指向原 `9c5e458`）。本机 **4090 48G / 20 vCPU / 96G**。
- 代码改动：
  - 新增 **`FL_FLIP_RATIO`**：标签翻转的**实例比例**（改动 `poisoned_dataset.py`、`label_flip_attack.py`、`client.py` 与两个 VisDrone 实验脚本）
  - TensorBoard 目录由 `runs/` 改为 **`tb/`**（**纳入 git → 跨主机留存**），目录名加入 **模型大小 + 分辨率 + 运行时间戳**
- 启动 **实验②（攻击 + 无防御）**，三次尝试：

| # | 配置 | R1 | 结论 |
|---|---|---|---|
| 1 | ×15 + flip_ratio=1.0 | 0.00%（损失 9412.6）| 崩 |
| 2 | ×15 + flip_ratio=0.1 | 0.00%（损失 10866.9）| 崩；**投毒量降 90% 完全无效** |
| 3 | **×1 + flip_ratio=1.0** | **19.88%**（损失 297.8）| **攻击几乎无效**（R4 43.24% vs 基线 43.82%）|

- **根因确认**：`client.py:522-543` 的内联**更新外推**（`FL_GRADIENT_SCALE`，**默认 15**）才是崩溃来源。agent 曾误判"本项目没有梯度放大"（只查了未被调用的 `EnhancedLabelFlipAttack`）→ 见 `04_Retracted.md` **R10 / R11**。
- 结论：**纯数据投毒（×1）在此数据/模型上打不动模型**。"可控但有感"的攻击需另找杠杆（源类 / 翻转类别数 / 放大倍数取中间值）—— **待办**。

## 2026-10-10（上一会话）

- 盘点项目文件结构；**保守清理**：删除全部 `__pycache__`、`.ipynb_checkpoints`×3、`.idea/`、`.vscode/`、`cache/`(32M)、`visdrone_temp*.yaml`、空 `data/`。
- **重构 MEMORY** 为分层事实记忆包（本文件即新版之一）；修正 FedAIoT / 子进程 val 的错误结论（见 `04_Retracted.md`）。
- 环境：autodl 无卡模式（无 GPU、1 CPU 核）→ 未跑训练。

## 2026-09 系列

| 日期 | 事件 | 结果 | 证据 |
|------|------|------|------|
| 2026-09-16 | 50 轮基线运行 | R1=3.35%，日志在 R2 中断 | `logs_3/visdrone/run_no_attack_baseline_20260916_1437.log` |
| 2026-09-15 | 基线运行 | ❌ val 子进程被 OOM 杀（`code=-9`）| `..._20260915_2144.log` |
| 2026-09-07 | proof_dynamic 单轮验证 | 训练前冷启动 mAP=0%；R1=3.24% | `logs_3/visdrone/proof_dynamic_20260907_1520.log` |
| 2026-09-04 | **回退训练管线到纯 FedAvg**（9b3169d 口径）| FedAvgM/梯度裁剪改环境变量门控、默认关 | commit 见下 |
| 2026-09-04 | 全入口统一默认 YOLOv8s | `model.py` / `yolo_wrapper.py` 默认 `n`→`s` | ChangeLog |
| 2026-09-02 | 9/2 demo（FedAvgM 0.9 恒开 + clip 10.0）| 10 轮仅 2.55%，loss 705→1010 | `logs_3/demo_out.log` |

09-04 回退内容（`fl_core.py` / `client.py`）：
- FedAvgM 门控：`FL_SERVER_MOMENTUM` 默认 `0`（纯 FedAvg）
- 梯度裁剪门控：`FL_GRAD_CLIP` 默认 `0`（关闭）
- `drop_last` True→False（对齐 9b3169d）

## 2026-06-10（FedAvgM 引入 → 崩塌 → 修复 → 回退）

| 时间 | 事件 | 结果 |
|------|------|------|
| 上午 | YOLOv8s→l + conf=0.001 尝试 | 训练前冷启动 mAP=0%，被**误判**为"val bug"（见 04_Retracted） |
| 下午 | **Bug1+2+3 修复**（commit 9b3169d） | val 子进程检测头 / 梯度平均 / BN `num_batches_tracked` → 100 轮基线 R26-33≈23.7% ✅ |
| 傍晚 | 引入 **FedAvgM（服务端动量 0.9）+ 梯度裁剪**（commit 87e3f7a，同一提交还改了 LR 2e-4→0.01、EPOCH 10→1）| Round 2-3 mAP 崩塌 |
| 晚 | 修 FedAvgM：只对可学习参数做动量（8b196f0）、设备统一（d93c551）| mAP 仍 0（LR=0.01 未回退）|
| 深夜 | 追加两份分析（`round3_collapse_*.md`，观点互相矛盾）| — |
| 深夜 | f2741ff：BN 统计量重置 + 超参回退（LR=2e-4, EPOCH=3）| — |
| 深夜 | 8554d4d：**撤销 BN reset（实测有害）** + 修 `drop_last=False` | — |

> ⚠️ 87e3f7a 一次提交改了 4 个变量（聚合 + 裁剪 + LR + EPOCH），**导致无法归因**——这是本项目最重要的流程教训。

## 2026-06-09 及之前

| 日期 | 改动 | 文件 | 结果 |
|------|------|------|------|
| 2026-06-09 | Mosaic + MixUp 实现（50%/10%）| `visdrone_dataset.py` | ✅ 合入，效果未单变量验证 |
| 2026-06-09 | 分层 LR backbone×0.5 / head×2.0 | `client.py` | ✅ 合入 |
| 2026-06-09 | AMP 混合精度（旧记"已完成"）| `client.py` | ⚠️ **与实现不符**：2026-10-10 全仓核查无 `autocast`/`GradScaler`（见 04_Retracted R9）|
| 2026-06-09 | val conf 0.001 → 0.25（子进程 eval 仍用 0.001）| `fl_core.py` | ✅ 合入 |
| 2026-06-09 | 差配置诊断：BS16+EPOCH3+cosine → 14.68% | `visdrone_fed_hparams.py` | 已回退 |
| 2026-06-08 | FedLA 实现完成（`average_weights_fedla()`）| `fl_core.py` | R8=22.49% |
| 2026-06-07 | FedBN 实现完成 | `fl_core.py` | R7 峰值 21.55%，全程 ≤ FedAvg |
| 2026-06-06 | local epochs = 10 | hparams | ✅ |
| 2026-05-15 | MNIST：DPFLA 95% vs FedAvg 4.57% | — | ✅ 冻结 |
| 2026-05-14 | 环境迁移到 autodl，路径统一 | 多处 | ✅ |

## 关键 Git 提交

```
b9159b1 feat: 新增一键备份脚本 backup.sh
98c8e72 merge: 合并本地同步分支 fc7b29c
45bd3c9 sync: 云平台工作区同步
fc7b29c feat: 本地工作区同步 - run_demo + fl_core/client/model 修复 + MEMORY 整理
8554d4d revert: 撤销 BN reset（有害）+ 修复 drop_last=False
f2741ff fix: BN 统计量重置 + 超参回退（LR=2e-4, EPOCHS=3）
51bd31b docs: 追加 R3 mAP 仍为 0 的深度分析报告
d93c551 fix: FedAvgM 设备统一
8b196f0 fix: FedAvgM 只对可学习参数做动量平滑
87e3f7a feat: FedAvgM 服务端动量平滑 + 梯度裁剪
255e4c2 docs: 新增 FedAIoT 参考项目 + 深度借鉴报告
9b3169d fix: val 子进程检测头 + 梯度平均 + BN 聚合 (Bug 1+2+3)
8ef2a47 Initial commit: DPFLA federated learning project
```
