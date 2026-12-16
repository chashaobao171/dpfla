# 正式验收日志索引（2026-12-01）

本目录收录最终验收矩阵日志：CIFAR10 9 条、VisDrone 9 条。VisDrone 自 2026-12-12 起 **9 条全部完成 26s 替换**；IPM 四条已归档，TMean 行由 NormClip 替换，标签翻转线占用原 IPM 位置。CIFAR 第二个防御已由 TMean 换为 NormClip（2026-12-12）。

- **命名规则（2026-12-02 起）**：本目录为 `<序号>_<攻击>_<方法>_<模型>__<原始日志名>.log`；历史 `logs_3` 原始日志曾用 `<实验名>_<模型>_<时间戳>.log`，该目录已在 2026-12-16 清理中删除（正式日志均在本目录）。模型 token 固定为 **`yolov8m` / `yolo26s` / `resnet18cifar`**；`__` 后保留原始名与时间戳，便于回溯。
- 恶意客户端比例均为 30%，不放大梯度。
- 主口径为末 5 轮均值，同时记录 R50 与峰值。
- CIFAR MinMax 线为 24 step/轮；无攻击基线为 48 step/轮；标签翻转线为 **M5 全类循环映射 + 48 step/轮**。
- VisDrone 九条现均为 **26s r20×1 50 轮**（1 epoch/轮、LR8e-4、50 轮，`FL_LOCAL_STEPS=0`）；旧 v8m 12 step 行已全部归档，**两种口径不可横比**。
- 26s 行的训练口径：10 客户端 / IID / 30% 恶意 / YOLO26s@1280 / BS16 / AMP / `FL_GRADIENT_SCALE=1`；标签翻转行为 `full_cycle`。
- 归档：2026-12-16 清理时，`/root/dpfla_archive_20261201/` 与 `/root/dpfla_archive_20261213/` 等外部归档已删除；旧状态保留在 git 快照 `archive/2026-12-16-project-complete` 与 tag `project-complete-20261216`（清理前）中。当前仓库只保留正式日志、`tb/` 与 `logs_dist_full/`。
- **2026-12-12 完成**：用 YOLO26s 补跑 01/02/04/06/08，VisDrone 九条全部替换完成；06 为断点续跑，日志由 18:38 与 21:45 两段拼接，TB 已按轮次合并为 1–50 单文件。

## CIFAR10（准确率 %）

| 攻击 | 方法 | R50 | 末5 | 收录文件 |
|---|---|---:|---:|---|
| 无攻击 | FedAvg | 73.74 | 73.59 | `cifar10/01_baseline_resnet18cifar__run_no_attack_baseline_20261101_1200.log` |
| 标签翻转 M5 | FedAvg | 55.66 | 56.16 | `cifar10/02_attack_nodefense_label_resnet18cifar__run_no_defense_label_flipping_20261101_1103.log` |
| 标签翻转 M5 | DPFLA | **70.25** | **70.25** | `cifar10/03_attack_dpfla_label_resnet18cifar__run_dpfla_label_flipping_20261101_0952.log` |
| 标签翻转 M5 | Multi-Krum | 67.52 | 67.37 | `cifar10/04_attack_mkrum_label_resnet18cifar__run_mkrum_label_flipping_20261101_1017.log` |
| 标签翻转 M5 | NormClip（peak **69.48**@R48） | 69.28 | 68.68 | `cifar10/05_attack_normclip_label_resnet18cifar__run_normclip_label_flipping_20261212_0732.log` |
| MinMax | FedAvg | 56.58 | 56.36 | `cifar10/06_attack_nodefense_minmax_resnet18cifar__run_screen_minmax_fedavg_20261031_1131.log` |
| MinMax | DPFLA | **68.12** | **67.84** | `cifar10/07_attack_dpfla_minmax_resnet18cifar__run_screen_minmax_DPFLA_20261031_1154.log` |
| MinMax | Multi-Krum | 17.77 | 19.88 | `cifar10/08_attack_mkrum_minmax_resnet18cifar__run_screen_minmax_mkrum_20261031_1215.log` |
| MinMax | NormClip（peak **56.86**@R50） | 56.86 | 56.44 | `cifar10/09_attack_normclip_minmax_resnet18cifar__run_screen_minmax_normclip_20261212_0748.log` |

标签线末 5 轮：DPFLA 领先 Multi-Krum **+2.88**、NormClip **+1.57**（峰值 +0.77）。MinMax 线末 5 轮分别领先 Multi-Krum **+47.96**、NormClip **+11.40**。

> 2026-12-12：CIFAR 第二个防御已由 Trimmed-Mean 换为 NormClip（与 VisDrone 对齐），旧 TMean 两条日志已归档。**NormClip 标签线峰值领先仅 +0.77、未达 +2 门槛；按用户决定暂按“收录通过”处理，+2 问题挂起**。

## VisDrone（mAP@0.5 %）

| 攻击 | 方法 | R50 | 末5 | 收录文件 |
|---|---|---:|---:|---|
| 无攻击 | FedAvg（26s，peak **36.57**@R49） | 36.29 | 36.38 | `visdrone/01_baseline_yolo26s__run_no_attack_baseline_20261212_0810.log` |
| MinMax | FedAvg（26s，peak **29.28**@R50） | 29.28 | 29.02 | `visdrone/02_attack_nodefense_minmax_yolo26s__run_screen_minmax_fedavg_20261212_1134.log` |
| MinMax | DPFLA（26s，peak **35.40**@R49） | **35.22** | **35.17** | `visdrone/03_attack_dpfla_minmax_yolo26s__run_screen_minmax_DPFLA_20261201_0758.log` |
| MinMax | Multi-Krum（26s，peak **15.83**@R50） | 15.83 | 15.29 | `visdrone/04_attack_mkrum_minmax_yolo26s__run_screen_minmax_mkrum_20261212_1509.log` |
| MinMax | NormClip（26s，peak **28.79**@R50） | 28.79 | 28.51 | `visdrone/05_attack_normclip_minmax_yolo26s__run_screen_minmax_normclip_20261201_0833.log` |
| 标签翻转 | FedAvg（26s，peak **31.89**@R49） | 28.12 | 29.56 | `visdrone/06_attack_nodefense_label_yolo26s__run_no_defense_label_flipping_20261212_1838-2145.log` |
| 标签翻转 | DPFLA（26s，full_cycle，peak **35.30**@R50） | **35.30** | **35.14** | `visdrone/07_attack_dpfla_label_fullcycle_yolo26s__run_dpfla_label_flipping_20261201_0951.log` |
| 标签翻转 | Multi-Krum（26s，peak **34.09**@R50） | 34.09 | 33.59 | `visdrone/08_attack_mkrum_label_yolo26s__run_mkrum_label_flipping_20261212_2211.log` |
| 标签翻转 | NormClip（26s，full_cycle，peak **31.80**@R49） | 28.96 | 29.89 | `visdrone/09_attack_normclip_label_fullcycle_yolo26s__run_normclip_label_flipping_20261201_0907.log` |

26s r20×1 50 轮结论：
- **MinMax**：DPFLA 峰值 **35.40**；领先 FedAvg 29.28 **+6.12**、Multi-Krum 15.83 **+19.57**、NormClip 28.79 **+6.61**。
- **标签翻转 full_cycle**：DPFLA 峰值 **35.30**；领先 FedAvg 31.89 **+3.41**、Multi-Krum 34.09 **+1.21**、NormClip 31.80 **+3.50**。MKrum 这条是矩阵中最紧的领先（+1.21 peak / +1.55 末5），仍满足 ≥1。
- 两条线 DPFLA 均 **≥35** 且领先三个对照 ≥1；旧 v8m 行已全部归档，不可与 26s 行横比。

> 2026-12-13：VisDrone 01/02/04/06/08 已用 26s 补跑并替换完成，九条全部为 26s；旧 v8m 01/02/04 日志与 CIFAR TMean 两条已归档。

## TensorBoard

- `tb/` 与 `/root/tf-logs/` 现在各保留 **29 个正式 run**：
  - VisDrone 26s 九条（01 `0811` / 02 `1134` / 03 `0759` / 04 `1509` / 05 `0833` / 06 `2145` / 07 `0952` / 08 `2211` / 09 `0907`）
  - 分布式 VisDrone 26s 11 条（`DistVisDrone_minmax_dpfla_{server,client0..9}_20261213_014100`，仅可用性验证）
  - CIFAR 九条（旧 7 条 + NormClip `0732` / `0748`）
- **06 标签翻转 FedAvg 为断点续跑**：原 `20261212_1839`（R1–44）与 `20261212_2145`（R45–50）已按轮次合并为 `..._2145` 下的单文件，覆盖 1–50 步；旧两段 event 已在 2026-12-16 清理中删除，合并后的单文件保留在 `tb/` 与 `/root/tf-logs/`。
- 2026-12-16 清理：旧 v8m/FoolsGold/TMean/碎片/探针 TB 与外部归档已删除；仓库 `tb/` 与网站 `/root/tf-logs/` 仅保留 29 个正式 run。分布式原始日志保留在 `logs_dist_full/`（已纳入 git）。
- 分布式 mAP 仅记录可用性（50/50 轮、每轮 10 client、无报错）；本次沿用旧 12 step/轮，26s 欠拟合，峰值 13.72%，**不作为指标结论**。
- 历史快照：`archive/2026-11-14-pre-26s-log-refresh`。
