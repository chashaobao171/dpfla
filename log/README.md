# 正式验收日志索引（2026-12-01）

本目录收录最终验收矩阵日志：CIFAR10 9 条、VisDrone 9 条。VisDrone 自 2026-12-01 起完成 26s r20×1 替换；IPM 四条已归档，TMean 行由 NormClip 替换，标签翻转线占用原 IPM 位置。

- **命名规则（2026-12-02 起）**：本目录为 `<序号>_<攻击>_<方法>_<模型>__<原始日志名>.log`；`logs_3` 原始日志同步改为 `<实验名>_<模型>_<时间戳>.log`。模型 token 固定为 **`yolov8m` / `yolo26s` / `resnet18cifar`**；`__` 后保留原始名与时间戳，便于回溯。
- 恶意客户端比例均为 30%，不放大梯度。
- 主口径为末 5 轮均值，同时记录 R50 与峰值。
- CIFAR MinMax 线为 24 step/轮；无攻击基线为 48 step/轮；标签翻转线为 **M5 全类循环映射 + 48 step/轮**。
- VisDrone 旧 9 条为 v8m 12 step/轮；2026-12-01 起 **DPFLA / NormClip 四条**替换为 **26s r20×1 50 轮**（1 epoch/轮、LR8e-4、50 轮）。**两种口径不可横比**。
- 26s 行的训练口径：10 客户端 / IID / 30% 恶意 / YOLO26s@1280 / BS16 / AMP / `FL_GRADIENT_SCALE=1`；标签翻转行为 `full_cycle`。
- 归档：IPM 四条 + 旧 v8m 的 DPFLA/TMean 两条，以及本次清理的碎片日志/TB，统一在 `/root/dpfla_archive_20261201/`（未删除，提交前瘦身时可删）。
- **2026-11-14 起**：用 YOLO26s 重跑并逐个替换本目录日志；**本轮只替换 DPFLA**，且必须使用 **26s + r20×1（20 轮起、1 epoch/轮、LR8e-4）的完整日志**，未跑完不替换；11×3 日志不作为替换依据。CIFAR 非 YOLO，不参与 26s 替换；IPM 已弃用，待后续处理；其余方法（baseline/FedAvg/MKrum/TMean）何时替换待定。

## CIFAR10（准确率 %）

| 攻击 | 方法 | R50 | 末5 | 收录文件 |
|---|---|---:|---:|---|
| 无攻击 | FedAvg | 73.74 | 73.59 | `cifar10/01_baseline_resnet18cifar__run_no_attack_baseline_20261101_1200.log` |
| 标签翻转 M5 | FedAvg | 55.66 | 56.16 | `cifar10/02_attack_nodefense_label_resnet18cifar__run_no_defense_label_flipping_20261101_1103.log` |
| 标签翻转 M5 | DPFLA | **70.25** | **70.25** | `cifar10/03_attack_dpfla_label_resnet18cifar__run_dpfla_label_flipping_20261101_0952.log` |
| 标签翻转 M5 | Multi-Krum | 67.52 | 67.37 | `cifar10/04_attack_mkrum_label_resnet18cifar__run_mkrum_label_flipping_20261101_1017.log` |
| 标签翻转 M5 | Trimmed-Mean | 66.85 | 64.17 | `cifar10/05_attack_tmean_label_resnet18cifar__run_tmean_label_flipping_20261101_1041.log` |
| MinMax | FedAvg | 56.58 | 56.36 | `cifar10/06_attack_nodefense_minmax_resnet18cifar__run_screen_minmax_fedavg_20261031_1131.log` |
| MinMax | DPFLA | **68.12** | **67.84** | `cifar10/07_attack_dpfla_minmax_resnet18cifar__run_screen_minmax_DPFLA_20261031_1154.log` |
| MinMax | Multi-Krum | 17.77 | 19.88 | `cifar10/08_attack_mkrum_minmax_resnet18cifar__run_screen_minmax_mkrum_20261031_1215.log` |
| MinMax | Trimmed-Mean | 49.51 | 49.13 | `cifar10/09_attack_tmean_minmax_resnet18cifar__run_screen_minmax_tmean_20261031_1237.log` |

标签线末 5 轮：DPFLA 领先 Multi-Krum **+2.88**、Trimmed-Mean **+6.08**。MinMax 线末 5 轮分别领先 **+47.96 / +18.71**。

> 2026-12-02：CIFAR 第二个防御将与 VisDrone 对齐，由 **Trimmed-Mean 换为 NormClip**；05（标签翻转）与 09（MinMax）两行待 50 轮 NormClip 跑完后替换，模型仍为 ResNet18CIFAR。

## VisDrone（mAP@0.5 %）

| 攻击 | 方法 | R50 | 末5 | 收录文件 |
|---|---|---:|---:|---|
| 无攻击 | FedAvg（v8m） | 39.65 | 39.12 | `visdrone/01_baseline_yolov8m__run_no_attack_baseline_20261031_1258.log` |
| MinMax | FedAvg（v8m） | 30.23 | 29.89 | `visdrone/02_attack_nodefense_minmax_yolov8m__run_screen_minmax_fedavg_20261031_1729.log` |
| MinMax | DPFLA（26s，peak **35.40**@R49） | **35.22** | **35.17** | `visdrone/03_attack_dpfla_minmax_yolo26s__run_screen_minmax_DPFLA_20261201_0758.log` |
| MinMax | Multi-Krum（v8m，26s 待跑） | 14.09 | 13.86 | `visdrone/04_attack_mkrum_minmax_yolov8m__run_screen_minmax_mkrum_20261031_2212.log` |
| MinMax | NormClip（26s，peak **28.79**@R50） | 28.79 | 28.51 | `visdrone/05_attack_normclip_minmax_yolo26s__run_screen_minmax_normclip_20261201_0833.log` |
| 标签翻转 | FedAvg | — | — | 待补（26s 未跑，命名 `06_attack_nodefense_label_yolo26s__*.log`） |
| 标签翻转 | DPFLA（26s，full_cycle，peak **35.30**@R50） | **35.30** | **35.14** | `visdrone/07_attack_dpfla_label_fullcycle_yolo26s__run_dpfla_label_flipping_20261201_0951.log` |
| 标签翻转 | Multi-Krum | — | — | 待补（26s 未跑，命名 `08_attack_mkrum_label_yolo26s__*.log`） |
| 标签翻转 | NormClip（26s，full_cycle，peak **31.80**@R49） | 28.96 | 29.89 | `visdrone/09_attack_normclip_label_fullcycle_yolo26s__run_normclip_label_flipping_20261201_0907.log` |

26s r20×1 50 轮结论：MinMax 线 DPFLA 峰值 **35.40** vs NormClip **28.79**（+6.61）；标签翻转 full_cycle 线 DPFLA **35.30** vs NormClip **31.80**（+3.50）。DPFLA 两条线均 **≥35** 且领先 ≥1。旧 v8m 行的 +23.99/+10.15 仅作历史记录，不可与 26s 行横比。

> 2026-12-01：IPM 四条（原 06–09）与旧 v8m 的 DPFLA MinMax / TMean MinMax 已移入 `/root/dpfla_archive_20261201/`；IPM 位置改为标签翻转线，TMean 由 NormClip 替换，矩阵保持 9 行。06/08 两条（标签翻转 FedAvg / Multi-Krum）待 26s 重跑后补入。

## TensorBoard

- 当前 `tb/` 与 `/root/tf-logs/` 的 VisDrone 仅保留 **4 条 26s 完整 run**（单文件 1–50）：DPFLA MinMax `20261201_0759`、NormClip MinMax `20261201_0833`、NormClip full_cycle `20261201_0907`、DPFLA full_cycle `20261201_0952`。
- 已归档（未删除，提交前瘦身可删）：26s 碎片/中止/已放弃 run 在 `/root/dpfla_archive_20261201/tb_26s_fragments/`（22 个）与 `tf_logs_26s_fragments/`（11 个）；VisDrone v8m 9 条在 `/root/dpfla_archive_20261201/tf_logs_visdrone_v8m/`。
- 历史快照：`archive/2026-11-14-pre-26s-log-refresh`。
