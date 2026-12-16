# run-test 脚本说明（最终矩阵）

清理后只保留最终验收矩阵用到的入口，数据集为 **CIFAR10** 与 **VisDrone**。

## 目录

- `run-test/cifar10/`
- `run-test/visdrone/`

## 保留的入口

### CIFAR10（ResNet18CIFAR）

- `run_no_attack_baseline.py`：无攻击基线
- `run_no_defense_label_flipping.py`：标签翻转、无防御
- `run_dpfla_label_flipping.py`：标签翻转 + DPFLA
- `run_mkrum_label_flipping.py`：标签翻转 + Multi-Krum
- `run_normclip_label_flipping.py`：标签翻转 + NormClip
- `run_screen_server_attack.py`：MinMax 线，`FL_RULE=fedavg|mkrum|normclip`
- `cifar_fed_hparams.py`：CIFAR 固定超参

### VisDrone（YOLO26s）

- `run_no_attack_baseline.py`：无攻击基线
- `run_no_defense_label_flipping.py`：标签翻转、无防御
- `run_dpfla_label_flipping.py`：标签翻转 + DPFLA
- `run_mkrum_label_flipping.py`：标签翻转 + Multi-Krum
- `run_normclip_label_flipping.py`：标签翻转 + NormClip
- `run_screen_server_attack.py`：MinMax 线，`FL_RULE=fedavg|mkrum|normclip`
- `visdrone_fed_hparams.py`：VisDrone 固定超参
- `detach_helper.py`：`nohup` 脱壳辅助（被上述入口引用）

## 运行方式

单条实验直接运行对应脚本即可；需要按九条矩阵顺序复现时，使用：

```bash
python scripts/matrix_fill_supervisor.py --dry-run   # 只看计划
python scripts/matrix_fill_supervisor.py             # 串行执行（带断点续跑）
```

VisDrone 分布式复现：

```bash
bash scripts/run_distributed_full.sh full visdrone
```

## 日志位置

- 正式矩阵日志：`log/visdrone/`、`log/cifar10/`
- 分布式原始日志：`logs_dist_full/`
- TensorBoard：`tb/`（git 备份）与 `/root/tf-logs/`（网站读取）

`logs_3/`、`logs_screen/`、`logs_dist_smoke/` 已在 2026-12-16 清理中删除。
