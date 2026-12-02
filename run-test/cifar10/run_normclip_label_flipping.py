"""
CIFAR10 + ResNet18CIFAR + 标签翻转攻击 + Norm-Clip 防御

口径与 run_no_defense_label_flipping.py 完全一致（仅聚合规则不同，单变量对比）：
10 客户端 / 50 轮 / 1 local epoch / lr 0.01 / BS 64 / IID；
30% 恶意、行为率 100%、**FL_GRADIENT_SCALE=1（不放大）**；翻转映射由 FL_FLIP_MAPPING 控制
（正式 M5 线需设 {"0":1,"1":2,...,"9":0}，不设则用 cifar_fed_hparams 默认 {5:3}）。

Norm-Clip 参数：阈值默认 kappa × median(||delta_i||)，kappa 由 FL_NORMCLIP_KAPPA 控制（默认 1.0，
与 VisDrone 的 NormClip 口径一致）；也可用 FL_NORMCLIP_THRESHOLD 直接指定阈值。
"""

import sys
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CIF = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)
sys.path.insert(0, _CIF)

# 与已归档的 CIFAR 标签线（03/04/05）对齐：50 轮、48 step/轮、M5 全类循环映射。
# 均可被同名环境变量覆盖（FL_GLOBAL_ROUNDS / FL_LOCAL_STEPS / FL_FLIP_MAPPING）。
os.environ.setdefault("FL_GLOBAL_ROUNDS", "50")
os.environ.setdefault("FL_LOCAL_STEPS", "48")
os.environ.setdefault(
    "FL_FLIP_MAPPING",
    '{"0":1,"1":2,"2":3,"3":4,"4":5,"5":6,"6":7,"7":8,"8":9,"9":0}',
)

import time
import torch

from cifar_fed_hparams import (
    DATASET_NAME,
    MODEL_NAME,
    NUM_WORKERS,
    FRAC_WORKERS,
    GLOBAL_ROUNDS,
    LOCAL_EPOCHS,
    MALICIOUS_RATE,
    MALICIOUS_BEHAVIOR_RATE,
    FLIP_MAPPING,
    FLIP_RATIO,
    apply_arguments_patch,
    apply_common_env,
    print_config,
)

device = "cuda" if torch.cuda.is_available() else "cpu"

apply_arguments_patch(device)
apply_common_env()

from server import run_exp

print_config(
    "标签翻转攻击",
    "Norm-Clip 防御",
    extra_lines=[
        f"- 设备: {device}",
        f"- 翻转映射: {FLIP_MAPPING}（flip_ratio={FLIP_RATIO}）",
        f"- 恶意行为率: {MALICIOUS_BEHAVIOR_RATE:.2f}",
        f"- kappa: {os.environ.get('FL_NORMCLIP_KAPPA', '1.0')}（阈值=kappa×median(norm)）",
    ],
)

start_time = time.time()

try:
    run_exp(
        num_workers=NUM_WORKERS,
        frac_workers=FRAC_WORKERS,
        attack_type='label_flipping',
        rule='normclip',
        replace_method={'mapping': FLIP_MAPPING, 'flip_ratio': FLIP_RATIO},
        dataset={'dataset_name': DATASET_NAME, 'model_name': MODEL_NAME},
        malicious_rate=MALICIOUS_RATE,
        malicious_behavior_rate=MALICIOUS_BEHAVIOR_RATE,
        global_round=GLOBAL_ROUNDS,
        local_epoch=LOCAL_EPOCHS,
        untarget=False,
        experiment_tag=os.path.splitext(os.path.basename(__file__))[0],
    )
    elapsed = time.time() - start_time
    print(f"\n✓ 测试完成，总耗时: {elapsed / 60:.1f} 分钟")
except KeyboardInterrupt:
    print("\n测试被中断")
except Exception as e:
    print(f"\n测试失败: {e}")
    import traceback

    traceback.print_exc()
