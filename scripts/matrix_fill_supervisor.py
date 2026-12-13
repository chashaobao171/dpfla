#!/usr/bin/env python3
"""矩阵补齐自动队列（2026-12-12）

按 `log/` 九条矩阵的缺口串行补齐 7 条实验：

CIFAR10（ResNet18CIFAR，先跑；单条约 20-25 分钟）：
  05 标签翻转 + NormClip
  09 MinMax  + NormClip
VisDrone（YOLO26s r20x1，后跑；单条约 4.1-4.2 小时）：
  01 无攻击基线 / 02 MinMax+FedAvg / 04 MinMax+MKrum
  06 标签翻转+FedAvg / 08 标签翻转+MKrum

断点续跑：
- 每条实验独立 FL_CKPT_PATH，fl_core 每轮覆盖保存；
- 启动前读 checkpoint：已完成 50 轮 → 跳过；否则 FL_RESUME=1 从下一轮续跑；
- 进程崩溃/主机重启后，重新执行本脚本即可继续（最多重试 MAX_ATTEMPTS 次）。

用法（GPU 主机，非沙箱）：
  tmux new -s matrix_fill '/root/miniconda3/bin/python3 scripts/matrix_fill_supervisor.py'
  # 只看计划与断点状态，不启动训练：
  /root/miniconda3/bin/python3 scripts/matrix_fill_supervisor.py --dry-run

产物：
  logs_screen/matrix_fill_state.json      # 队列状态（当前实验/轮次/ETA/完成汇总）
  logs_screen/<job>_<时间戳>.console.log  # 入口脚本 stdout/stderr
  logs_3/<dataset>/<tag>_<模型>_<时间戳>.log  # 训练日志（server.py 生成）
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs_screen"
CKPT_DIR = ROOT / "checkpoints"
STATE_PATH = LOG_DIR / "matrix_fill_state.json"

PYTHON = sys.executable
ROUNDS = 50
MAX_ATTEMPTS = 2
TIMEOUT_MIN = {"cifar10": 180, "visdrone": 480, "dist": 1200}
# 静态预估（来自历史实测）：CIFAR 50 轮 ~23 分钟；VisDrone 26s 50 轮 ~248 分钟；
# 分布式 VisDrone 50 轮 ~840 分钟（旧 v8m 42/50 用 12h，26s 预计略快）
EST_MIN = {"cifar10": 23, "visdrone": 248, "dist": 840}

DIST_DIR = ROOT / "logs_dist_full" / "full50" / "visdrone" / "minmax" / "dpfla"
DIST_ROUNDS = 50

COMMON_ENV = {
    "FL_ATTACHED": "1",
    "FL_GLOBAL_ROUNDS": str(ROUNDS),
    "FL_NUM_WORKERS": "10",
    "FL_FRAC_WORKERS": "1.0",
    "FL_MALICIOUS_RATE": "0.3",
    "FL_MALICIOUS_BEHAVIOR_RATE": "1.0",
    "FL_GRADIENT_SCALE": "1",
    "TZ": "Asia/Shanghai",
    "PYTHONUNBUFFERED": "1",
}

CIFAR_ENV = {
    "CIFAR_MODEL": "ResNet18CIFAR",
    "FL_LOCAL_EPOCHS": "1",
    "FL_TRAIN_BATCH_SIZE": "64",
    "FL_TEST_BATCH_SIZE": "1000",
    "FL_LOCAL_LR": "0.01",
    "FL_LOCAL_STEPS": "24",
}

VD_ENV = {
    "YOLO_MODEL_FAMILY": "26",
    "YOLO_MODEL_SIZE": "s",
    "FL_REQUIRE_YOLO_FAMILY": "26",
    "FL_IMG_SIZE": "1280",
    "FL_AMP": "1",
    "FL_TRAIN_BATCH_SIZE": "16",
    "FL_TEST_BATCH_SIZE": "64",
    "FL_CPU_THREADS": "16",
    "FL_DATALOADER_WORKERS": "6",
    "FL_LOCAL_EPOCHS": "1",
    "FL_LOCAL_STEPS": "0",
    "FL_LOCAL_LR": "0.0008",
    "FL_FLIP_RATIO": "1.0",
    "OMP_NUM_THREADS": "16",
    "MKL_NUM_THREADS": "16",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}

# CIFAR 标签线正式映射：M5 全类循环（与 03/04/05 一致）
CIFAR_M5 = '{"0":1,"1":2,"2":3,"3":4,"4":5,"5":6,"6":7,"7":8,"8":9,"9":0}'

JOBS = [
    # ---------------- CIFAR10（先跑，快） ----------------
    dict(
        id="cifar_label_normclip", dataset="cifar10",
        desc="05 标签翻转 + NormClip",
        script="run-test/cifar10/run_normclip_label_flipping.py",
        tag="run_normclip_label_flipping",
        ckpt="checkpoints/cifar10_label_normclip_r50.pt",
        env={"FL_LOCAL_STEPS": "48", "FL_FLIP_MAPPING": CIFAR_M5},
    ),
    dict(
        id="cifar_minmax_normclip", dataset="cifar10",
        desc="09 MinMax + NormClip",
        script="run-test/cifar10/run_screen_server_attack.py",
        tag="run_screen_minmax_normclip",
        ckpt="checkpoints/cifar10_minmax_normclip_r50.pt",
        env={"FL_SERVER_ATTACK": "minmax", "FL_RULE": "normclip", "FL_LOCAL_STEPS": "24"},
    ),
    # ---------------- VisDrone 26s r20x1 ----------------
    dict(
        id="visdrone_baseline", dataset="visdrone",
        desc="01 无攻击基线",
        script="run-test/visdrone/run_no_attack_baseline.py",
        tag="run_no_attack_baseline",
        ckpt="checkpoints/baseline_fedavg_r20x1.pt",
        env={},
    ),
    dict(
        id="visdrone_minmax_fedavg", dataset="visdrone",
        desc="02 MinMax + FedAvg",
        script="run-test/visdrone/run_screen_server_attack.py",
        tag="run_screen_minmax_fedavg",
        ckpt="checkpoints/minmax_fedavg_r20x1.pt",
        env={"FL_SERVER_ATTACK": "minmax", "FL_RULE": "fedavg"},
    ),
    dict(
        id="visdrone_minmax_mkrum", dataset="visdrone",
        desc="04 MinMax + Multi-Krum",
        script="run-test/visdrone/run_screen_server_attack.py",
        tag="run_screen_minmax_mkrum",
        ckpt="checkpoints/minmax_mkrum_r20x1.pt",
        env={"FL_SERVER_ATTACK": "minmax", "FL_RULE": "mkrum"},
    ),
    dict(
        id="visdrone_label_fedavg", dataset="visdrone",
        desc="06 标签翻转 + FedAvg",
        script="run-test/visdrone/run_no_defense_label_flipping.py",
        tag="run_no_defense_label_flipping",
        ckpt="checkpoints/label_flip_full_cycle_fedavg_r20x1.pt",
        env={"FL_FLIP_PATTERN": "full_cycle"},
    ),
    dict(
        id="visdrone_label_mkrum", dataset="visdrone",
        desc="08 标签翻转 + Multi-Krum",
        script="run-test/visdrone/run_mkrum_label_flipping.py",
        tag="run_mkrum_label_flipping",
        ckpt="checkpoints/label_flip_full_cycle_mkrum_r20x1.pt",
        env={"FL_FLIP_PATTERN": "full_cycle"},
    ),
    # ---------------- 队尾：分布式 26s 可用性补跑 ----------------
    # 与旧分布式 VisDrone 同构（10 客户端 / MinMax+DPFLA / 50 轮 / 12 step/轮），
    # 模型由 v8m 改为 26s；脚本内部已默认 YOLO_MODEL_FAMILY=26 / SIZE=s / 18h 超时。
    dict(
        id="dist_visdrone_26s", dataset="dist",
        desc="分布式 VisDrone MinMax+DPFLA（26s，50轮）",
        cmd=["bash", "scripts/run_distributed_full.sh", "full", "visdrone"],
        dist=True,
    ),
]

CURRENT_PROC: subprocess.Popen | None = None

ROUND_RE = re.compile(r"Global training round\s*:\s*(\d+)/(\d+)")
ACC_RE = re.compile(r"Round\s+(\d+)/\d+\s*-\s*(?:📊\s*mAP@0\.5|准确率)\s*:\s*([0-9.]+)%")


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now_str()}] {msg}", flush=True)


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str))
    tmp.replace(path)


def ckpt_info(path: Path) -> dict:
    """读取 checkpoint 的已完成轮数/曲线；不存在或损坏时返回空。"""
    if not path.exists():
        return {}
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        log(f"⚠ 读取 checkpoint 失败 {path.name}: {exc}")
        return {}
    acc = [float(x) for x in (ck.get("global_accuracies") or [])]
    return {
        "done_rounds": int(ck.get("epoch", -1)) + 1,
        "acc": acc,
        "peak": max(acc) if acc else None,
        "last5": sum(acc[-5:]) / len(acc[-5:]) if acc else None,
    }


def dist_info(exclude: set | None = None) -> dict:
    """读取分布式 orchestrator 的 rounds.jsonl；取最新一份（排除启动前已有文件）。"""
    exclude = exclude or set()
    if not DIST_DIR.exists():
        return {}
    files = [p for p in DIST_DIR.glob("*/rounds.jsonl") if p not in exclude]
    if not files:
        return {}
    path = max(files, key=lambda p: p.stat().st_mtime)
    rounds, metrics = [], []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            d = json.loads(line)
        except Exception:
            continue
        if "round" in d:
            rounds.append(int(d["round"]))
        ev = d.get("eval") or {}
        if isinstance(ev, dict) and "metric" in ev:
            metrics.append(float(ev["metric"]))
    return {
        "path": path,
        "last_round": max(rounds) if rounds else 0,
        "metrics": metrics,
        "peak": max(metrics) if metrics else None,
        "last5": sum(metrics[-5:]) / len(metrics[-5:]) if metrics else None,
        "last_metric": metrics[-1] if metrics else None,
    }


def build_env(job: dict, resume: bool) -> dict:
    env = os.environ.copy()
    env.update(COMMON_ENV)
    env.update(CIFAR_ENV if job["dataset"] == "cifar10" else VD_ENV)
    env.update(job.get("env") or {})
    env["FL_GLOBAL_ROUNDS"] = str(ROUNDS)
    env["FL_CKPT_PATH"] = job["ckpt"]
    env["FL_RESUME"] = "1" if resume else "0"
    env["FL_ATTACHED"] = "1"
    return env


def find_log_file(dataset: str, tag: str, before: set, started: float, proc: subprocess.Popen, timeout: float = 300):
    log_dir = ROOT / "logs_3" / dataset
    deadline = time.time() + timeout
    while time.time() < deadline:
        candidates = [
            p for p in log_dir.glob(f"{tag}_*.log")
            if p not in before and p.stat().st_mtime >= started - 5
        ]
        if candidates:
            return max(candidates, key=lambda p: p.stat().st_mtime)
        if proc.poll() is not None:
            return None
        time.sleep(2)
    return None


def parse_progress(log_path: Path) -> tuple[int, float | None]:
    """从日志尾部解析当前轮次与最近一次指标。"""
    if not log_path or not log_path.exists():
        return 0, None
    try:
        size = log_path.stat().st_size
        with open(log_path, encoding="utf-8", errors="ignore") as f:
            f.seek(max(0, size - 262144))
            chunk = f.read()
    except Exception:
        return 0, None
    rounds = [int(m.group(1)) for m in ROUND_RE.finditer(chunk)]
    accs = [float(m.group(2)) for m in ACC_RE.finditer(chunk)]
    return (max(rounds) if rounds else 0), (accs[-1] if accs else None)


def kill_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=30)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


def launch(job: dict, state: dict) -> tuple[int, float]:
    """启动一次入口脚本并跟踪进度；返回 (退出码, 本次耗时分钟)。"""
    global CURRENT_PROC
    ckpt_path = ROOT / job["ckpt"]
    resume = ckpt_path.exists()
    env = build_env(job, resume)

    log_dir = ROOT / "logs_3" / job["dataset"]
    before = set(log_dir.glob("*.log"))
    console_path = LOG_DIR / f"{job['id']}_{datetime.now():%Y%m%d_%H%M%S}.console.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    log(f"启动 {job['id']}（{job['desc']}）resume={int(resume)} ckpt={job['ckpt']}")
    started = time.time()
    with open(console_path, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(
            [PYTHON, "-u", job["script"]],
            cwd=str(ROOT), env=env,
            stdout=f, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    CURRENT_PROC = proc

    state["current"] = {
        "id": job["id"], "desc": job["desc"], "dataset": job["dataset"],
        "started_at": now_str(), "round": 0, "total": ROUNDS,
        "ckpt": job["ckpt"], "resume": resume,
        "console": str(console_path), "log": "",
    }
    atomic_write_json(STATE_PATH, state)

    train_log = find_log_file(job["dataset"], job["tag"], before, started, proc)
    if train_log is None:
        log(f"✗ {job['id']} 未找到训练日志；console: {console_path}")
        kill_group(proc)
        CURRENT_PROC = None
        return 1, (time.time() - started) / 60
    state["current"]["log"] = str(train_log)
    atomic_write_json(STATE_PATH, state)
    log(f"训练日志: {train_log}")

    timeout_sec = TIMEOUT_MIN.get(job["dataset"], 480) * 60
    while proc.poll() is None:
        round_no, metric = parse_progress(train_log)
        if round_no:
            elapsed_min = (time.time() - started) / 60
            per_round = elapsed_min / max(round_no, 1)
            state["current"].update({
                "round": round_no,
                "metric": metric,
                "elapsed_min": round(elapsed_min, 1),
                "eta_min": round(per_round * max(ROUNDS - round_no, 0), 1),
            })
            atomic_write_json(STATE_PATH, state)
        if time.time() - started > timeout_sec:
            log(f"✗ {job['id']} 超时 {timeout_sec / 60:.0f} 分钟，终止（checkpoint 保留）")
            kill_group(proc)
            CURRENT_PROC = None
            return 124, (time.time() - started) / 60
        time.sleep(20)

    CURRENT_PROC = None
    return proc.returncode, (time.time() - started) / 60


def launch_dist(job: dict, state: dict) -> tuple[int, float]:
    """启动分布式 orchestrator（bash 脚本），按 rounds.jsonl 跟踪进度。"""
    global CURRENT_PROC
    before = set(DIST_DIR.glob("*/rounds.jsonl")) if DIST_DIR.exists() else set()
    console_path = LOG_DIR / f"{job['id']}_{datetime.now():%Y%m%d_%H%M%S}.console.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PATH"] = "/root/miniconda3/bin:" + env.get("PATH", "")
    env["TZ"] = "Asia/Shanghai"
    env["PYTHONUNBUFFERED"] = "1"

    log(f"启动 {job['id']}（{job['desc']}）cmd={' '.join(job['cmd'])}")
    started = time.time()
    with open(console_path, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(
            job["cmd"], cwd=str(ROOT), env=env,
            stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
        )
    CURRENT_PROC = proc

    state["current"] = {
        "id": job["id"], "desc": job["desc"], "dataset": job["dataset"],
        "started_at": now_str(), "round": 0, "total": DIST_ROUNDS,
        "ckpt": None, "resume": False, "console": str(console_path), "log": "",
    }
    atomic_write_json(STATE_PATH, state)

    timeout_sec = TIMEOUT_MIN["dist"] * 60
    while proc.poll() is None:
        info = dist_info(before)
        round_no = info.get("last_round", 0)
        if round_no:
            elapsed_min = (time.time() - started) / 60
            per_round = elapsed_min / max(round_no, 1)
            state["current"].update({
                "round": round_no,
                "metric": info.get("last_metric"),
                "elapsed_min": round(elapsed_min, 1),
                "eta_min": round(per_round * max(DIST_ROUNDS - round_no, 0), 1),
                "log": str(info.get("path", "")),
            })
            atomic_write_json(STATE_PATH, state)
        if time.time() - started > timeout_sec:
            log(f"✗ {job['id']} 超时 {timeout_sec / 60:.0f} 分钟，终止")
            kill_group(proc)
            CURRENT_PROC = None
            return 124, (time.time() - started) / 60
        time.sleep(30)

    CURRENT_PROC = None
    return proc.returncode, (time.time() - started) / 60


def run_job(job: dict, state: dict) -> str:
    """返回 completed / skipped / failed。"""
    if job.get("dist"):
        info = dist_info()
        if info.get("last_round", 0) >= DIST_ROUNDS:
            log(f"跳过 {job['id']}：分布式已完成 {info['last_round']}/{DIST_ROUNDS} 轮")
            state.setdefault("skipped", []).append({
                "id": job["id"], "done_rounds": info["last_round"], "reason": "已完成",
            })
            state["current"] = None
            atomic_write_json(STATE_PATH, state)
            return "skipped"

        ret, duration_min = launch_dist(job, state)
        info = dist_info()
        done = info.get("last_round", 0)
        if done >= DIST_ROUNDS:
            state.setdefault("completed", []).append({
                "id": job["id"], "desc": job["desc"], "rounds": done,
                "peak": info.get("peak"), "last5": info.get("last5"),
                "duration_min": round(duration_min, 1),
                "finished_at": now_str(),
            })
            state["current"] = None
            atomic_write_json(STATE_PATH, state)
            log(f"✓ {job['id']} 完成 {done}/{DIST_ROUNDS}，peak={info.get('peak')}，last5={info.get('last5')}")
            return "completed"

        state.setdefault("failed", []).append({
            "id": job["id"], "desc": job["desc"],
            "done_rounds": done, "reason": f"分布式未跑满（exit={ret}）；无断点，重跑会从头开始",
        })
        state["current"] = None
        atomic_write_json(STATE_PATH, state)
        log(f"✗ {job['id']} 失败（exit={ret}, {done}/{DIST_ROUNDS}）")
        return "failed"

    info = ckpt_info(ROOT / job["ckpt"])
    if info.get("done_rounds", 0) >= ROUNDS:
        log(f"跳过 {job['id']}：checkpoint 已完成 {info['done_rounds']}/{ROUNDS} 轮")
        state.setdefault("skipped", []).append({
            "id": job["id"], "done_rounds": info["done_rounds"], "reason": "已完成",
        })
        state["current"] = None
        atomic_write_json(STATE_PATH, state)
        return "skipped"

    for attempt in range(1, MAX_ATTEMPTS + 1):
        ret, duration_min = launch(job, state)
        info = ckpt_info(ROOT / job["ckpt"])
        done = info.get("done_rounds", 0)
        if done >= ROUNDS:
            state.setdefault("completed", []).append({
                "id": job["id"], "desc": job["desc"], "rounds": done,
                "peak": info.get("peak"), "last5": info.get("last5"),
                "duration_min": round(duration_min, 1),
                "finished_at": now_str(),
            })
            state["current"] = None
            atomic_write_json(STATE_PATH, state)
            log(f"✓ {job['id']} 完成 {done}/{ROUNDS}，peak={info.get('peak')}，last5={info.get('last5')}")
            return "completed"
        log(f"⚠ {job['id']} 第 {attempt}/{MAX_ATTEMPTS} 次未完成（exit={ret}, {done}/{ROUNDS} 轮），续跑")

    state.setdefault("failed", []).append({
        "id": job["id"], "desc": job["desc"],
        "done_rounds": info.get("done_rounds", 0), "reason": f"重试 {MAX_ATTEMPTS} 次仍未完成",
    })
    state["current"] = None
    atomic_write_json(STATE_PATH, state)
    log(f"✗ {job['id']} 失败，保留 checkpoint 以便下次续跑")
    return "failed"


def dry_run() -> None:
    total_min = 0.0
    print(f"计划共 {len(JOBS)} 条（{ROUNDS} 轮/条），按顺序：")
    for i, job in enumerate(JOBS, 1):
        if job.get("dist"):
            info = dist_info()
            done = info.get("last_round", 0)
            status = "已完成" if done >= DIST_ROUNDS else "从头跑（分布式无断点）"
            if done < DIST_ROUNDS:
                total_min += EST_MIN["dist"]
        else:
            info = ckpt_info(ROOT / job["ckpt"])
            done = info.get("done_rounds", 0)
            status = "已完成" if done >= ROUNDS else (f"续跑 {done}/{ROUNDS}" if done else "从头跑")
            if done < ROUNDS:
                total_min += EST_MIN[job["dataset"]]
        print(f"  {i}. {job['id']:<24} {job['desc']:<22} [{job['dataset']}] {status}")
    print(f"静态预估剩余合计：{total_min / 60:.1f} 小时（CIFAR≈{EST_MIN['cifar10']}min/条，VisDrone≈{EST_MIN['visdrone']}min/条，分布式≈{EST_MIN['dist']}min）")


def main() -> int:
    parser = argparse.ArgumentParser(description="补齐 log 矩阵缺口的串行队列")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划与断点状态，不启动训练")
    parser.add_argument("--only", default="", help="只跑指定 id（逗号分隔）")
    args = parser.parse_args()

    if args.dry_run:
        dry_run()
        return 0

    only = {x.strip() for x in args.only.split(",") if x.strip()}
    jobs = [j for j in JOBS if not only or j["id"] in only]

    state = {
        "status": "running",
        "started_at": now_str(),
        "order": [j["id"] for j in jobs],
        "current": None,
        "completed": [],
        "skipped": [],
        "failed": [],
    }
    atomic_write_json(STATE_PATH, state)
    log(f"队列启动：{len(jobs)} 条，state={STATE_PATH}")

    interrupted = False
    try:
        for job in jobs:
            run_job(job, state)
    except KeyboardInterrupt:
        interrupted = True
        log("收到 Ctrl-C，终止当前实验（checkpoint 保留）")
        if CURRENT_PROC is not None:
            kill_group(CURRENT_PROC)
        state["status"] = "interrupted"
        state["updated_at"] = now_str()
        atomic_write_json(STATE_PATH, state)

    if not interrupted:
        state["status"] = "done"
    state["finished_at"] = now_str()
    atomic_write_json(STATE_PATH, state)

    ok = len(state.get("completed", [])) + len(state.get("skipped", []))
    log(f"队列结束：完成/跳过 {ok}/{len(jobs)}，失败 {len(state.get('failed', []))}")
    return 0 if not state.get("failed") else 1


if __name__ == "__main__":
    sys.exit(main())
