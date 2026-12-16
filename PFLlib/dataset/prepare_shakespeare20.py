"""从完整 Shakespeare 客户端中抽样，生成固定编号的子集。

用法：
  python prepare_shakespeare20.py --src /root/autodl-tmp/data/shakespeare \
      --dst /root/autodl-tmp/data/shakespeare20 --num-clients 20 --seed 0
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="/root/autodl-tmp/data/shakespeare")
    parser.add_argument("--dst", default="/root/autodl-tmp/data/shakespeare20")
    parser.add_argument("--num-clients", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    all_ids = list(range(len(list((src / "train").glob("*.npz")))))
    if args.num_clients > len(all_ids):
        raise ValueError(f"num_clients={args.num_clients} > available={len(all_ids)}")

    selected = random.Random(args.seed).sample(all_ids, args.num_clients)
    print(f"selected {args.num_clients}/{len(all_ids)} clients: {selected}")

    for split in ("train", "test"):
        out_dir = dst / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for new_id, old_id in enumerate(selected):
            data = np.load(src / split / f"{old_id}.npz", allow_pickle=True)["data"].tolist()
            np.savez_compressed(out_dir / f"{new_id}.npz", data=data)

    print(f"saved to {dst}")


if __name__ == "__main__":
    main()
