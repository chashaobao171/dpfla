import copy
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from flcore.servers.tbwriter import TBWriter

from flcore.clients.clientdpfla import clientDPFLA
from flcore.servers.dpfla_core import DPFLA as DPFLA_CORE
from flcore.servers.serverbase import Server
from utils.data_utils import read_client_data


class DPFLA(Server):
    """DPFLA server for PFLlib (Shakespeare + LSTM)."""

    def __init__(self, args, times):
        super().__init__(args, times)

        # Deterministic malicious client selection (empty for clean runs).
        num_malicious = int(getattr(args, "malicious_ratio", 0.0) * self.num_clients)
        rng = np.random.RandomState(getattr(args, "seed", 0))
        args.malicious_ids = set(
            rng.choice(np.arange(self.num_clients), num_malicious, replace=False).tolist()
        )
        if num_malicious:
            print(f"Malicious clients ({num_malicious}): {sorted(args.malicious_ids)}")

        self.set_slow_clients()
        self.set_clients(clientDPFLA)
        self.dpfla = DPFLA_CORE()
        self.Budget = []
        self.score_history = []
        self._test_loader = None

        self.writer = None
        tb_logdir = getattr(args, "tb_logdir", "")
        if tb_logdir:
            tag = getattr(args, "run_tag", "")
            if not tag and getattr(args, "malicious_ratio", 0) > 0:
                tag = f"label_flip_mr-{args.malicious_ratio}"
            run_name = (
                f"{self.dataset}_{getattr(args, 'model_name', 'LSTM')}_{self.algorithm}"
                + (f"_{tag}" if tag else "")
                + f"_{time.strftime('%Y%m%d_%H%M')}"
            )
            self.writer = TBWriter(os.path.join(tb_logdir, run_name))
            print(f"TensorBoard logdir: {self.writer.path}")

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

    def evaluate(self):
        """Evaluate the global model once on the concatenated test set.

        PFLlib's default per-client evaluation computes an 80-class AUC for
        every client, which dominates runtime on Shakespeare. For this task
        global accuracy/loss is sufficient.
        """
        if self._test_loader is None:
            test_sets = [
                read_client_data(self.dataset, i, is_train=False)
                for i in range(self.num_clients)
            ]
            # Large eval batch only affects evaluation speed, not training.
            self._test_loader = DataLoader(
                ConcatDataset(test_sets),
                batch_size=256,
                shuffle=False,
                drop_last=False,
            )
        loader = self._test_loader
        self.global_model.eval()
        correct = 0
        total = 0
        loss_sum = 0.0
        with torch.no_grad():
            for x, y in loader:
                x = x.to(self.device)
                y = y.to(self.device)
                output = self.global_model(x)
                loss = torch.nn.functional.cross_entropy(output, y)
                loss_sum += float(loss.item()) * y.shape[0]
                correct += int((torch.argmax(output, dim=1) == y).sum().item())
                total += int(y.shape[0])
        acc = correct / max(total, 1)
        self.rs_test_acc.append(acc)
        self.rs_train_loss.append(loss_sum / max(total, 1))
        print(f"Global test accuracy: {acc:.4f}  loss: {loss_sum / max(total, 1):.4f}")

    def train(self):
        for i in range(self.global_rounds + 1):
            s_t = time.time()
            self.selected_clients = self.select_clients()
            self.send_models()

            eval_time = 0.0
            if i % self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate global model")
                eval_start = time.time()
                self.evaluate()
                eval_time = time.time() - eval_start
                if self.writer is not None:
                    self.writer.add_scalar("test_acc", self.rs_test_acc[-1] * 100.0, i)
                    self.writer.add_scalar("train_loss", self.rs_train_loss[-1], i)

            train_start = time.time()
            for client in self.selected_clients:
                client.train()
            train_time = time.time() - train_start

            agg_start = time.time()
            self.receive_models()
            self.aggregate_parameters()
            agg_time = time.time() - agg_start
            print(
                f"[profile] eval={eval_time:.1f}s client_train={train_time:.1f}s "
                f"aggregate={agg_time:.1f}s"
            )

            self.Budget.append(time.time() - s_t)
            print("-" * 25, "time cost", "-" * 25, self.Budget[-1])

            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break

        print("\nBest accuracy.")
        print(max(self.rs_test_acc))
        print("\nAverage time cost per round.")
        print(sum(self.Budget[1:]) / max(len(self.Budget[1:]), 1))

        self.save_results()
        self.save_global_model()
        self.save_score_history()
        if self.writer is not None:
            self.writer.close()

    def save_score_history(self):
        if not self.score_history:
            return
        result_path = os.path.join("..", "results")
        os.makedirs(result_path, exist_ok=True)
        file_path = os.path.join(
            result_path,
            f"{self.dataset}_{self.algorithm}_{self.goal}_{self.times}_scores.json",
        )
        with open(file_path, "w") as f:
            json.dump(self.score_history, f, indent=2)
        print(f"DPFLA score history saved to {file_path}")

    def aggregate_parameters(self):
        assert len(self.uploaded_models) > 0

        global_snapshot = copy.deepcopy(self.global_model)
        client_by_id = {client.id: client for client in self.clients}
        clients_types = []
        for cid in self.uploaded_ids:
            client = client_by_id.get(cid)
            clients_types.append(
                "attacker" if client is not None and getattr(client, "is_malicious", False) else "honest"
            )

        scores = self.dpfla.score(
            global_snapshot,
            copy.deepcopy(self.uploaded_models),
            clients_types=clients_types,
            selected_clients=list(self.uploaded_ids),
            p=0,
            w=0,
            model_name=getattr(self.args, "model_name", "LSTM"),
            val_loader=None,
            device=None,
            use_validation=False,
        )
        scores = np.asarray(scores, dtype=float)
        if scores.sum() <= 0:
            scores = np.ones_like(scores)
        scores = scores / scores.sum()
        self.score_history.append(
            {int(cid): float(score) for cid, score in zip(self.uploaded_ids, scores)}
        )

        if self.writer is not None:
            step = len(self.score_history) - 1
            malicious = getattr(self.args, "malicious_ids", set())
            mal = [s for c, s in zip(self.uploaded_ids, scores) if int(c) in malicious]
            hon = [s for c, s in zip(self.uploaded_ids, scores) if int(c) not in malicious]
            if hon:
                self.writer.add_scalar("dpfla/honest_weight_mean", float(np.mean(hon)), step)
            if mal:
                self.writer.add_scalar("dpfla/malicious_weight_mean", float(np.mean(mal)), step)

        self.global_model = copy.deepcopy(self.uploaded_models[0])
        for param in self.global_model.parameters():
            param.data.zero_()
        for weight, client_model in zip(scores, self.uploaded_models):
            self.add_parameters(float(weight), client_model)

        print(
            "DPFLA weights:",
            {int(cid): round(float(score), 4) for cid, score in zip(self.uploaded_ids, scores)},
        )
