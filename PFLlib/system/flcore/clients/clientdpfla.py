import time

import numpy as np
import torch

from flcore.clients.clientavg import clientAVG


class clientDPFLA(clientAVG):
    """PFLlib client with optional label-flipping attack.

    For clean runs `args.malicious_ids` is empty. For attack runs the server
    selects the malicious ids deterministically from `--seed`.
    """

    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)
        self.is_malicious = id in getattr(args, "malicious_ids", set())
        self.flip_shift = int(getattr(args, "flip_shift", 40))
        self.num_classes = int(args.num_classes)

    def train(self):
        trainloader = self.load_train_data()
        self.model.train()

        start_time = time.time()
        max_local_epochs = self.local_epochs
        if self.train_slow:
            max_local_epochs = np.random.randint(1, max_local_epochs // 2)

        for _ in range(max_local_epochs):
            for x, y in trainloader:
                if type(x) is list:
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                if self.is_malicious:
                    y = (y + self.flip_shift) % self.num_classes
                if self.train_slow:
                    time.sleep(0.1 * np.abs(np.random.rand()))
                output = self.model(x)
                loss = self.loss(output, y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        if self.learning_rate_decay:
            self.learning_rate_scheduler.step()

        self.train_time_cost["num_rounds"] += 1
        self.train_time_cost["total_cost"] += time.time() - start_time
