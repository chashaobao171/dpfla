import copy

from flcore.servers.serverdpfla import DPFLA


class FedAvgClean(DPFLA):
    """Clean upper-bound baseline: sample-count weighted FedAvg.

    Shares DPFLA's data pipeline, client implementation and global evaluation
    so that the clean and attacked runs are directly comparable; only the
    aggregation rule differs (no DPFLA scoring / anomaly filtering).
    """

    def aggregate_parameters(self):
        assert len(self.uploaded_models) > 0

        self.global_model = copy.deepcopy(self.uploaded_models[0])
        for param in self.global_model.parameters():
            param.data.zero_()
        for weight, client_model in zip(self.uploaded_weights, self.uploaded_models):
            self.add_parameters(float(weight), client_model)

        print(
            "FedAvg weights:",
            {int(cid): round(float(w), 4) for cid, w in zip(self.uploaded_ids, self.uploaded_weights)},
        )
