import flwr as fl
import torch
import numpy as np
import config
from flwr.server.strategy import FedProx, FedAvg
from model9 import StudentNet
from flwr.common import Parameters, ndarrays_to_parameters, parameters_to_ndarrays

round_metrics = {
    "val_acc": [],
    "f1": [],
    "recall": [],
    "parameters": [],
    "best_val_acc": []}


class FedAvgWithBestParams(FedAvg):

    def __init__(self, alpha=0.7, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.latest_parameters = None
        self.round_params = []
        self.round_val_acc = []
        self.alpha = alpha

    def aggregate_fit(self, server_round, results, failures):

        client_data = []
        total_acc = 0
        total_modal_effectiveness = 0

        for client_result in results:
            cid = client_result[0]
            fit_res = client_result[1]
            params = parameters_to_ndarrays(fit_res.parameters)
            metrics = fit_res.metrics

            client_avg_val_acc = metrics.get("client_avg_val_acc", 0.5)
            total_acc += client_avg_val_acc

            modal_effectiveness = metrics.get("modal_effectiveness", 0.5)
            total_modal_effectiveness += modal_effectiveness

            client_data.append({
                "params": params,
                "client_avg_val_acc": client_avg_val_acc,  #
                "modal_effectiveness": modal_effectiveness
            })

        client_weights = []
        for data in client_data:

            acc_ratio = data["client_avg_val_acc"] / (total_acc + 1e-8)

            modal_ratio = data["modal_effectiveness"] / (total_modal_effectiveness + 1e-8)

            weight = self.alpha * acc_ratio + (1 - self.alpha) * modal_ratio
            client_weights.append(weight)

        total_weight = sum(client_weights)
        if total_weight <= 0:
            client_weights = [1.0 / len(client_weights)] * len(client_weights)
            print(f"⚠️ Round {server_round} 权重和为0，使用等权聚合")
        else:
            client_weights = [w / total_weight for w in client_weights]

        aggregated_params = []

        for i in range(len(client_data[0]["params"])):
            param_sum = 0.0
            for j in range(len(client_data)):
                param_sum += client_weights[j] * client_data[j]["params"][i]
            aggregated_params.append(param_sum)

        aggregated_parameters = ndarrays_to_parameters(aggregated_params)
        self.latest_parameters = aggregated_parameters
        self.round_params.append((server_round, aggregated_parameters))

        print(f"\n📊 Round {server_round} 客户端权重（准确率+模态质量）：")
        for idx, w in enumerate(client_weights):
            acc = client_data[idx]["client_avg_val_acc"]
            modal = client_data[idx]["modal_effectiveness"]
            print(f"Client {idx + 1}: 权重={w:.4f} | 准确率={acc:.4f} | 模态质量={modal:.4f}")

        return aggregated_parameters, {}

    def get_best_parameters(self, metric="val_acc"):

        if not round_metrics[metric] or not self.round_params:
            return parameters_to_ndarrays(self.latest_parameters)

        best_metric_value = max(round_metrics[metric])
        best_round_idx = round_metrics[metric].index(best_metric_value) + 1  # 轮次从1开始
        print(f"✅ 最佳轮次：第{best_round_idx}轮 | {metric}: {best_metric_value:.4f}")

        for round_num, params in self.round_params:
            if round_num == best_round_idx:
                return parameters_to_ndarrays(params)

        return parameters_to_ndarrays(self.latest_parameters)


def get_initial_parameters():

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    temp_model = StudentNet(
        eeg_dim=config.eeg_dim, eye_dim=config.eye_dim,
        hidden_size=config.hidden_size, num_layers=config.num_layers,
        dim=config.dim, heads=config.heads, dim_head=config.dim_head,
        mlp_dim=config.mlp_dim, num_classes=config.num_classes, dropout=config.dropout
    ).to(device)
    initial_params = [val.cpu().numpy() for _, val in temp_model.state_dict().items()]
    return ndarrays_to_parameters(initial_params)


def get_fedavg_strategy():
    initial_params = get_initial_parameters()

    def on_fit_config(server_round):
        return {
            "local_epochs": config.local_epochs,
            "server_round": server_round  }

    def evaluate(server_round, parameters, config):
        print(f"\n==================== Server Round {server_round} Evaluation ====================")
        return 0.0, {"server_round": server_round}

    def fit_metrics_aggregation(metrics):

        client_ids = [m["client_id"] for _, m in metrics]
        train_losses = [m["train_loss"] for _, m in metrics]

        eeg_snrs = [m.get("eeg_snr", 0.5) for _, m in metrics]
        eye_qualities = [m.get("eye_quality", 0.5) for _, m in metrics]
        modal_effectiveness_list = [m.get("modal_effectiveness", 0.5) for _, m in metrics]

        avg_train_loss = np.mean(train_losses) if train_losses else 0.0
        avg_eeg_snr = np.mean(eeg_snrs) if eeg_snrs else 0.5
        avg_eye_quality = np.mean(eye_qualities) if eye_qualities else 0.5
        avg_modal_effectiveness = np.mean(modal_effectiveness_list) if modal_effectiveness_list else 0.5

        print(f"Server Round Fit Aggregation | Avg Train Loss: {avg_train_loss:.4f}")
        print(
            f"Avg EEG SNR: {avg_eeg_snr:.4f} | Avg Eye Quality: {avg_eye_quality:.4f} | Avg Modal Effectiveness: {avg_modal_effectiveness:.4f}")

        return {
            "client_ids": client_ids,
            "train_losses": train_losses,
            "avg_train_loss": avg_train_loss,
            "avg_eeg_snr": avg_eeg_snr,
            "avg_eye_quality": avg_eye_quality,
            "avg_modal_effectiveness": avg_modal_effectiveness}

    def evaluate_metrics_aggregation(metrics):
        client_avg_val_accs = [m["client_avg_val_acc"] for _, m in metrics if "client_avg_val_acc" in m]
        client_best_val_accs = [m["client_best_val_acc"] for _, m in metrics if "client_best_val_acc" in m]

        avg_val_acc = np.mean(client_avg_val_accs) if client_avg_val_accs else 0.0
        avg_best_val_acc = np.mean(client_best_val_accs) if client_best_val_accs else 0.0

        round_metrics["val_acc"].append(avg_val_acc)
        round_metrics["best_val_acc"].append(avg_best_val_acc)

        print(f"Server Round Aggregation | Avg Val Acc: {avg_val_acc:.4f} | "
            f"Avg Best Val Acc: {avg_best_val_acc:.4f}")
        return {"val_acc": avg_val_acc,"best_val_acc": avg_best_val_acc}

    strategy = FedAvgWithBestParams(
        alpha=0.7,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=config.num_clients,
        min_evaluate_clients=config.num_clients,
        min_available_clients=config.num_clients,
        evaluate_fn=evaluate,
        on_fit_config_fn=on_fit_config,
        fit_metrics_aggregation_fn=fit_metrics_aggregation,
        evaluate_metrics_aggregation_fn=evaluate_metrics_aggregation,
        initial_parameters=initial_params)

    return strategy

def get_round_metrics():
    return round_metrics