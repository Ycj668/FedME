import flwr as fl
import torch
import torch.optim as optim
import torch.nn as nn
from collections import OrderedDict
import config
from model9 import StudentNet
from train_eval import formal_train_single_round
from utils import load_client_data, load_client_round_params, save_formal_train_single_result
from flwr.common import Context
import numpy as np
from utils import save_client_round_params

class SEEDIVClient:

    def __init__(self, sub_id, device):
        self.sub_id = sub_id
        self.device = device

        self.train_loaders, self.val_loaders, self.test_loader_global = load_client_data(sub_id)

        self.model = StudentNet(
            eeg_dim=config.eeg_dim, eye_dim=config.eye_dim,
            hidden_size=config.hidden_size, num_layers=config.num_layers,
            dim=config.dim, heads=config.heads, dim_head=config.dim_head,
            mlp_dim=config.mlp_dim, num_classes=config.num_classes, dropout=config.dropout
        ).to(device)

    def formal_train(self, round_num):

        self.model = load_client_round_params(self.sub_id, round_num, self.model, self.device)
        print(f"\n📌 客户端{self.sub_id} 加载Round {round_num} 预训练参数完成，开始正式训练")


        result_generator = formal_train_single_round(
            model=self.model,
            train_loaders=self.train_loaders,
            val_loaders=self.val_loaders,
            test_loader=self.test_loader_global,
            sub_id=self.sub_id,
            round_num=round_num,
            device=self.device)

        for result in result_generator:
            save_formal_train_single_result(
                sub_id=self.sub_id,
                round_num=round_num,
                epoch_num=result["epoch_num"],
                result=result
            )
        print(f"✅ 客户端{self.sub_id} Round {round_num} 正式训练10轮完成")

    def evaluate_global_test(self, parameters=None):

        if parameters is not None:
            self.set_parameters(parameters)
        self.model.eval()
        total = 0
        correct = 0
        loss = 0.0
        criterion = nn.CrossEntropyLoss()

        with torch.no_grad():
            for eeg, eye, labels in self.test_loader_global:
                eeg = eeg.to(self.device)
                eye = eye.to(self.device)
                labels = labels.view(-1).long().to(self.device)

                _, outputs, _, _, _, _ = self.model((eeg, eye))
                batch_loss = criterion(outputs, labels).item()
                loss += batch_loss * eeg.size(0)
                total += eeg.size(0)
                correct += (outputs.argmax(1) == labels).sum().item()

        avg_loss = loss / total if total > 0 else 0.0
        avg_acc = correct / total if total > 0 else 0.0
        print(f"✅ 客户端{self.sub_id} 独立测试集结果 | 准确率: {avg_acc:.4f} | 损失: {avg_loss:.4f}")
        return avg_loss, total, {"test_acc": avg_acc, "test_loss": avg_loss}

    def set_parameters(self, parameters):

        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v).to(self.device) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)



def client_fn(cid:str):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_str = ''.join([c for c in cid if c.isdigit()])
    num_id = int(num_str) if num_str else 0
    stable_cid = num_id % config.num_clients
    sub_id = stable_cid + 1


    from train_eval import train_local, evaluate_local
    class TempClient(fl.client.NumPyClient):
        def __init__(self):
            self.sub_id = sub_id
            self.device = device
            self.train_loaders, self.val_loaders, self.test_loader_global = load_client_data(sub_id)
            self.model = StudentNet(
                eeg_dim=config.eeg_dim, eye_dim=config.eye_dim,
                hidden_size=config.hidden_size, num_layers=config.num_layers,
                dim=config.dim, heads=config.heads, dim_head=config.dim_head,
                mlp_dim=config.mlp_dim, num_classes=config.num_classes, dropout=config.dropout
            ).to(device)

        def get_parameters(self, config):
            return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

        def set_parameters(self, parameters):
            params_dict = zip(self.model.state_dict().keys(), parameters)
            state_dict = OrderedDict({k: torch.tensor(v).to(self.device) for k, v in params_dict})
            self.model.load_state_dict(state_dict, strict=True)


        def fit(self, parameters, config):
            self.set_parameters(parameters)
            current_round = config.get("server_round", 0)


            def calculate_eeg_snr(eeg_data):

                signal = np.mean(eeg_data, axis=0)
                signal_power = np.mean(np.square(signal))
                noise = eeg_data - signal
                noise_power = np.mean(np.square(noise))
                snr = 10 * np.log10((signal_power + 1e-8) / (noise_power + 1e-8))
                return max(0, snr)

            def calculate_eye_quality(eye_data):
                eye_var = np.var(eye_data, axis=0)
                quality = np.mean(eye_var)
                return quality


            eeg_snr_list, eye_quality_list = [], []

            for fold_loader in self.val_loaders:
                for eeg, eye, _ in fold_loader:
                    eeg_np = eeg.cpu().numpy()
                    eye_np = eye.cpu().numpy()
                    batch_eeg_snr = calculate_eeg_snr(eeg_np)
                    batch_eye_quality = calculate_eye_quality(eye_np)
                    eeg_snr_list.append(batch_eeg_snr)
                    eye_quality_list.append(batch_eye_quality)


            client_eeg_snr = np.mean(eeg_snr_list) if eeg_snr_list else 0.5
            client_eye_quality = np.mean(eye_quality_list) if eye_quality_list else 0.5

            client_eeg_snr = min(1.0, client_eeg_snr / 20)
            client_eye_quality = min(1.0, client_eye_quality / 10)
            modal_effectiveness = (client_eeg_snr + client_eye_quality) / 2


            self.model, avg_train_loss, client_avg_val_acc, client_best_val_acc = train_local(
                self.model, self.train_loaders, self.val_loaders, self.device, config["local_epochs"], self.sub_id)

            save_client_round_params(self.sub_id, current_round, self.model)

            total_samples = sum([len(loader.dataset) for loader in self.train_loaders])

            return self.get_parameters(config), total_samples, {
                "client_id": self.sub_id,
                "train_loss": float(avg_train_loss),
                "client_avg_val_acc": float(client_avg_val_acc),
                "client_best_val_acc": float(client_best_val_acc),
                "eeg_snr": float(client_eeg_snr),
                "eye_quality": float(client_eye_quality),
                "modal_effectiveness": float(modal_effectiveness)}

        def evaluate(self, parameters, config):
            self.set_parameters(parameters)
            val_loss, val_acc, f1, recall = evaluate_local(
                self.model, self.val_loaders, self.device, self.sub_id
            )
            total_samples = sum([len(loader.dataset) for loader in self.val_loaders])
            return float(val_loss), total_samples, {
                "val_acc": float(val_acc),
                "f1": float(f1),
                "recall": float(recall),
                "client_avg_val_acc": float(val_acc),
                "client_best_val_acc": float(val_acc)
            }

    return TempClient().to_client()
