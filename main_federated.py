import flwr as fl
import torch
import time
import numpy as np
import os
import config
from server import get_fedavg_strategy, get_round_metrics
from client import SEEDIVClient, client_fn
from utils import SetSeeds

import logging
logging.getLogger("flwr").setLevel(logging.ERROR)
logging.basicConfig(level=logging.INFO)



def main():

    start_time = time.time()
    seed = 1
    SetSeeds(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    logging.info(f'Seed: {seed}, Device: {device}')
    logging.info(f'Clients: {config.num_clients}, Rounds: {config.num_rounds}')
    logging.info(f'Local epochs: {config.local_epochs}')


    os.makedirs(config.fed_pretrain_params_dir, exist_ok=True)
    os.makedirs(config.formal_train_results_dir, exist_ok=True)

    import shutil
    for file in os.listdir(config.fed_pretrain_params_dir):
        file_path = os.path.join(config.fed_pretrain_params_dir, file)
        try:
            if os.path.isfile(file_path):
                os.unlink(file_path)
        except Exception as e:
            print(f"⚠️ 清空旧文件失败: {file_path}, 错误: {e}")

    strategy = get_fedavg_strategy()

    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=config.num_clients,
        config=fl.server.ServerConfig(num_rounds=config.num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 4, "num_gpus": 0.2})

    round_metrics = get_round_metrics()
    round_accs = round_metrics["val_acc"]
    round_f1s = round_metrics["f1"]
    round_recalls = round_metrics["recall"]

    print("\n==================== 联邦预训练结果 ====================")
    if round_accs:
        final_avg_acc = np.mean(round_accs)
        final_std_acc = np.std(round_accs)
        print(f"平均验证准确率: {final_avg_acc:.4f} ± {final_std_acc:.4f}")
        print(f"每轮准确率: {[round(x, 4) for x in round_accs]}")

    print(f'\n==================== 开始正式训练 ====================')

    for round_num in range(1, config.num_rounds + 1):
        print(f'\n---------- 正式训练 Round {round_num}/{config.num_rounds} ----------')
        for sub_id in range(1, config.num_clients + 1):
            try:
                client = SEEDIVClient(sub_id, device)
                client.formal_train(round_num=round_num)
            except Exception as e:
                print(f"❌ 客户端{sub_id} Round {round_num} 正式训练失败: {str(e)}")
                import traceback
                traceback.print_exc()


    end_time = time.time()
    run_time = end_time - start_time
    if run_time < 60:
        print(f'\n总耗时: {round(run_time, 2)}秒')
    else:
        print(f'\n总耗时: {round(run_time / 60, 2)}分钟')
    print(f'\n✅ 所有训练完成！正式训练结果保存至: {config.formal_train_results_dir}')


if __name__ == "__main__":
    main()
