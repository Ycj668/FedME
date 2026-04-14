import os


eeg_dim = 310
eye_dim = 31
hidden_size = 256
num_layers = 1
dim = 256
heads = 4
dim_head = 64
mlp_dim = 256
num_classes = 4
dropout = 0.5


num_clients = 15
num_rounds = 100
local_epochs = 10

# ========== 新增：联邦预训练参数保存路径 ==========
save_root = "./fed_seediv_params"  # 根目录


fed_pretrain_params_dir = "./tsne/fed_pretrain_all_round_params"
formal_train_results_dir = "./tsne/formal_train_all_results"
tsne_features_dir = "./tsne/tsne_features"



os.makedirs(fed_pretrain_params_dir, exist_ok=True)
os.makedirs(formal_train_results_dir, exist_ok=True)
# os.makedirs(tsne_features_dir, exist_ok=True)


formal_train_epochs = 10
formal_train_lr = 5e-5
formal_train_batch_size = 4
