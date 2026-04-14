import torch
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
import os
from torch.utils.data import Dataset
import scipy.io
from sklearn.preprocessing import StandardScaler
from config import *
import config
import pickle


def SetSeeds(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.set_printoptions(precision=8)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['FLWR_SEED'] = str(seed)

    torch.backends.cudnn.deterministic = True

from bisect import bisect_right


def get_file_path1(root_path, file_list, dir_list):

    dir_or_files = os.listdir(root_path)
    for dir_file in dir_or_files:
        dir_file_path = os.path.join(root_path, dir_file)
        if os.path.isdir(dir_file_path):
            dir_list.append(dir_file_path)
            get_file_path1(dir_file_path, file_list, dir_list)
        else:
            file_list.append(dir_file_path)
    return dir_list, file_list


def get_file_path(root_path, file_list, dir_list):

    dir_or_files = os.listdir(root_path)
    for dir_file in dir_or_files:

        dir_file_path = os.path.join(root_path, dir_file)
        if os.path.isdir(dir_file_path):
            dir_list.append(dir_file_path)
            get_file_path(dir_file_path, file_list, dir_list)
        else:
            file_list.append(dir_file_path)
    return dir_list, file_list


def get_seq_data(data_temp, label_temp):
    window = 6
    step_size = 3
    inshots = []
    outshots = []
    label = []

    start = 0
    while start + window < len(data_temp):
        inshots.append(data_temp[start:start + window])
        outshots.append(data_temp[start + window])
        label.append(label_temp[0])
        start = start + step_size
        continue
    inshot_np = np.array(inshots)
    outshot_np = np.array(outshots)
    label_np = np.array(label)

    inshots_data = torch.Tensor(inshot_np)
    outshot_data = torch.Tensor(outshot_np)
    shots_data = torch.cat((inshots_data, outshot_data.unsqueeze(1)), dim=1)
    target_label = torch.LongTensor(label_np)
    return shots_data, target_label


class Mydataset(Dataset):
    def __init__(self, eeg_data, eye_data, label):
        self.eeg_data = eeg_data
        self.eye_data = eye_data
        self.label = label

    def __len__(self):
        return len(self.eeg_data)

    def __getitem__(self, idx):
        return self.eeg_data[idx], self.eye_data[idx], self.label[idx]

def eeg_average_reference_custom(eeg_data):

    avg_ref = np.mean(eeg_data, axis=0, keepdims=True)
    eeg_ref = eeg_data - avg_ref

    return eeg_ref


label = [1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3]


def load_client_data(sub_id, seed=1):
    SetSeeds(seed)
    file_eeg_list, file_eye_list, file_eeg_seq, file_eye_seq = [], [], [], []
    dir_list = []

    # 修正Windows路径转义问题（关键！）
    eeg_path = '/media/dl/MyData/Code/yang/SEED-iv/data/seed_iv_eeg_1'
    face_path = '/media/dl/MyData/Code/yang/SEED-iv/data/seed_iv_eye_1'

    get_file_path(eeg_path, file_eeg_list, dir_list)
    get_file_path(face_path, file_eye_list, dir_list)


    file_eeg_seq.extend([file_eeg_list[3]])
    file_eeg_seq.extend([file_eeg_list[14]])
    file_eeg_seq.extend([file_eeg_list[2]])
    file_eeg_seq.extend([file_eeg_list[10]])
    file_eeg_seq.extend([file_eeg_list[8]])
    file_eeg_seq.extend([file_eeg_list[4]])
    file_eeg_seq.extend([file_eeg_list[6]])
    file_eeg_seq.extend([file_eeg_list[9]])
    file_eeg_seq.extend([file_eeg_list[12]])
    file_eeg_seq.extend([file_eeg_list[7]])
    file_eeg_seq.extend([file_eeg_list[5]])
    file_eeg_seq.extend([file_eeg_list[1]])
    file_eeg_seq.extend([file_eeg_list[0]])
    file_eeg_seq.extend([file_eeg_list[11]])
    file_eeg_seq.extend([file_eeg_list[13]])

    file_eye_seq.extend([file_eye_list[3]])
    file_eye_seq.extend([file_eye_list[14]])
    file_eye_seq.extend([file_eye_list[2]])
    file_eye_seq.extend([file_eye_list[10]])
    file_eye_seq.extend([file_eye_list[8]])
    file_eye_seq.extend([file_eye_list[4]])
    file_eye_seq.extend([file_eye_list[6]])
    file_eye_seq.extend([file_eye_list[9]])
    file_eye_seq.extend([file_eye_list[12]])
    file_eye_seq.extend([file_eye_list[7]])
    file_eye_seq.extend([file_eye_list[5]])
    file_eye_seq.extend([file_eye_list[1]])
    file_eye_seq.extend([file_eye_list[0]])
    file_eye_seq.extend([file_eye_list[11]])
    file_eye_seq.extend([file_eye_list[13]])

    all_eeg, all_eye, all_y = [], [], []
    file_eeg = file_eeg_seq[int(sub_id) - 1]
    file_eye = file_eye_seq[int(sub_id) - 1]
    eeg_data = scipy.io.loadmat(file_eeg)
    eye_data = scipy.io.loadmat(file_eye)

    for i in range(1, 25):
        i = str(i)
        data_eeg = eeg_data['de_LDS' + i]
        data_eye = eye_data['eye_' + i].reshape(-1, 31)
        data_eeg = data_eeg.transpose(1, 0, 2)
        label_temp = np.array(label[int(i) - 1]).repeat(data_eeg.shape[0])
        data_eeg_seq, label_seq = get_seq_data(data_eeg, label_temp)
        data_eye_seq, _ = get_seq_data(data_eye, label_temp)
        all_eeg.append(data_eeg_seq)
        all_eye.append(data_eye_seq)
        all_y.append(label_seq)

    client_seed = seed + sub_id
    np.random.seed(client_seed)

    exp_labels = np.array(label)
    classes = [0, 1, 2, 3]
    test_exp_indices_global = []
    train_val_exp_indices = []
    for cls in classes:
        cls_all_indices = np.where(exp_labels == cls)[0].tolist()
        fixed_seed = 1 + cls
        np.random.seed(fixed_seed)
        np.random.shuffle(cls_all_indices)
        np.random.seed(1)

        cls_test_num = max(1, int(len(cls_all_indices) * 0.3))
        cls_test_indices = cls_all_indices[:cls_test_num]
        cls_train_val_indices = cls_all_indices[cls_test_num:]

        test_exp_indices_global.extend(cls_test_indices)
        train_val_exp_indices.extend(cls_train_val_indices)

    np.random.shuffle(test_exp_indices_global)
    np.random.shuffle(train_val_exp_indices)

    all_eeg_train_val = [all_eeg[idx] for idx in train_val_exp_indices]
    all_eye_train_val = [all_eye[idx] for idx in train_val_exp_indices]
    all_y_train_val = [all_y[idx] for idx in train_val_exp_indices]

    all_eeg_test_global = [all_eeg[idx] for idx in test_exp_indices_global]
    all_eye_test_global = [all_eye[idx] for idx in test_exp_indices_global]
    all_y_test_global = [all_y[idx] for idx in test_exp_indices_global]

    X_test_eeg_global = np.vstack(all_eeg_test_global).reshape(-1, 7, 310)
    X_test_eye_global = np.vstack(all_eye_test_global)
    y_test_global = np.concatenate(all_y_test_global)

    X_train_eeg_temp = np.vstack(all_eeg_train_val).reshape(-1, 310)
    X_train_eye_temp = np.vstack(all_eye_train_val).reshape(-1, 31)

    scaler_eeg_global = StandardScaler()
    scaler_eye_global = StandardScaler()
    scaler_eeg_global.fit(X_train_eeg_temp)
    scaler_eye_global.fit(X_train_eye_temp)

    test_eeg_flat_global = X_test_eeg_global.reshape(-1, 310)
    X_test_eeg_global = torch.Tensor(scaler_eeg_global.transform(test_eeg_flat_global).reshape(-1, 7, 310))
    test_eye_flat_global = X_test_eye_global.reshape(-1, 31)
    X_test_eye_global = torch.Tensor(scaler_eye_global.transform(test_eye_flat_global).reshape(-1, 7, 31))
    y_test_global = torch.LongTensor(y_test_global)

    test_ds_global = Mydataset(X_test_eeg_global, X_test_eye_global, y_test_global)
    test_loader_global = torch.utils.data.DataLoader(test_ds_global,batch_size=config.batch_size,shuffle=False,drop_last=True)

    exp_labels_train_val = exp_labels[train_val_exp_indices]
    for cls in classes:
        cls_all_indices = np.where(exp_labels_train_val == cls)[0].tolist()
        np.random.shuffle(cls_all_indices)
        cls_fold_idx = np.array_split(cls_all_indices, 3)
        class_fold_indices[cls] = [idx.tolist() for idx in cls_fold_idx]

    train_loaders = []
    val_loaders = []

    for fold in range(3):
        val_exp_indices = []
        for cls in classes:
            val_exp_indices.extend(class_fold_indices[cls][fold])

        train_exp_indices = [idx for idx in range(len(train_val_exp_indices)) if idx not in val_exp_indices]

        train_eeg = [all_eeg_train_val[idx] for idx in train_exp_indices]
        train_eye = [all_eye_train_val[idx] for idx in train_exp_indices]
        train_y = [all_y_train_val[idx] for idx in train_exp_indices]
        val_eeg = [all_eeg_train_val[idx] for idx in val_exp_indices]
        val_eye = [all_eye_train_val[idx] for idx in val_exp_indices]
        val_y = [all_y_train_val[idx] for idx in val_exp_indices]

        X_train_eeg = np.vstack(train_eeg).reshape(-1, 7, 310)
        X_train_eye = np.vstack(train_eye)
        y_train = np.concatenate(train_y)
        X_val_eeg = np.vstack(val_eeg).reshape(-1, 7, 310)
        X_val_eye = np.vstack(val_eye)
        y_val = np.concatenate(val_y)

        scaler_eeg = StandardScaler()
        scaler_eye = StandardScaler()
        train_eeg_flat = X_train_eeg.reshape(-1, 310)
        scaler_eeg.fit(train_eeg_flat)
        X_train_eeg = torch.Tensor(scaler_eeg.transform(train_eeg_flat).reshape(-1, 7, 310))
        val_eeg_flat = X_val_eeg.reshape(-1, 310)
        X_val_eeg = torch.Tensor(scaler_eeg.transform(val_eeg_flat).reshape(-1, 7, 310))

        train_eye_flat = X_train_eye.reshape(-1, 31)
        scaler_eye.fit(train_eye_flat)
        X_train_eye = torch.Tensor(scaler_eye.transform(train_eye_flat).reshape(-1, 7, 31))
        val_eye_flat = X_val_eye.reshape(-1, 31)
        X_val_eye = torch.Tensor(scaler_eye.transform(val_eye_flat).reshape(-1, 7, 31))

        y_train = torch.LongTensor(y_train)
        y_val = torch.LongTensor(y_val)

        train_ds = Mydataset(X_train_eeg, X_train_eye, y_train)
        val_ds = Mydataset(X_val_eeg, X_val_eye, y_val)
        train_loader = torch.utils.data.DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, drop_last=True)
        val_loader = torch.utils.data.DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, drop_last=True)

        train_loaders.append(train_loader)
        val_loaders.append(val_loader)

    return train_loaders, val_loaders, test_loader_global


def save_client_round_params(sub_id, round_num, model):

    import config
    save_path = os.path.join(config.fed_pretrain_params_dir, f"client{sub_id}_round{round_num}_params.pkl")

    params = {k: v.cpu() for k, v in model.state_dict().items()}
    with open(save_path, 'wb') as f:
        pickle.dump(params, f)


def load_client_round_params(sub_id, round_num, model, device):
    import config
    load_path = os.path.join(config.fed_pretrain_params_dir, f"client{sub_id}_round{round_num}_params.pkl")
    if not os.path.exists(load_path):
        raise ValueError(f"参数文件不存在: {load_path}")

    with open(load_path, 'rb') as f:
        params = pickle.load(f)
    model.load_state_dict(params)
    model = model.to(device)
    return model


def save_formal_train_single_result(sub_id, round_num, epoch_num, result):

    import config

    client_dir = os.path.join(config.formal_train_results_dir, f"client{sub_id}")
    os.makedirs(client_dir, exist_ok=True)
    save_filename = f"client{sub_id}_round{round_num}_epoch{epoch_num}.pkl"
    save_path = os.path.join(client_dir, save_filename)

    result_to_save = {
        "acc": result["acc"],
        "y_true": result["y_true"],
        "y_pred": result["y_pred"]
    }

    with open(save_path, 'wb') as f:
        pickle.dump(result_to_save, f)


def load_formal_train_single_result(sub_id, round_num, epoch_num):

    import config
    client_dir = os.path.join(config.formal_train_results_dir, f"client{sub_id}")
    load_filename = f"client{sub_id}_round{round_num}_epoch{epoch_num}.pkl"
    load_path = os.path.join(client_dir, load_filename)

    if not os.path.exists(load_path):
        return None

    with open(load_path, 'rb') as f:
        result = pickle.load(f)
    return result

def save_formal_tsne_features(sub_id, round_num, epoch_num, features, labels):

    import config
    os.makedirs(config.tsne_features_dir, exist_ok=True)
    save_path = os.path.join(
        config.tsne_features_dir,
        f"client{sub_id}_round{round_num}_epoch{epoch_num}_tsne.pkl")
    data = {
        "features": features.cpu().numpy() if isinstance(features, torch.Tensor) else features,
        "labels": labels.cpu().numpy() if isinstance(features, torch.Tensor) else labels}
    with open(save_path, 'wb') as f:
        pickle.dump(data, f)

def load_formal_tsne_features(sub_id, round_num, epoch_num):
    import config
    load_path = os.path.join(
        config.tsne_features_dir,
        f"client{sub_id}_round{round_num}_epoch{epoch_num}_tsne.pkl")
    with open(load_path, 'rb') as f:
        data = pickle.load(f)
    return data["features"], data["labels"]