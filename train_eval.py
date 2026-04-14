import torch
import torch.nn as nn
import torch.optim as optim
import config
import time
import numpy as np
from scipy.io import savemat
from sklearn.metrics import f1_score, recall_score
import os
import random
import torch.nn.functional as F
from model9 import StudentNet

def mixup_data(x1, x2, y, alpha=0.4, device='cuda'):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x1.size()[0]
    index = torch.randperm(batch_size).to(device)

    mixed_x1 = lam * x1 + (1 - lam) * x1[index]
    mixed_x2 = lam * x2 + (1 - lam) * x2[index]
    y_a, y_b = y, y[index]
    return mixed_x1, mixed_x2, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a.long()) + (1 - lam) * criterion(pred, y_b.long())


def augment_eeg_eye(eeg, eye, aug_prob=0.5):

    if random.random() > aug_prob:
        return eeg, eye

    # 1. 时域扰动（轻微时间偏移）
    shift = random.choice([-1, 0, 1])  # 偏移±1个时间步
    if shift != 0:
        eeg = torch.roll(eeg, shifts=shift, dims=1)
        eye = torch.roll(eye, shifts=shift, dims=1)

    # 2. 噪声注入（高斯噪声，标准差0.01）
    noise_eeg = torch.normal(0, 0.01, size=eeg.shape).to(eeg.device)
    noise_eye = torch.normal(0, 0.01, size=eye.shape).to(eye.device)
    eeg = eeg + noise_eeg
    eye = eye + noise_eye

    # 3. 幅度缩放（0.9-1.1倍）
    scale = random.uniform(0.9, 1.1)
    eeg = eeg * scale
    eye = eye * scale

    return eeg, eye    # # #

def consistency_loss(feat_eeg, feat_eye):
    feat_eeg = F.normalize(feat_eeg, dim=-1)
    feat_eye = F.normalize(feat_eye, dim=-1)
    cos_sim = F.cosine_similarity(feat_eeg, feat_eye, dim=-1).mean()
    return 1-cos_sim


def train_local(model, train_loaders, val_loaders, device, local_epochs, sub_id):

    all_train_losses = []
    fold_best_val_accs = []
    fold_best_model_states = []
    client_best_val_acc = 0.0
    client_best_model_state = None
    for fold in range(3):
        optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=0.05)
        step_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[3], gamma=0.5)

        train_loader = train_loaders[fold]
        val_loader = val_loaders[fold]
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1,
                                                             total_iters=len(train_loader) * 5)
        criterion1 = nn.CrossEntropyLoss()
        criterion_val = nn.CrossEntropyLoss()

        fold_train_losses = []
        fold_val_accs = []
        fold_best_val_acc = 0.0
        fold_best_state = None

        print(f"\n===== Client {sub_id} | Fold {fold + 1}/{3} Training =====")
        for epoch in range(local_epochs):

            model.train()
            train_total = 0
            train_correct = 0
            train_running_loss = 0.0

            for i, (eeg, eye, labels) in enumerate(train_loader):
                optimizer.zero_grad()
                eeg = eeg.to(device)
                eye = eye.to(device)
                label = labels.view(-1).to(device)

                eeg, eye = augment_eeg_eye(eeg, eye, aug_prob=0.8)
                mixed_eeg, mixed_eye, y_a, y_b, lam = mixup_data(eeg, eye, label, alpha=0.1, device=device)
                mixed_v = (mixed_eeg, mixed_eye)

                fm_s, pre_train, eeg_conf, eye_conf, eeg_prob, eye_prob = model(mixed_v)
                loss_eeg_aux = mixup_criterion(criterion1, torch.log(eeg_prob + 1e-8), y_a, y_b, lam)
                loss_eye_aux = mixup_criterion(criterion1, torch.log(eye_prob + 1e-8), y_a, y_b, lam)
                loss = mixup_criterion(criterion1, pre_train, y_a, y_b, lam)
                fm_eeg = fm_s[:, :config.dim // 2]
                fm_eye = fm_s[:, config.dim // 2:]
                cons_loss = consistency_loss(fm_eeg, fm_eye)
                loss = loss + 0.3 * cons_loss + 0.1 * (loss_eeg_aux + loss_eye_aux)

                loss.backward()
                optimizer.step()
                warmup_scheduler.step()

                batch_size = eeg.size(0)
                train_running_loss += loss.item() * batch_size
                train_total += batch_size
                train_correct += (pre_train.argmax(1) == label).sum().item()

            step_scheduler.step()
            epoch_train_loss = train_running_loss / train_total if train_total > 0 else 0.0
            fold_train_losses.append(epoch_train_loss)

            model.eval()
            val_total = 0
            val_correct = 0
            with torch.no_grad():
                for eeg, eye, labels in val_loader:
                    eeg = eeg.to(device)
                    eye = eye.to(device)
                    label = labels.view(-1).long().to(device)
                    _, pre_val, _, _, _, _ = model((eeg, eye))
                    val_total += eeg.size(0)
                    val_correct += (pre_val.argmax(1) == label).sum().item()

            epoch_val_acc = val_correct / val_total if val_total > 0 else 0.0
            fold_val_accs.append(epoch_val_acc)

            if epoch_val_acc > fold_best_val_acc:
                fold_best_val_acc = epoch_val_acc
                fold_best_state = model.state_dict().copy()

            print(f"Client {sub_id} | Fold {fold + 1} | Epoch [{epoch + 1}/{local_epochs}] | "
                  f"Train Loss: {epoch_train_loss:.4f} | Val Acc: {epoch_val_acc:.4f}")

        fold_best_val_accs.append(fold_best_val_acc)
        fold_best_model_states.append(fold_best_state)
        all_train_losses.extend(fold_train_losses)

        if fold_best_val_acc > client_best_val_acc:
            client_best_val_acc = fold_best_val_acc
            client_best_model_state = fold_best_state

    client_avg_val_acc = np.mean(fold_best_val_accs) if fold_best_val_accs else 0.0
    avg_train_loss = np.mean(all_train_losses) if all_train_losses else 0.0

    if client_best_model_state is not None:
        model.load_state_dict(client_best_model_state)

    print(f"\n===== Client {sub_id} | 3折验证集最大准确率 =====")
    print(f"Fold 1: {fold_best_val_accs[0]:.4f}, Fold 2: {fold_best_val_accs[1]:.4f}, Fold 3: {fold_best_val_accs[2]:.4f}")
    print(f"Client Avg Val Acc: {client_avg_val_acc:.4f} | Best Val Acc: {client_best_val_acc:.4f}")

    return model, avg_train_loss, client_avg_val_acc, client_best_val_acc


def evaluate_local(model, test_loaders, device, sub_id):

    fold_metrics = {"val_loss": [], "val_acc": [], "f1": [], "recall": []}

    for fold in range(3):
        test_loader = test_loaders[fold]
        model.eval()
        criterion1 = nn.CrossEntropyLoss()
        val_total = 0
        val_correct = 0
        val_running_loss = 0.0
        all_val_labels = []
        all_val_preds = []

        with torch.no_grad():
            for i, (eeg, eye, labels) in enumerate(test_loader):
                eeg = eeg.to(device)
                eye = eye.to(device)
                label = labels.view(-1).to(device)
                v = (eeg, eye)

                fm_s, pre_test,_,_,_,_ = model(v)
                loss = criterion1(pre_test, label.long())

                batch_size = eeg.size(0)
                val_running_loss += loss.item() * batch_size
                val_total += batch_size
                val_correct += (pre_test.argmax(1) == label).sum().item()

                all_val_labels.extend(label.cpu().numpy())
                all_val_preds.extend(pre_test.argmax(1).cpu().numpy())


        epoch_val_acc = val_correct / val_total if val_total > 0 else 0.0
        epoch_val_loss = val_running_loss / val_total if val_total > 0 else 0.0
        f = f1_score(all_val_labels, all_val_preds, average='macro') if len(all_val_labels) > 0 else 0.0
        r = recall_score(all_val_labels, all_val_preds, average='macro') if len(all_val_labels) > 0 else 0.0

        fold_metrics["val_loss"].append(epoch_val_loss)
        fold_metrics["val_acc"].append(epoch_val_acc)
        fold_metrics["f1"].append(f)
        fold_metrics["recall"].append(r)

        print(
            f"Client {sub_id} | Fold {fold + 1} | Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.4f} | F1: {f:.4f}")


    avg_val_loss = np.mean(fold_metrics["val_loss"])
    avg_val_acc = np.mean(fold_metrics["val_acc"])
    avg_f1 = np.mean(fold_metrics["f1"])
    avg_recall = np.mean(fold_metrics["recall"])

    print(f"\n===== Client {sub_id} | 3折平均结果 =====")
    print(f"Val Loss: {avg_val_loss:.4f} | Val Acc: {avg_val_acc:.4f} | F1: {avg_f1:.4f} | Recall: {avg_recall:.4f}")
    return avg_val_loss, avg_val_acc, avg_f1, avg_recall


def formal_train_single_round(model, train_loaders, val_loaders, test_loader, sub_id, round_num, device):
    model.train()
    for param in model.parameters():
        param.requires_grad = True

    param_groups = [
        {"params": [p for n, p in model.named_parameters() if "mc_lstm" in n],
         "lr": config.formal_train_lr * 0.1, "weight_decay": 0.005},

        {
            "params": [p for n, p in model.named_parameters() if
                       "positional" in n or "attention" in n or "FeedForward" in n or "SubNet" in n],
            "lr": config.formal_train_lr, "weight_decay": 0.001},
        {"params": [p for n, p in model.named_parameters() if "fc" in n],
         "lr": config.formal_train_lr * 2, "weight_decay": 0.0005}]

    optimizer = optim.AdamW(param_groups, eps=1e-8)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-7)
    criterion1 = nn.CrossEntropyLoss(label_smoothing=0.1).to(device)  # 与预训练对齐
    criterion_test = nn.CrossEntropyLoss().to(device)

    train_dataset = torch.utils.data.ConcatDataset([loader.dataset for loader in val_loaders])

    train_loader = torch.utils.data.DataLoader(
        train_dataset,batch_size=config.formal_train_batch_size,shuffle=True,drop_last=True)

    for epoch in range(1, config.formal_train_epochs + 1):
        model.train()
        train_loss = 0.0
        train_total = 0

        for eeg, eye, labels in train_loader:
            optimizer.zero_grad()
            eeg = eeg.to(device)
            eye = eye.to(device)
            labels = labels.view(-1).long().to(device)
            eeg, eye = augment_eeg_eye(eeg, eye, aug_prob=0.8)
            mixed_eeg, mixed_eye, y_a, y_b, lam = mixup_data(eeg, eye, labels, alpha=0.1, device=device)
            mixed_v = (mixed_eeg, mixed_eye)
            fm_s, outputs, eeg_conf, eye_conf, eeg_prob, eye_prob = model(mixed_v)
            loss = mixup_criterion(criterion1, outputs, y_a, y_b, lam)
            loss_eeg_aux = mixup_criterion(criterion1, torch.log(eeg_prob + 1e-8), y_a, y_b, lam)
            loss_eye_aux = mixup_criterion(criterion1, torch.log(eye_prob + 1e-8), y_a, y_b, lam)

            fm_eeg = fm_s[:, :config.dim // 2]
            fm_eye = fm_s[:, config.dim // 2:]
            cons_loss = consistency_loss(fm_eeg, fm_eye)

            loss = loss + 0.3 * cons_loss + 0.1 * (loss_eeg_aux + loss_eye_aux)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * eeg.size(0)
            train_total += eeg.size(0)

        avg_train_loss = train_loss / train_total if train_total > 0 else 0.0
        scheduler.step()

        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        y_true = []
        y_pred = []

        all_features = []
        all_labels = []

        with torch.no_grad():
            for eeg, eye, labels in test_loader:
                eeg = eeg.to(device)
                eye = eye.to(device)
                labels = labels.view(-1).long().to(device)

                fm_s, outputs, _, _, _, _ = model((eeg, eye))
                loss = criterion_test(outputs, labels)

                test_loss += loss.item() * eeg.size(0)
                test_total += eeg.size(0)
                test_correct += (outputs.argmax(1) == labels).sum().item()

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(outputs.argmax(1).cpu().numpy())

                all_features.append(fm_s.cpu())
                all_labels.append(labels.cpu())

        avg_test_loss = test_loss / test_total if test_total > 0 else 0.0
        avg_test_acc = test_correct / test_total if test_total > 0 else 0.0

        all_features = torch.cat(all_features, dim=0)
        all_labels = torch.cat(all_labels, dim=0)

        result = {"epoch_num": epoch,
            "acc": avg_test_acc,
            "y_true": y_true,
            "y_pred": y_pred}

        from utils import save_formal_tsne_features
        save_formal_tsne_features(
            sub_id=sub_id,
            round_num=round_num,
            epoch_num=epoch,
            features=all_features,
            labels=all_labels
        )

        yield result