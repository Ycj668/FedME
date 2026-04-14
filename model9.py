import math
from unicodedata import bidirectional

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import config

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")



class EEGBandAttention(nn.Module):


    def __init__(self, in_dim=310, num_bands=5, hidden_dim=64):
        super().__init__()
        self.num_bands = num_bands
        self.band_dim = in_dim // num_bands
        self.in_dim = in_dim


        self.band_weight = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_bands),
            nn.Softmax(dim=-1))

    def forward(self, x):

        b, s, d = x.shape
        x_bands = x.reshape(b, s, self.num_bands, self.band_dim)
        band_weights = self.band_weight(x)
        band_weights = band_weights.unsqueeze(-1)
        x_weighted = (x_bands * band_weights).sum(dim=2)
        x_final = torch.cat([x, x_weighted], dim=-1)

        return x_final



class EEGConvBlock(nn.Module):

    def __init__(self, in_dim=310, num_bands=5, num_channels=62, hidden_dim=64, dropout=0.1):
        super().__init__()
        self.num_bands = num_bands
        self.num_channels = num_channels

        self.channel_conv = nn.ModuleList([
            nn.Conv1d(in_channels=num_channels,
                      out_channels=num_channels,
                      kernel_size=3,
                      padding=1,
                      groups=num_channels)
            for _ in range(num_bands)])

        self.temporal_conv = nn.Sequential(
            nn.Conv1d(in_channels=in_dim,
                      out_channels=in_dim * 2,
                      kernel_size=3,
                      padding=1),
            nn.LayerNorm([in_dim * 2, 7]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(in_channels=in_dim * 2,
                      out_channels=in_dim,
                      kernel_size=1),
            nn.Dropout(dropout))

        self.res_weight = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        b, s, d = x.shape
        x_channel = []
        for i in range(self.num_bands):
            band = x[:, :, i * self.num_channels:(i + 1) * self.num_channels]
            band = band.transpose(1, 2)
            band = self.channel_conv[i](band)
            band = band.transpose(1, 2)
            x_channel.append(band)
        x_channel = torch.cat(x_channel, dim=-1)

        x_temp = x_channel.transpose(1, 2)
        x_temp = self.temporal_conv(x_temp)
        x_temp = x_temp.transpose(1, 2)

        x_out = x + self.res_weight * x_temp

        return x_out


class EyeConvBlock(nn.Module):

    def __init__(self, in_dim=31, hidden_dim=64, dropout=0.1):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels=in_dim,
                      out_channels=hidden_dim,
                      kernel_size=3,
                      padding=1),
            nn.LayerNorm([hidden_dim, 7]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(in_channels=hidden_dim,
                      out_channels=in_dim,
                      kernel_size=1),
            nn.Dropout(dropout))
        self.res_weight = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):

        x_input = x
        x = x.transpose(1, 2)
        x = self.conv_block(x)
        x = x.transpose(1, 2)
        x_out = x_input + self.res_weight * x
        return x_out


class FeedForward(nn.Module):
    def __init__(self,
                 dim,
                 hidden_dim,
                 dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),

            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.net(x)
        x = self.norm(x)
        return x


class MCLSTM(nn.Module):
    def __init__(self,
                 input_size1=310,
                 input_size2=31,
                 hidden_size=256,
                 num_layers=1,
                 dropout=0.3):
        super(MCLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.eeg_conv = EEGConvBlock(in_dim=310, dropout=dropout)
        self.eeg_band_attn = EEGBandAttention(in_dim=310)
        self.eye_conv = EyeConvBlock(in_dim=31, dropout=dropout)
        self.linear1 = nn.Linear(372, hidden_size)
        self.linear2 = nn.Linear(input_size2, hidden_size)

        self.shared_lstm = nn.LSTM(hidden_size, hidden_size, num_layers, batch_first=True)
        self.dropout = nn.Dropout(p=dropout)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)

    def forward(self, eeg, eye):
        eeg = self.eeg_conv(eeg)
        eeg = self.eeg_band_attn(eeg)

        eye = self.eye_conv(eye)
        eeg = self.linear1(eeg)
        eye = self.linear2(eye)

        eeg = self.norm1(eeg)
        eye = self.norm2(eye)

        h = torch.zeros((1, eeg.size(0), self.hidden_size), dtype=eeg.dtype,device=eeg.device)
        c_e = torch.zeros((1, eeg.size(0), self.hidden_size), dtype=eeg.dtype, device=eeg.device)
        c_f = torch.zeros((1, eye.size(0), self.hidden_size), dtype=eye.dtype, device=eye.device)

        eeg, _ = self.shared_lstm(eeg, (h, c_e))
        eye, _ = self.shared_lstm(eye, (h, c_f))

        eeg = self.dropout(eeg)
        eye = self.dropout(eye)
        return eeg, eye


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head):
        super(Attention, self).__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head ** -0.5

        self.to_Q = nn.Linear(dim, heads * dim_head, bias=False)
        self.to_K = nn.Linear(dim, heads * dim_head, bias=False)
        self.to_V = nn.Linear(dim, heads * dim_head, bias=False)
        self.to_out = nn.Linear(heads * dim_head, dim)
        self.norm = nn.LayerNorm(dim)

    def attention(self, Q, K, V):
        d_k = K.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        alpha_n = F.softmax(scores, dim=-1)
        output = torch.matmul(alpha_n, V)
        return output

    def forward(self, x):
        b, s, d = x.shape

        Q = self.to_Q(x).reshape(b, s, self.heads, self.dim_head).transpose(1, 2)
        K = self.to_K(x).reshape(b, s, self.heads, self.dim_head).transpose(1, 2)
        V = self.to_V(x).reshape(b, s, self.heads, self.dim_head).transpose(1, 2)

        out = self.attention(Q, K, V)
        out = out.transpose(1, 2).reshape(b, s, -1)
        out = self.to_out(out)
        out = self.norm(out + x)
        return out


class PositionalEncoder(nn.Module):
    def __init__(self, dim_head, mlp_len=7):
        super().__init__()
        self.d_model = dim_head
        pe = torch.zeros(mlp_len, dim_head)
        position = torch.arange(0, mlp_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim_head, 2).float() * (-math.log(10000.0) / dim_head))  # [d_model/2]
        # 交替填充sin/cos值 [6]()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return x


class EegSubNet(nn.Module):
    def __init__(self, dropout, dim, heads, dim_head, mlp_dim):
        super(EegSubNet, self).__init__()
        self.SelfAttention = Attention(dim, heads, dim_head)
        self.FeedForward = FeedForward(dim, mlp_dim, dropout)

        self.time_attn = nn.Sequential(
            nn.Linear(dim, 1),
            nn.Softmax(dim=1))

    def forward(self, x0):

        x_2 = self.SelfAttention(x0)
        x_3 = self.FeedForward(x_2)
        x = x_2 + x_3

        return x


class EyeSubNet(nn.Module):
    def __init__(self, dropout, dim, heads, dim_head, mlp_dim):
        super(EyeSubNet, self).__init__()

        self.dim = dim
        self.num_groups = 4
        self.group_dim = self.dim // self.num_groups
        self.group_mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(self.group_dim, dim // 2), nn.ReLU(), nn.Dropout(dropout))    #
            for _ in range(self.num_groups)])

        self.attention = Attention(dim=dim // 2, heads=1, dim_head=dim // 2)
        self.ffn = FeedForward(dim // 2, mlp_dim // 2, dropout)
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim // 2, dim)

    def forward(self, x0):
        x = x0.mean(dim=1)
        group_feats = []
        for i in range(self.num_groups):
            start = i * self.group_dim
            end = start + self.group_dim if i < self.num_groups - 1 else self.dim
            group = x[:, start:end]
            group_feats.append(self.group_mlps[i](group))

        x = torch.stack(group_feats, dim=1)
        x = x.mean(dim=1)

        x = self.attention(x.unsqueeze(1)).squeeze(1)
        x = self.ffn(x)
        x = x.unsqueeze(1).repeat(1, 7, 1)  # (B, 7, 128)
        x = self.fc(x)
        return self.norm(x)


class CrossModalAttention(nn.Module):
    def __init__(self, dim, heads, dim_head, dropout):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.eeg_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.eye_qkv = nn.Linear(dim, dim * 3, bias=False)

        self.modal_weight = nn.Sequential(
            nn.Linear(dim * 2, 2),
            nn.Softmax(dim=-1))

        self.to_out = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim))

    def forward(self, eeg, eye):
        b, s, d = eeg.shape
        def reshape_qkv(x, qkv):
            q, k, v = qkv(x).chunk(3, dim=-1)
            return [t.reshape(b, s, self.heads, d // self.heads).transpose(1, 2) for t in (q, k, v)]

        eeg_q, eeg_k, eeg_v = reshape_qkv(eeg, self.eeg_qkv)
        eye_q, eye_k, eye_v = reshape_qkv(eye, self.eye_qkv)

        eeg2eye_attn = (eeg_q @ eye_k.transpose(-2, -1)) * self.scale
        eeg2eye_attn = F.softmax(eeg2eye_attn, dim=-1)
        eeg_fused = (eeg2eye_attn @ eye_v).transpose(1, 2).reshape(b, s, d)

        eye2eeg_attn = (eye_q @ eeg_k.transpose(-2, -1)) * self.scale
        eye2eeg_attn = F.softmax(eye2eeg_attn, dim=-1)
        eye_fused = (eye2eeg_attn @ eeg_v).transpose(1, 2).reshape(b, s, d)

        eeg_eye_concat = torch.cat([eeg_fused, eye_fused], dim=-1)
        weights = self.modal_weight(eeg_eye_concat)
        weighted_fusion = weights[..., 0:1] * eeg_fused + weights[..., 1:2] * eye_fused
        final_fusion = self.to_out(weighted_fusion + eeg + eye)
        return final_fusion


class ModalConfidenceHead(nn.Module):

    def __init__(self, dim, num_classes, dropout=0.5):
        super().__init__()
        self.modal_pred_head = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim // 2, num_classes))

    def forward(self, modal_feat):

        feat = modal_feat.mean(dim=1)
        modal_logit = self.modal_pred_head(feat)
        modal_prob = F.softmax(modal_logit, dim=-1)
        entropy = - (modal_prob * torch.log(modal_prob + 1e-8)).sum(dim=-1, keepdim=True)
        max_entropy = torch.log(torch.tensor(modal_prob.shape[-1], device=modal_prob.device))
        conf_score = 1 - (entropy / max_entropy)
        return conf_score, modal_prob


class StudentNet(nn.Module):
    def __init__(self, eeg_dim,
                 eye_dim, hidden_size,num_layers,dim,heads,dim_head,
                 mlp_dim,num_classes,dropout):
        super().__init__()
        self.num_classes = num_classes
        self.mc_lstm = MCLSTM(eeg_dim, eye_dim, hidden_size, num_layers, dropout)
        self.eeg_subnet = EegSubNet(dropout, dim, heads, dim_head, mlp_dim)
        self.face_subnet = EyeSubNet(dropout, dim, heads, dim_head, mlp_dim)
        self.positional = PositionalEncoder(dim)

        self.cross_modal_attn = CrossModalAttention(dim, heads, dim_head, dropout)

        self.FeedForward = FeedForward(dim, mlp_dim, dropout)
        self.fc = nn.Linear(dim, num_classes)
        self.eeg_conf_head = ModalConfidenceHead(dim, num_classes, dropout)
        self.eye_conf_head = ModalConfidenceHead(dim, num_classes, dropout)

    def forward(self, v):
        eeg, eye = v
        eeg, eye = self.mc_lstm(eeg, eye)
        eeg = self.positional(eeg)
        eye = self.positional(eye)
        eeg = self.eeg_subnet(eeg)
        eye = self.face_subnet(eye)
        fusion_feature = self.cross_modal_attn(eeg, eye)
        feature = self.FeedForward(fusion_feature)
        avg_feature = feature.mean(dim=1)
        max_feat = feature.max(dim=1)[0]
        feature = avg_feature + max_feat
        logit = self.fc(feature)
        eeg_conf, eeg_prob = self.eeg_conf_head(eeg)
        eye_conf, eye_prob = self.eye_conf_head(eye)

        return feature, logit, eeg_conf, eye_conf, eeg_prob, eye_prob