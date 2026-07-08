# simple_gae_model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATv2Conv


class GCNEncoder(nn.Module):
    def __init__(self, in_channels, hidden, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden)
        self.conv2 = GCNConv(hidden,      hidden)
        self.conv3 = GCNConv(hidden,      out_channels)
        self.bn1   = nn.BatchNorm1d(hidden)
        self.bn2   = nn.BatchNorm1d(hidden)

    def forward(self, x, edge_index,edge_attr = None):
        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x = F.relu(self.bn2(self.conv2(x, edge_index)))
        return self.conv3(x, edge_index)


class GATEncoder(nn.Module):
    def __init__(self, in_channels, hidden, out_channels,edge_dim = 1,heads=2):
        super().__init__()
        self.conv1 = GATv2Conv(in_channels, hidden,       heads=heads, concat=False,edge_dim=edge_dim)
        self.conv2 = GATv2Conv(hidden,      hidden,       heads=heads, concat=False,edge_dim=edge_dim)
        self.conv3 = GATv2Conv(hidden,      out_channels, heads=1,     concat=False,edge_dim=edge_dim)
        self.bn1   = nn.BatchNorm1d(hidden)
        self.bn2   = nn.BatchNorm1d(hidden)

    def forward(self, x, edge_index, edge_attr):
        x = F.relu(self.bn1(self.conv1(x, edge_index,edge_attr)))
        x = F.relu(self.bn2(self.conv2(x, edge_index,edge_attr)))
        return self.conv3(x, edge_index,edge_attr)

class MLPDecoder(nn.Module):
    """
    두 노드의 z를 이어붙여서 MLP로 연결 확률 계산
    sigmoid(z_i · z_j) 대신 사용
    """
    def __init__(self, latent_dim, hidden=32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, z):
        N = z.size(0)
        # 모든 노드 쌍의 z를 이어붙임
        z_i = z.unsqueeze(1).expand(N, N, -1)  # [N, N, latent_dim]
        z_j = z.unsqueeze(0).expand(N, N, -1)  # [N, N, latent_dim]
        z_pair = torch.cat([z_i, z_j], dim=-1)  # [N, N, latent_dim*2]
        return torch.sigmoid(self.mlp(z_pair)).squeeze(-1)  # [N, N]
    

class GraphAE(nn.Module):
    def __init__(self, encoder, latent_dim, decoder_type="dot"):
        super().__init__()
        self.encoder      = encoder
        self.decoder_type = decoder_type
        if decoder_type == "mlp":
            self.decoder = MLPDecoder(latent_dim)

    def forward(self, x, edge_index, edge_attr=None):
        z = self.encoder(x, edge_index,edge_attr)
 
        if self.decoder_type == "dot":
            adj_pred = torch.sigmoid(z @ z.T)  # 기존 내적 방식
        else:
            adj_pred = self.decoder(z)          # MLP 방식

        N    = z.size(0)
        mask = ~torch.eye(N, dtype=torch.bool, device=z.device)
        adj_pred = adj_pred * mask.float()

        return adj_pred, z