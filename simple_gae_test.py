# simple_gae_test.py

import torch
import numpy as np
import matplotlib.pyplot as plt
from simple_gae_model import GCNEncoder, GATEncoder, GraphAE
from simple_gae_data import DATASET
from torch_geometric.utils import to_dense_adj
from simple_gae_train import (ENCODER_TYPE, IN_CHANNELS,
                               HIDDEN, LATENT_DIM, SAVE_PATH,DECODER_TYPE,compute_loss)

THRESHOLD = 0.99
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    if ENCODER_TYPE == "GCN":
        encoder = GCNEncoder(IN_CHANNELS, HIDDEN, LATENT_DIM)
    else:
        encoder = GATEncoder(IN_CHANNELS, HIDDEN, LATENT_DIM)
    model = GraphAE(encoder, latent_dim=LATENT_DIM, decoder_type=DECODER_TYPE).to(DEVICE)
    model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))
    model.eval()
    return model


def draw(ax, pos, edge_np, title, color):
    seen = set()
    for j in range(edge_np.shape[1]):
        u, v = int(edge_np[0,j]), int(edge_np[1,j])
        key  = (min(u,v), max(u,v))
        if key in seen:
            continue
        seen.add(key)
        ax.plot([pos[u,0], pos[v,0]], [pos[u,1], pos[v,1]],
                color=color, linewidth=2)
    ax.scatter(pos[:,0], pos[:,1], s=300, c='steelblue',
               zorder=5, edgecolors='k')
    for i, (x, y) in enumerate(pos):
        ax.text(x, y, str(i), fontsize=9, ha='center',
                va='center', color='white', fontweight='bold')
    ax.set_title(title, fontsize=11)
    ax.axis('equal')
    ax.axis('off')


def test():
    model = load_model()

    for i, data in enumerate(DATASET):
        data    = data.to(DEVICE)
        N       = data.x.size(0)
        pos     = data.pos.cpu().numpy()
        orig_ei = data.edge_index.cpu().numpy()

        with torch.no_grad():
            adj_pred, _ = model(data.x, data.edge_index,data.edge_attr)

            # ── loss 계산 ──────────────────────────────
            loss = compute_loss(adj_pred, data.edge_index, N)
            print(f"[{data.name}] test loss: {loss.item():.6f}")
            # ───────────────────────────────────────────

        # ── 디버깅: adj_pred 대신 adj_true 넣기 ──────────
        
        adj_np = adj_pred.cpu().numpy()  #← 원래 코드
        adj_true = to_dense_adj(data.edge_index, max_num_nodes=N).squeeze(0).cpu().numpy()
        # ──────────────────────────────────────────────────
        # 연결된 곳 vs 연결 안된 곳 확률 분포
        pos_probs = adj_np[adj_true == 1]
        neg_probs = adj_np[adj_true == 0]

        print(f"\n[{data.name}]")
        print(f"연결된 곳 확률:     min={pos_probs.min():.3f}  max={pos_probs.max():.3f}  mean={pos_probs.mean():.3f}")
        print(f"연결 안된 곳 확률:  min={neg_probs.min():.3f}  max={neg_probs.max():.3f}  mean={neg_probs.mean():.3f}")
        print(f"→ 두 그룹이 겹치는 구간: {neg_probs.max():.3f} ~ {pos_probs.min():.3f}")

        # 어떤 비연결 쌍이 높은 확률을 갖는지 출력
        print("\n비연결인데 확률이 높은 쌍 (0.5 이상):")
        for u in range(N):
            for v in range(u+1, N):
                if adj_true[u][v] == 0 and adj_np[u][v] >= 0.5:
                    print(f"  노드 {u}-{v}: 확률={adj_np[u][v]:.3f}  (실제 비연결)")
                

        print("\n연결인데 확률이 낮은 쌍 (0.5 미만):")
        for u in range(N):
            for v in range(u+1, N):
                if adj_true[u][v] == 1 and adj_np[u][v] < 0.5:
                    print(f"  노드 {u}-{v}: 확률={adj_np[u][v]:.3f}  (실제 연결)")
                

        recon_edges = [
            [u, v] for u in range(N)
                    for v in range(u+1, N)
                    if adj_np[u, v] >= THRESHOLD
        ]

        orig_cnt  = orig_ei.shape[1] // 2
        recon_cnt = len(recon_edges)
        match     = "✅" if orig_cnt == recon_cnt else "❌"
        print(f"[{data.name}]  원본: {orig_cnt}개  재구성: {recon_cnt}개  {match}")

        # ── 1개씩 따로 띄우기 ──────────────────────
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        fig.suptitle(f"{ENCODER_TYPE} AE — {data.name}", fontsize=13)

        draw(axes[0], pos, orig_ei, "Input Mesh", "steelblue")

        if recon_edges:
            recon_ei = np.array(recon_edges).T
            draw(axes[1], pos, recon_ei,
                 f"reconstruction ({recon_cnt})", "green")
        else:
            axes[1].text(0.5, 0.5, "재구성 엣지 없음",
                         ha='center', va='center',
                         transform=axes[1].transAxes)
            axes[1].axis('off')

        plt.tight_layout()
        plt.savefig(f"reconstruction_{ENCODER_TYPE}_{data.name}.png", dpi=120)
        plt.show()


if __name__ == "__main__":
    test()