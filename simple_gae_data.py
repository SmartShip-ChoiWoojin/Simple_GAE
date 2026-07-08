# simple_gae_data.py

import torch
import numpy as np
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected


def make_data(pos_list, edge_list, name=""):
    pos        = torch.tensor(pos_list, dtype=torch.float)
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    edge_index = to_undirected(edge_index)

    # 노드 피처: x, y 좌표만
    x = pos  # [N, 2]

    pos_np    = pos.numpy()
    src, dst  = edge_index[0].numpy(), edge_index[1].numpy()
    dists     = np.linalg.norm(pos_np[src] - pos_np[dst], axis=1, keepdims=True) # 연결 된 노드 간의 유클리드 거리
    edge_attr = torch.tensor(dists, dtype=torch.float)

    data      = Data(x=x, pos=pos, edge_index=edge_index, edge_attr=edge_attr)
    data.name = name
    return data


def make_grid(rows, cols, row_offset=0, col_offset=0):
    """rows x cols 격자 노드 좌표와 엣지 자동 생성"""
    pos = []
    for r in range(rows):
        for c in range(cols):
            pos.append([row_offset + r, col_offset + c])

    edges = []
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            if c + 1 < cols:          # 가로 엣지
                edges.append([idx, idx + 1])
            if r + 1 < rows:          # 세로 엣지
                edges.append([idx, idx + cols])
    return pos, edges


pos_case1 = [
    [0,0],[0,1],[0,2],
    [1,0],[1,1],[1,2],
    [2,0],[2,1],[2,2],
]

edge_A = [   # 정상
    [0,1],[1,2],[3,4],[4,5],[6,7],[7,8],
    [0,3],[3,6],[1,4],[4,7],[2,5],[5,8],
]
# ── 베이스: 3x3 격자 ──────────────────────────────
pos_base, edge_base = make_grid(3, 3)

# ── 왼쪽으로 붙인 것: 3x4 (왼쪽 열 추가) ─────────
pos_left, edge_left = make_grid(3, 4)

# ── 아래쪽으로 붙인 것: 4x3 (아래 행 추가) ────────
pos_bottom, edge_bottom = make_grid(4, 3)

# ── 오른쪽으로 붙인 것: 3x4 (오른쪽 열 추가) ──────
pos_right, edge_right = make_grid(3, 4)

# ── 모든 방향으로 붙인 것: 5x5 ────────────────────
pos_all, edge_all = make_grid(5, 5)

edge_B = edge_A + [[4,8]]   # 대각선 1
edge_C = edge_A + [[5,7]]   # 대각선 2
edge_D = edge_A + [[0,4]]   # 대각선 3
edge_E = edge_A + [[1,5]]   # 대각선 4


# ── 데이터셋 ──────────────────────────────────────
DATASET = [
    make_data(pos_base,   edge_base,   name="base_3x3"),
    make_data(pos_left,   edge_left,   name="left_3x4"),
    make_data(pos_bottom, edge_bottom, name="bottom_4x3"),
    make_data(pos_right,  edge_right,  name="right_3x4"),
    make_data(pos_all,    edge_all,    name="all_5x5"),
]

if __name__ == "__main__":
    data = DATASET[0]
    print(f"data.node :{data.x}")
    print(f"data.edge_attr shape: {data.edge_attr.shape}")
    print(f"data.edge_attr:\n{data.edge_attr}")
    print(f"min: {data.edge_attr.min():.4f}")
    print(f"max: {data.edge_attr.max():.4f}")

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(DATASET), figsize=(4 * len(DATASET), 4))

    for ax, data in zip(axes, DATASET):
        pos_np = data.pos.numpy()
        ei     = data.edge_index.numpy()

        # 엣지 그리기
        seen = set()
        for j in range(ei.shape[1]):
            u, v = ei[0, j], ei[1, j]
            key  = (min(u, v), max(u, v))
            if key in seen:
                continue
            seen.add(key)
            ax.plot([pos_np[u, 0], pos_np[v, 0]],
                    [pos_np[u, 1], pos_np[v, 1]],
                    color='steelblue', linewidth=1.5)

        # 노드 그리기
        ax.scatter(pos_np[:, 0], pos_np[:, 1],
                   s=300, c='steelblue', edgecolors='k')

        # 노드 번호
        for i, (x, y) in enumerate(pos_np):
            ax.text(x, y, str(i), fontsize=9,
                    ha='center', va='center',
                    color='black', fontweight='bold')

        ax.set_title(data.name, fontsize=11)
        ax.axis('equal')
        ax.axis('off')

    plt.tight_layout()
    plt.show()

