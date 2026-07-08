# simple_gae_train.py

import torch
import torch.nn.functional as F
from torch_geometric.utils import to_dense_adj
from simple_gae_model import GCNEncoder, GATEncoder, GraphAE
from simple_gae_data import DATASET


# ── 설정 ──────────────────────────────────────────
ENCODER_TYPE = "GAT"    # "GCN" 또는 "GAT"
IN_CHANNELS  = 2
HIDDEN       = 64
LATENT_DIM   = 16 # 16
EPOCHS       = 30000
LR           = 1e-5
DECODER_TYPE = "mlp"    # "dot" 또는 "mlp"
SAVE_PATH    = f"simple_gae_{ENCODER_TYPE.lower()}_{DECODER_TYPE}_{len(DATASET)}.pt"
# ──────────────────────────────────────────────────

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model():
    if ENCODER_TYPE == "GCN":
        encoder = GCNEncoder(IN_CHANNELS, HIDDEN, LATENT_DIM)
    else:
        encoder = GATEncoder(IN_CHANNELS, HIDDEN, LATENT_DIM)
    return GraphAE(encoder, latent_dim=LATENT_DIM, decoder_type=DECODER_TYPE)


def compute_loss(adj_pred, edge_index, N):
    adj_true  = to_dense_adj(edge_index, max_num_nodes=N).squeeze(0) # edge index를 인접 행렬로 변환
    # squeeze(0)는 배치 차원을 없애주기 위한 것

    # 자기 자신에 대한 연결은 0으로 강제
    mask     = ~torch.eye(N, dtype=torch.bool, device=adj_pred.device)
    adj_pred = adj_pred * mask.float()
    adj_true = adj_true * mask.float()

    # 데이터에서 1이 적고 0이 많을 때, 1을 틀리면 더 큰 벌점을 주는 보정 장치
    n_pos      = adj_true.sum() + 1e-8 # 1의 개수
    n_neg      = (mask.sum() - n_pos) + 1e-8   # 대각선 제외한 총 원소 수
    pos_weight = n_neg / n_pos # 연결된 것과 연결되지 않은 것의 비율

    # 엣지를 있다고 해야 하는데 없다고 하면 더 크게 벌점을 준다

    #weight = adj_true * pos_weight + (1 - adj_true)
    #      = adj_true * 2.375     + (1 - adj_true)
    # y=1인 위치: 1 * 2.375 + 0 = 2.375  ← 엣지 손실에 2.375배 가중
    # y=0인 위치: 0 * 2.375 + 1 = 1.0    ← 비엣지 손실은 그대로

    # loss = -[y * log(p) + (1-y) * log(1-p)]
    # y = 실제값 (adj_true)
    # p = 예측값 (adj_pred)

    # 값 범위 확인
    pred_vals = adj_pred[mask]
    true_vals = adj_true[mask]
    

    return F.binary_cross_entropy(
        pred_vals, true_vals
        #weight=1 #adj_true * pos_weight + (1 - adj_true)
    )

def evaluate_loss(model):
    """
    현재 모델을 eval 모드에서 다시 평가하는 함수.
    test.py에서 보는 loss와 같은 기준으로 계산됨.
    """
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for data in DATASET:
            data = data.to(DEVICE)
            N = data.x.size(0)

            adj_pred, _ = model(
                data.x,
                data.edge_index,
                data.edge_attr
            )

            loss = compute_loss(adj_pred, data.edge_index, N)
            total_loss += loss.item()

    avg_loss = total_loss / len(DATASET)
    return avg_loss

def train():

    print(f"인코더: {ENCODER_TYPE}  |  IN_CHANNELS: {IN_CHANNELS}")
    print(f"학습/테스트 데이터: {len(DATASET)}개\n")

    model     = build_model().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=100, factor=0.5)
    best_loss = float('inf')

    total_z = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        for data in DATASET:
            data        = data.to(DEVICE)
            N           = data.x.size(0)   # ← 수정 노드 수
            adj_pred, z = model(data.x, data.edge_index,data.edge_attr)
            # ── 디버깅: adj_pred 대신 adj_true 넣어보기 ──
            # from torch_geometric.utils import to_dense_adj
            # adj_true_debug = to_dense_adj(data.edge_index, max_num_nodes=N).squeeze(0)
            # loss = compute_loss(adj_true_debug, data.edge_index, N)  # ← 여기
            # # ──────────────────────────────────────────────
            loss        = compute_loss(adj_pred, data.edge_index, N)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg = total_loss / len(DATASET)
        scheduler.step(avg)
        if avg < best_loss:
            best_loss = avg
            torch.save(model.state_dict(), SAVE_PATH)
        if epoch % 300 == 0:
            print("===================================================")
            print(f"[Epoch {epoch:04d}] loss: {avg:.6f}")
            print(f"z 표준편차: {z.std().item():.4f}")
            print(f"adj_pred 평균: {adj_pred.mean().item():.4f}")
            print(f"adj_pred 최솟값: {adj_pred.min().item():.4f}")
            print(f"adj_pred 최댓값: {adj_pred.max().item():.4f}")

    print(f"\n✅ 완료. 최저 loss: {best_loss:.6f}  저장: {SAVE_PATH}")
    
    # ── 마지막 epoch adj_pred 출력 ──────────────────
    model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))

    # ────────────train/ eval 모드 loss 차이 비교 (원인이 batch normalization 이라면?)──────────
    data_debug = DATASET[0].to(DEVICE)

    model.train()
    with torch.no_grad():
        adj_pred_train, _ = model(data_debug.x, data_debug.edge_index, data_debug.edge_attr)
        loss_train = compute_loss(adj_pred_train, data_debug.edge_index, data_debug.x.size(0))
        print(f"train 모드 loss: {loss_train.item():.6f}")

    model.eval()
    with torch.no_grad():
        adj_pred_eval, _ = model(data_debug.x, data_debug.edge_index, data_debug.edge_attr)
        loss_eval = compute_loss(adj_pred_eval, data_debug.edge_index, data_debug.x.size(0))
        print(f"eval 모드 loss: {loss_eval.item():.6f}")
    # ─────────────────────────────────────────────────

    torch.set_printoptions(precision=5, sci_mode=False) 

    with torch.no_grad():
        data        = DATASET[0].to(DEVICE)
        N = data.x.size(0)

        adj_pred, _ = model(data.x, data.edge_index, data.edge_attr)
        adj_true    = to_dense_adj(data.edge_index,
                                   max_num_nodes=data.x.size(0)).squeeze(0)
        
            # ── 임시 디버깅 ──────────────────────────────────
        mask = ~torch.eye(N, dtype=torch.bool, device=adj_pred.device)
        pred_vals = adj_pred[mask]
        true_vals = adj_true[mask]
        print(f"pred min={pred_vals.min():.4f} max={pred_vals.max():.4f}")
        print(f"true min={true_vals.min():.4f} max={true_vals.max():.4f}")
        # ─────────────────────────────────────────────────

        
        final_loss = compute_loss(adj_pred= adj_pred,edge_index= data.edge_index,N=N)


    print(f"\n[저장된 best model loss]")
    print(final_loss.item())

    print(f"\n[저장된 best model adj_pred]")
    print(adj_pred.cpu())

    print(f"\n[adj_true]")
    print(adj_true.cpu())

if __name__ == "__main__":
    train()
    