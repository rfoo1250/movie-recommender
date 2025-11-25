from dataclasses import dataclass
from typing import Dict
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple

# Enforce required runtime dependencies
try:
    import torch
    from torch import nn
    from torch.utils.data import Dataset, DataLoader
except Exception:
    raise ImportError("tgnn.py requires PyTorch. Install it (e.g. `pip install torch`) before running.")

try:
    from torch_geometric_temporal.signal.dynamic_graph_temporal_signal import DynamicGraphTemporalSignal  # type: ignore
    try:
        from torch_geometric_temporal.nn.recurrent import GConvGRU  # type: ignore
    except Exception:
        GConvGRU = None
except Exception:
    raise ImportError(
        "tgnn.py requires `torch_geometric_temporal`. Install it from https://github.com/benedekrozemberczki/pytorch_geometric_temporal and its dependencies before running."
    )

PAD_IDX = 0

def build_item_mappings(items: pd.Series):
    uniq = np.unique(items.values)
    item2idx = {int(i): idx for idx, i in enumerate(uniq, start=1)}  # 1..N
    idx2item = {idx: int(i) for i, idx in item2idx.items()}
    return item2idx, idx2item

def make_user_sequences(df: pd.DataFrame, user_col="userId", item_col="movieId", time_col="timestamp"):
    df = df[[user_col, item_col, time_col]].sort_values([user_col, time_col])
    seqs = defaultdict(list)
    for u, g in df.groupby(user_col):
        seqs[int(u)] = g[item_col].astype(int).tolist()
    return seqs

class NextItemDataset(Dataset):
    def __init__(self, user_seqs: Dict[int, List[int]], item2idx: Dict[int,int], max_len: int = 50):
        self.max_len = max_len
        self.samples: List[Tuple[List[int], int]] = []
        for items in user_seqs.values():
            if len(items) < 2:
                continue
            for t in range(1, len(items)):
                hist = items[max(0, t - max_len):t]
                tgt  = items[t]
                hist_idx = [item2idx[i] for i in hist if i in item2idx]
                if not hist_idx or tgt not in item2idx:
                    continue
                self.samples.append((hist_idx, item2idx[tgt]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        hist_idx, tgt_idx = self.samples[idx]
        pad = self.max_len - len(hist_idx)
        if pad > 0:
            hist_idx = [PAD_IDX] * pad + hist_idx
        else:
            hist_idx = hist_idx[-self.max_len:]
        x = torch.tensor(hist_idx, dtype=torch.long)
        y = torch.tensor(tgt_idx, dtype=torch.long)
        return x, y

class NeuMFDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.users = df['user_idx'].values
        self.items = df['item_idx'].values
        self.labels = df['label'].values.astype(float)
    def __len__(self):
        return len(self.users)
    def __getitem__(self, idx):
        return (
            torch.tensor(self.users[idx], dtype=torch.long),
            torch.tensor(self.items[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.float)
        )

#######################
##### NeuMF Model #####
#######################

class NeuMF(nn.Module):
    def __init__(self, num_users, num_items, mf_dim=8, mlp_layer_sizes=[64,32,16,8]):
        super().__init__()
        # MF part
        self.user_embedding_mf = nn.Embedding(num_users, mf_dim)
        self.item_embedding_mf = nn.Embedding(num_items, mf_dim)
        # MLP part
        self.user_embedding_mlp = nn.Embedding(num_users, mlp_layer_sizes[0]//2)
        self.item_embedding_mlp = nn.Embedding(num_items, mlp_layer_sizes[0]//2)
        mlp_layers = []
        input_size = mlp_layer_sizes[0]
        for size in mlp_layer_sizes[1:]:
            mlp_layers.append(nn.Linear(input_size, size))
            mlp_layers.append(nn.ReLU())
            input_size = size
        self.mlp = nn.Sequential(*mlp_layers)
        # Final prediction
        self.output = nn.Linear(mf_dim + mlp_layer_sizes[-1], 1)

    def forward(self, user, item):
        mf_vector = self.user_embedding_mf(user) * self.item_embedding_mf(item)
        mlp_vector = torch.cat([self.user_embedding_mlp(user), self.item_embedding_mlp(item)], dim=-1)
        mlp_vector = self.mlp(mlp_vector)
        vector = torch.cat([mf_vector, mlp_vector], dim=-1)
        out = torch.sigmoid(self.output(vector))
        return out.squeeze()
    
#######################
##### Train Model #####
#######################

@dataclass
class NeuMFArtifacts:
    model: NeuMF
    user2idx: Dict[int,int]
    idx2user: Dict[int,int]
    item2idx: Dict[int,int]
    idx2item: Dict[int,int]

# -----------------------------
# Training function
# -----------------------------
def train_neumf_model(
    df_train: pd.DataFrame,
    user_col="userId", item_col="movieId", rating_col="rating",
    mf_dim=8, mlp_layer_sizes=[64,32,16,8],
    epochs=3, batch_size=256, lr=1e-3, device="cpu"
) -> NeuMFArtifacts:

    # 1. Build mappings
    user_ids = df_train[user_col].unique()
    user2idx = {u: idx for idx, u in enumerate(user_ids)}
    idx2user = {idx: u for u, idx in user2idx.items()}
    item2idx, idx2item = build_item_mappings(df_train[item_col])

    df_train['user_idx'] = df_train[user_col].map(user2idx)
    df_train['item_idx'] = df_train[item_col].map(item2idx)
    df_train['label'] = df_train[rating_col] / 5.0  # normalize ratings to [0,1]

    # 2. Dataset and loader
    ds = NeuMFDataset(df_train)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    # 3. Model, optimizer, loss
    model = NeuMF(num_users=len(user2idx), num_items=len(item2idx),
                  mf_dim=mf_dim, mlp_layer_sizes=mlp_layer_sizes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()  # explicit ratings

    # 4. Training loop
    model.train()
    for ep in range(1, epochs+1):
        total, n = 0.0, 0
        for u, i, y in dl:
            u, i, y = u.to(device), i.to(device), y.to(device)
            opt.zero_grad()
            pred = model(u, i)
            loss = loss_fn(pred, y)
            loss.backward()
            opt.step()
            total += float(loss.item()) * u.size(0)
            n += u.size(0)
        print(f"[NeuMF] epoch {ep}/{epochs} loss={total/n:.4f}")

    return NeuMFArtifacts(model, user2idx, idx2user, item2idx, idx2item)

def rerank_for_user(
    user_id: int,
    svd_candidates: List[Tuple[int, float]],
    gru_candidates: List[Tuple[int, float]],
    tgnn_candidates: List[Tuple[int, float]],
    artifacts: NeuMFArtifacts,
    device="cpu",
    top_k=None
):
    """
    Rerank merged candidates for a single user using a trained NeuMF model.

    Inputs:
        user_id:           The user to rerank for.
        svd_candidates:    List[(item_id, score)]
        gru_candidates:    List[(item_id, score)]
        tgnn_candidates:   List[(item_id, score)]
        artifacts:         NeuMFArtifacts(model, user2idx, item2idx, ...)
        device:            'cpu' or 'cuda'
        top_k:             Optional number of top results to return.

    Output:
        List[(item_id, neumf_score)]
    """

    model = artifacts.model.to(device)
    model.eval()

    # 1. Merge unique item IDs
    combined_items = set()
    combined_items.update(i for i, _ in svd_candidates)
    combined_items.update(i for i, _ in gru_candidates)
    combined_items.update(i for i, _ in tgnn_candidates)

    # 2. Keep only items present in NeuMF item2idx
    filtered_items = [i for i in combined_items if i in artifacts.item2idx]

    if not filtered_items:
        print("[NeuMF] Warning: No candidates match item2idx mapping")
        return []

    # 3. Build tensors
    uidx = artifacts.user2idx.get(user_id)
    if uidx is None:
        raise ValueError(f"User {user_id} not found in NeuMF user2idx!")

    user_tensor = torch.tensor([uidx] * len(filtered_items), dtype=torch.long).to(device)
    item_tensor = torch.tensor([artifacts.item2idx[i] for i in filtered_items], dtype=torch.long).to(device)

    # 4. Predict scores
    with torch.no_grad():
        scores = model(user_tensor, item_tensor).cpu().numpy()

    # 5. Sort by NeuMF score (higher = more relevant)
    reranked = sorted(
        zip(filtered_items, scores),
        key=lambda x: x[1],
        reverse=True
    )

    # Optionally keep only top_k
    if top_k is not None:
        reranked = reranked[:top_k]

    return reranked