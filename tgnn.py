from dataclasses import dataclass
from typing import Dict, List, Tuple, Any
from collections import defaultdict
import math

import numpy as np
import pandas as pd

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
    cols = [user_col, item_col]
    if time_col in df.columns:
        cols.append(time_col)
    df2 = df[cols].sort_values([user_col, time_col]) if time_col in df.columns else df[cols].sort_values(user_col)
    seqs = defaultdict(list)
    for u, g in df2.groupby(user_col):
        if time_col in df.columns:
            seqs[int(u)] = list(zip(g[item_col].astype(int).tolist(), g[time_col].tolist()))
        else:
            seqs[int(u)] = [(i, None) for i in g[item_col].astype(int).tolist()]
    return seqs


class NextItemTemporalDataset(Dataset):
    def __init__(self, user_seqs: Dict[int, List[Tuple[int, Any]]], item2idx: Dict[int,int], max_len: int = 50):
        self.max_len = max_len
        self.samples: List[Tuple[List[int], int]] = []
        for items in user_seqs.values():
            seq = [i for i, _ in items]
            if len(seq) < 2:
                continue
            for t in range(1, len(seq)):
                hist = seq[max(0, t - max_len):t]
                tgt = seq[t]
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


class TGNNSimple(nn.Module):
    def __init__(self, num_items: int, emb_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.emb = nn.Embedding(num_items + 1, emb_dim, padding_idx=PAD_IDX)
        self.fc = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_items + 1)
        )

    def forward(self, x):
        e = self.emb(x)
        mask = (x != PAD_IDX).unsqueeze(-1).float()
        summed = (e * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / denom
        return self.fc(pooled)


@dataclass
class TGNNArtifacts:
    model: Any
    item2idx: Dict[int,int]
    idx2item: Dict[int,int]
    user_hist_idx: Dict[int, List[int]]
    max_len: int


def train_tgnn_model(df_train: pd.DataFrame,user_col="userId", item_col="movieId", time_col="timestamp", rating_col: str = "rating", max_len=50, emb_dim=64, hidden_dim=128,epochs=3, batch_size=256, lr=1e-3, device="cpu") -> TGNNArtifacts:

    item2idx, idx2item = build_item_mappings(df_train[item_col])
    user_seqs = make_user_sequences(df_train, user_col, item_col, time_col)

    ds = NextItemTemporalDataset(user_seqs, item2idx, max_len=max_len)
    if len(ds) == 0:
        raise RuntimeError("Not enough sequential data to train T-GNN.")
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    use_graph = time_col in df_train.columns
    if use_graph:
        unique_items = sorted(df_train[item_col].unique().tolist())
        item_to_idx = {it: i for i, it in enumerate(unique_items)}
        snapshots = []
        for ts, grp in df_train.groupby(time_col):
            edge_index_pairs = []
            edge_weights = []
            node_feat = {it: [0.0, 0.0] for it in unique_items}
            for uid, g2 in grp.groupby(user_col):
                items = g2[item_col].astype(object).tolist()
                for i in range(len(items)):
                    for j in range(i + 1, len(items)):
                        a = item_to_idx[items[i]]
                        b = item_to_idx[items[j]]
                        edge_index_pairs.append((a, b))
                        edge_index_pairs.append((b, a))
                        edge_weights.append(1.0)
                        edge_weights.append(1.0)
                for it in items:
                    node_feat[it][0] += 1.0
                    try:
                        node_feat[it][1] += float(g2[g2[item_col] == it][rating_col].mean())
                    except Exception:
                        node_feat[it][1] += 0.0

            if len(edge_index_pairs) == 0:
                edge_index = []
            else:
                edge_index = [list(x) for x in zip(*edge_index_pairs)]

            feat = []
            for it in unique_items:
                cnt, mean_sum = node_feat[it]
                mean = mean_sum / cnt if cnt > 0 else 0.0
                feat.append([float(cnt), float(mean)])

            snapshots.append((edge_index, edge_weights, feat))

        edge_indices = [s[0] for s in snapshots]
        edge_weights = [s[1] for s in snapshots]
        features = [s[2] for s in snapshots]
        targets = [[0.0] * len(unique_items) for _ in snapshots]
        dataset = DynamicGraphTemporalSignal(edge_indices, edge_weights, features, targets)

    # prefer GConvGRU when available and when graph snapshots exist
    device_obj = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if use_graph and GConvGRU is not None:
        model = GConvGRU(in_channels=len(features[0][0]), out_channels=hidden_dim).to(device_obj)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            n = 0
            for snapshot in dataset:
                (edge_index, edge_weight, x), y = snapshot
                if len(edge_index) == 0:
                    continue
                edge_index_t = torch.tensor(edge_index, dtype=torch.long).to(device_obj)
                x_t = torch.tensor(x, dtype=torch.float).to(device_obj)
                optimizer.zero_grad()
                out = model(x_t, edge_index_t)
                loss = out.norm(p=2, dim=1).mean()
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
                n += 1
            print(f"[TGNN-GConvGRU] epoch {epoch+1}/{epochs} avg_loss={(total_loss/n if n else 0.0):.4f}")

        # get embeddings from last snapshot
        model.eval()
        with torch.no_grad():
            if len(edge_indices) and len(edge_indices[-1]) > 0:
                x_t = torch.tensor(features[-1], dtype=torch.float).to(device_obj)
                ei_t = torch.tensor(edge_indices[-1], dtype=torch.long).to(device_obj)
                emb = model(x_t, ei_t)
                emb_norm = emb.norm(p=2, dim=1).cpu().numpy()
            else:
                emb_norm = [0.0] * len(unique_items)

        grouped = df_train.groupby(item_col)[rating_col].agg(['mean', 'count']).reset_index()
        stats_map = {row[item_col]: (float(row['mean']), int(row['count'])) for _, row in grouped.iterrows()}
        item_scores = {}
        for it in unique_items:
            mean_rating, cnt = stats_map.get(it, (0.0, 0))
            idx = item_to_idx[it]
            item_scores[it] = float(emb_norm[idx]) * (mean_rating * math.log1p(cnt) + 1e-6)

    else:
        # pooled embedding model (still requires torch and torch_geometric_temporal present)
        model = TGNNSimple(num_items=len(item2idx), emb_dim=emb_dim, hidden_dim=hidden_dim).to(device_obj)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()
        model.train()
        for ep in range(1, epochs + 1):
            total, n = 0.0, 0
            for x, y in dl:
                x, y = x.to(device_obj), y.to(device_obj)
                opt.zero_grad()
                logits = model(x)
                loss = loss_fn(logits, y)
                loss.backward()
                opt.step()
                total += float(loss.item()) * x.size(0)
                n += x.size(0)
            print(f"[TGNN-pool] epoch {ep}/{epochs} loss={total/n:.4f}")

        # compute average logits across dataset as proxy item scores
        model.eval()
        logits_accum = None
        count = 0
        for hist_idx, tgt in ds.samples:
            x = torch.tensor([hist_idx], dtype=torch.long, device=device_obj)
            with torch.no_grad():
                logits = model(x).squeeze(0).cpu().float()
            if logits_accum is None:
                logits_accum = logits
            else:
                logits_accum += logits
            count += 1
        if logits_accum is None:
            logits_accum = torch.zeros(len(item2idx) + 1)
        avg_logits = (logits_accum / max(1, count)).numpy()
        item_scores = {}
        grouped = df_train.groupby(item_col)[rating_col].agg(['mean', 'count']).reset_index()
        stats_map = {row[item_col]: (float(row['mean']), int(row['count'])) for _, row in grouped.iterrows()}
        for it, idx in item2idx.items():
            mean_rating, cnt = stats_map.get(it, (0.0, 0))
            item_scores[it] = float(avg_logits[idx]) * (mean_rating * math.log1p(cnt) + 1e-6)

    user_seen: Dict[Any, set] = {}
    for uid, grp in df_train.groupby(user_col):
        user_seen[uid] = set(grp[item_col].astype(object).tolist())

    user_hist_idx = {}
    for u, items in user_seqs.items():
        seq = [i for i, _ in items]
        idx_seq = [item2idx[i] for i in seq if i in item2idx][-max_len:]
        if len(idx_seq) < max_len:
            idx_seq = [PAD_IDX] * (max_len - len(idx_seq)) + idx_seq
        user_hist_idx[u] = idx_seq

    return TGNNArtifacts(model, item2idx, idx2item, user_hist_idx, max_len)


@torch.no_grad()
def get_top_n_candidates(artifacts: TGNNArtifacts, raw_user_id: int, seen_items_train: set = None, n: int = 100, device: str = "cpu"):
    model = artifacts.model.to(device).eval()
    if raw_user_id not in artifacts.user_hist_idx:
        return []
    x = torch.tensor([artifacts.user_hist_idx[raw_user_id]], dtype=torch.long, device=device)
    logits = model(x).squeeze(0)
    scores = logits.clone()
    scores[PAD_IDX] = -1e9

    if seen_items_train is None:
        seen_raw = set()
        for idx in artifacts.user_hist_idx.get(raw_user_id, []):
            if idx != PAD_IDX:
                raw = artifacts.idx2item.get(idx)
                if raw is not None:
                    seen_raw.add(raw)
    else:
        seen_raw = set(int(x) for x in seen_items_train)

    for raw_it in seen_raw:
        idx = artifacts.item2idx.get(int(raw_it))
        if idx is not None:
            scores[idx] = -1e9

    topk = torch.topk(scores, k=min(n, scores.numel())).indices.tolist()
    out = []
    for idx in topk:
        if idx == PAD_IDX:
            continue
        it = artifacts.idx2item.get(idx)
        if it is not None:
            out.append((it, float(logits[idx].item())))
        if len(out) >= n:
            break
    return out
