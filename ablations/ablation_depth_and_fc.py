import time
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, IterableDataset, DataLoader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def normalize_and_canonicalize_padded(A, b, c, input_h, input_w):
    m, n = A.shape
    eps = 1e-8
    row_scales = np.maximum(np.max(np.abs(A), axis=1), np.abs(b))
    row_scales = np.maximum(row_scales, eps)[:, None]
    A_norm = A / row_scales
    b_norm = b / row_scales.squeeze(1)

    c_scale = max(np.max(np.abs(c)), eps)
    c_norm = c / c_scale

    M = np.zeros((m + 1, n + 1), dtype=np.float32)
    M[0, 1:] = c_norm
    M[1:, 0] = b_norm
    M[1:, 1:] = A_norm

    X_pad = np.zeros((input_h, input_w), dtype=np.float32)
    X_pad[: m + 1, : n + 1] = M
    return X_pad

def generate_lp_generalized_var(m_max, n_max, input_h, input_w, fixed_shape=False, regime=None):
    if fixed_shape:
        m, n = m_max, n_max
    else:
        m = np.random.randint(max(4, m_max // 2), m_max + 1)
        n = np.random.randint(max(4, n_max // 2), n_max + 1)

    if regime is None:
        regime = np.random.choice(
            ["dense", "sparse", "extreme", "oblique"],
            p=[0.30, 0.35, 0.20, 0.15]
        )

    k = np.random.randint(0, n + 1)
    y = np.full((n_max,), 2.0, dtype=np.float32)
    y[:n] = 0.0

    b = np.random.uniform(1.0, 10.0, size=(m,)).astype(np.float32)
    c = np.random.uniform(-5.0, 5.0, size=(n,)).astype(np.float32)
    A = np.random.uniform(-5.0, 5.0, size=(m, n)).astype(np.float32)

    if regime == "sparse":
        density = np.random.uniform(0.01, 0.15)
        mask = (np.random.rand(m, n) < density).astype(np.float32)
        A = A * mask

    unb_cols = np.random.choice(n, size=k, replace=False) if k > 0 else np.array([], dtype=int)

    if regime == "oblique" and k >= 2:
        for idx in range(0, len(unb_cols) - 1, 2):
            j1, j2 = unb_cols[idx], unb_cols[idx + 1]
            A[:, j1] = np.random.uniform(-5.0, 3.0, size=(m,))
            A[:, j2] = -A[:, j1] - np.random.uniform(0.1, 2.0, size=(m,))
            c[j1] = np.random.uniform(1.0, 5.0)
            c[j2] = np.random.uniform(1.0, 5.0)
            y[j1] = 1.0
            y[j2] = 1.0
        if len(unb_cols) % 2 == 1:
            j_last = unb_cols[-1]
            A[:, j_last] = -np.abs(A[:, j_last])
            c[j_last] = np.random.uniform(0.5, 5.0)
            y[j_last] = 1.0
    else:
        for j in unb_cols:
            A[:, j] = -np.abs(A[:, j])
            c[j] = np.random.uniform(0.5, 5.0)
            y[j] = 1.0

    bounded_cols = [j for j in range(n) if y[j] == 0.0]
    for j in bounded_cols:
        if np.random.rand() < 0.35:
            A[:, j] = -np.abs(A[:, j])
            block_row = np.random.randint(0, m)
            A[block_row, j] = np.random.uniform(0.05, 1.0)
            c[j] = np.random.uniform(0.5, 5.0)

    if regime == "extreme":
        row_factors = 10.0 ** np.random.uniform(-3, 4, size=(m, 1)).astype(np.float32)
        obj_factor = 10.0 ** np.random.uniform(-3, 4)
        A = A * row_factors
        b = b * row_factors.squeeze(1)
        c = c * obj_factor

    X_pad = normalize_and_canonicalize_padded(A, b, c, input_h, input_w)
    return X_pad, y

class StreamingLPDataset(IterableDataset):
    def __init__(self, num_samples, m_max, n_max, input_h, input_w):
        super().__init__()
        self.num_samples = num_samples
        self.m_max, self.n_max = m_max, n_max
        self.input_h, self.input_w = input_h, input_w

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        n_gen = self.num_samples if worker_info is None else math.ceil(self.num_samples / worker_info.num_workers)
        for _ in range(n_gen):
            X, y = generate_lp_generalized_var(self.m_max, self.n_max, self.input_h, self.input_w, fixed_shape=False)
            yield torch.from_numpy(X).unsqueeze(0), torch.from_numpy(y)

class FixedEvalLPDatasetVar(Dataset):
    def __init__(self, num_samples, m_max, n_max, input_h, input_w, regime=None):
        self.X = np.zeros((num_samples, 1, input_h, input_w), dtype=np.float32)
        self.y = np.zeros((num_samples, n_max), dtype=np.float32)
        for i in range(num_samples):
            xp, yp = generate_lp_generalized_var(
                m_max, n_max, input_h, input_w, fixed_shape=(regime is not None), regime=regime
            )
            self.X[i, 0], self.y[i] = xp, yp

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), torch.from_numpy(self.y[idx])

class ULPNetAblation(nn.Module):
    def __init__(self, m, n, k=32, num_outputs=100, num_blocks=2, head_type="colpool"):
        super().__init__()
        self.m, self.n = m, n
        self.head_type = head_type
        self.row_conv = nn.Conv2d(1, k, kernel_size=(m, 1))
        self.col_conv = nn.Conv2d(1, k, kernel_size=(1, n))

        channels = [2 * k, 64, 128, 128, 128]
        blocks = []
        for i in range(num_blocks):
            in_c, out_c = channels[i], channels[i + 1]
            blocks.extend([
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU()
            ])
        self.conv_blocks = nn.Sequential(*blocks)
        last_c = channels[num_blocks]

        if head_type == "colpool":
            self.col_pool = nn.AdaptiveAvgPool2d((1, n))
            self.head = nn.Sequential(
                nn.Conv1d(last_c, 64, kernel_size=1),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Conv1d(64, 1, kernel_size=1)
            )
        elif head_type == "fc_flat":
            flat_dim = last_c * m * n
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(flat_dim, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Linear(256, num_outputs)
            )
        elif head_type == "fc_gap":
            self.gap = nn.AdaptiveAvgPool2d((1, 1))
            self.head = nn.Sequential(
                nn.Linear(last_c, 256),
                nn.ReLU(),
                nn.Linear(256, num_outputs)
            )

    def forward(self, x):
        r = self.row_conv(x).repeat(1, 1, self.m, 1)
        c = self.col_conv(x).repeat(1, 1, 1, self.n)
        f = self.conv_blocks(torch.cat([r, c], dim=1))

        if self.head_type == "colpool":
            out = self.head(self.col_pool(f).squeeze(2)).squeeze(1)
            return out[:, 1:]
        elif self.head_type == "fc_flat":
            return self.head(f)
        elif self.head_type == "fc_gap":
            return self.head(self.gap(f).view(x.size(0), -1))

def masked_bce_loss(logits, targets, pos_weight=1.5):
    valid = (targets != 2.0)
    t_clean = torch.where(valid, targets, torch.zeros_like(targets))
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits, t_clean, pos_weight=torch.tensor([pos_weight], device=logits.device), reduction="none"
    )
    return (loss * valid.float()).sum() / (valid.float().sum() + 1e-8)

def evaluate_model(model, loader):
    model.eval()
    tp = fp = fn = tn = 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            preds = (torch.sigmoid(model(X)) > 0.5).float()
            valid = (y != 2.0)
            p_v, y_v = preds[valid], y[valid]
            tp += ((p_v == 1) & (y_v == 1)).sum().item()
            fp += ((p_v == 1) & (y_v == 0)).sum().item()
            fn += ((p_v == 0) & (y_v == 1)).sum().item()
            tn += ((p_v == 0) & (y_v == 0)).sum().item()
    acc = (tp + tn) / max(tp + tn + fp + fn, 1) * 100.0
    f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
    return acc, f1

def measure_latency_and_vram(model, input_h, input_w, batch_size=32, warmup=30, runs=200):
    model.eval()
    dummy_single = torch.randn(1, 1, input_h, input_w, device=DEVICE)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy_single)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model(dummy_single)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
    lat_ms = ((time.perf_counter() - t0) / runs) * 1000.0

    peak_mb = 0.0
    if DEVICE.type == "cuda":
        model.train()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(DEVICE)
        dummy_batch = torch.randn(batch_size, 1, input_h, input_w, device=DEVICE)
        out = model(dummy_batch)
        loss = out.sum()
        loss.backward()
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)
        model.zero_grad(set_to_none=True)

    return lat_ms, peak_mb

def run_full_ablation(n_max=100, train_samples=150_000, eval_samples=5_000, epochs=5, batch_size=64):
    in_h, in_w = n_max + 1, n_max + 1
    print(f"=================================================================", flush=True)
    print(f"ULP-Net Architectural Ablation ({n_max}x{n_max}) | Device: {DEVICE}", flush=True)
    print(f"=================================================================", flush=True)

    eval_loaders = {
        "Overall": DataLoader(FixedEvalLPDatasetVar(eval_samples, n_max, n_max, in_h, in_w, regime=None), batch_size=128),
        "Dense":   DataLoader(FixedEvalLPDatasetVar(eval_samples // 2, n_max, n_max, in_h, in_w, regime="dense"), batch_size=128),
        "Sparse":  DataLoader(FixedEvalLPDatasetVar(eval_samples // 2, n_max, n_max, in_h, in_w, regime="sparse"), batch_size=128),
        "Extreme": DataLoader(FixedEvalLPDatasetVar(eval_samples // 2, n_max, n_max, in_h, in_w, regime="extreme"), batch_size=128),
        "Oblique": DataLoader(FixedEvalLPDatasetVar(eval_samples // 2, n_max, n_max, in_h, in_w, regime="oblique"), batch_size=128),
    }

    experiments = [
        ("Depth-1: 1x ConvBlock + ColPool",  dict(num_blocks=1, head_type="colpool")),
        ("Depth-2: 2x ConvBlocks + ColPool (Proposed)", dict(num_blocks=2, head_type="colpool")),
        ("Depth-3: 3x ConvBlocks + ColPool", dict(num_blocks=3, head_type="colpool")),
        ("Depth-4: 4x ConvBlocks + ColPool", dict(num_blocks=4, head_type="colpool")),
        ("Head-A: 2x ConvBlocks + Flatten FC (No ColPool)", dict(num_blocks=2, head_type="fc_flat")),
        ("Head-B: 2x ConvBlocks + GAP FC (No ColPool)",     dict(num_blocks=2, head_type="fc_gap")),
    ]

    for exp_name, cfg in experiments:
        model = ULPNetAblation(in_h, in_w, k=32, num_outputs=n_max, **cfg).to(DEVICE)
        params = sum(p.numel() for p in model.parameters())
        print(f"\n>>> {exp_name} | Params: {params:,}", flush=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        for epoch in range(1, epochs + 1):
            model.train()
            train_ds = StreamingLPDataset(train_samples, n_max, n_max, in_h, in_w)
            train_loader = DataLoader(train_ds, batch_size=batch_size, num_workers=4)
            total_loss = 0.0
            steps = 0
            for X, y in train_loader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                optimizer.zero_grad()
                loss = masked_bce_loss(model(X), y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                steps += 1
            scheduler.step()
            print(f"  Epoch {epoch}/{epochs} | Loss: {total_loss / max(steps, 1):.4f}", flush=True)

        lat_ms, peak_mb = measure_latency_and_vram(model, in_h, in_w, batch_size=32)
        print(f"  [Efficiency] Latency: {lat_ms:.3f} ms | Peak Train VRAM (B=32): {peak_mb:.1f} MB", flush=True)
        for reg_name, loader in eval_loaders.items():
            acc, f1 = evaluate_model(model, loader)
            print(f"  [{reg_name:7s}] Acc: {acc:6.2f}% | Unb-F1: {f1:.4f}", flush=True)

if __name__ == "__main__":
    run_full_ablation(n_max=100, train_samples=150_000, eval_samples=5_000, epochs=5, batch_size=64)
