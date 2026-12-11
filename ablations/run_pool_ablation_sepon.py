import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
M_MAX, N_MAX = 100, 100
H, W = M_MAX + 1, N_MAX + 1
BATCH_SIZE = 64
STEPS = 1600          # 1600 * 64 = 102,400 instances per variant
EVAL_SAMPLES = 1500

print(f"🚀 Pooling & Aggregation Ablation on {DEVICE} (Scale {M_MAX}x{N_MAX})", flush=True)

def generate_raw_lp(force_regime=None):
    m = random.randint(15, M_MAX)
    n = random.randint(15, N_MAX)
    regime = force_regime if force_regime else random.choices(
        ["dense", "sparse", "extreme", "oblique3"], weights=[0.25, 0.30, 0.20, 0.25]
    )[0]

    k = 0 if random.random() < 0.50 else random.randint(1, max(2, n // 3))

    if regime == "sparse":
        density = random.uniform(0.01, 0.10)
        mask = (np.random.rand(m, n) < density).astype(np.float32)
        A = np.random.uniform(-5.0, 5.0, size=(m, n)).astype(np.float32) * mask
    else:
        A = np.random.uniform(-5.0, 5.0, size=(m, n)).astype(np.float32)

    b = np.random.uniform(1.0, 10.0, size=(m,)).astype(np.float32)
    c = np.random.uniform(-5.0, 1.5, size=(n,)).astype(np.float32)
    y = np.zeros((n,), dtype=np.float32)

    if k > 0:
        unb_cols = random.sample(range(n), k)
        if regime == "oblique3" and k >= 3:
            for idx in range(0, len(unb_cols) - 2, 3):
                j1, j2, j3 = unb_cols[idx], unb_cols[idx + 1], unb_cols[idx + 2]
                col1 = np.random.uniform(-3.0, 4.0, size=(m,)).astype(np.float32)
                col2 = np.random.uniform(-3.0, 4.0, size=(m,)).astype(np.float32)
                col3 = -(col1 + col2) - np.random.uniform(0.05, 1.0, size=(m,)).astype(np.float32)
                A[:, j1], A[:, j2], A[:, j3] = col1, col2, col3
                c[j1], c[j2], c[j3] = random.uniform(1.0, 5.0), random.uniform(1.0, 5.0), random.uniform(1.0, 5.0)
                y[j1] = y[j2] = y[j3] = 1.0
        else:
            for j in unb_cols:
                A[:, j] = -np.abs(A[:, j])
                if regime == "sparse":
                    A[:, j] *= (np.random.rand(m) < 0.25).astype(np.float32)
                c[j] = random.uniform(0.5, 5.0)
                y[j] = 1.0

    bounded_cols = [j for j in range(n) if y[j] == 0.0]
    for hn_col in random.sample(bounded_cols, min(3, len(bounded_cols))):
        A[:, hn_col] = -np.abs(A[:, hn_col])
        for r in random.sample(range(m), min(2, m)):
            A[r, hn_col] = random.uniform(0.3, 2.5)
        c[hn_col] = random.uniform(0.5, 4.0)

    if regime == "extreme":
        row_scales = (10.0 ** np.random.uniform(-3.0, 4.0, size=(m, 1))).astype(np.float32)
        A *= row_scales
        b *= row_scales[:, 0]
        c *= float(10.0 ** random.uniform(-3.0, 4.0))

    return A, b, c, y

def preprocess_lp(A, b, c, y):
    m, n = A.shape
    r_norm = np.maximum(np.maximum(np.max(np.abs(A), axis=1), np.abs(b)), 1e-8)
    A_hat = A / r_norm[:, None]
    b_hat = b / r_norm
    c_hat = c / max(float(np.max(np.abs(c))), 1e-8)
    y_ord = y.copy()

    # Canonical L2-Norm Sorting
    r_idx = np.argsort(-(np.linalg.norm(A_hat, axis=1) + np.abs(b_hat)))
    A_hat, b_hat = A_hat[r_idx, :], b_hat[r_idx]
    c_idx = np.argsort(-(np.linalg.norm(A_hat, axis=0) + np.abs(c_hat)))
    A_hat, c_hat, y_ord = A_hat[:, c_idx], c_hat[c_idx], y_ord[c_idx]

    X_pad = np.zeros((1, H, W), dtype=np.float32)
    X_pad[0, 0, 1:n+1] = c_hat
    X_pad[0, 1:m+1, 0] = b_hat
    X_pad[0, 1:m+1, 1:n+1] = A_hat

    y_pad = np.full((N_MAX,), 2.0, dtype=np.float32)
    y_pad[:n] = y_ord
    return X_pad, y_pad

class LPStreamDataset(IterableDataset):
    def __iter__(self):
        while True:
            yield preprocess_lp(*generate_raw_lp())

class ULPNetPoolVariant(nn.Module):
    def __init__(self, pool_type="col_avg", k=32):
        super().__init__()
        self.pool_type = pool_type
        self.row_conv = nn.Conv2d(1, k, kernel_size=(H, 1))
        self.col_conv = nn.Conv2d(1, k, kernel_size=(1, W))
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(2 * k, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        if pool_type == "global_avg":
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128, 256),
                nn.ReLU(inplace=True),
                nn.Linear(256, N_MAX)
            )
        elif pool_type == "flatten_fc":
            self.pool = nn.Identity()
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * H * W, 256),
                nn.ReLU(inplace=True),
                nn.Linear(256, N_MAX)
            )
        elif pool_type == "strided_max2d":
            self.pool = nn.Sequential(
                nn.MaxPool2d(kernel_size=4, stride=4),
                nn.MaxPool2d(kernel_size=4, stride=4),
            )  # 101x101 -> 25x25 -> 6x6
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * 6 * 6, 256),
                nn.ReLU(inplace=True),
                nn.Linear(256, N_MAX)
            )
        elif pool_type == "col_max":
            self.pool = nn.AdaptiveMaxPool2d((1, W))
            self.head = nn.Sequential(
                nn.Conv2d(128, 256, kernel_size=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 1, kernel_size=1)
            )
        elif pool_type == "col_avg_max":
            self.avg_pool = nn.AdaptiveAvgPool2d((1, W))
            self.max_pool = nn.AdaptiveMaxPool2d((1, W))
            self.head = nn.Sequential(
                nn.Conv2d(256, 256, kernel_size=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 1, kernel_size=1)
            )
        else:  # col_avg (ULP-Net default)
            self.pool = nn.AdaptiveAvgPool2d((1, W))
            self.head = nn.Sequential(
                nn.Conv2d(128, 256, kernel_size=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 1, kernel_size=1)
            )

    def forward(self, x):
        f_row = self.row_conv(x).expand(-1, -1, H, W)
        f_col = self.col_conv(x).expand(-1, -1, H, W)
        feat = self.conv_blocks(torch.cat([f_row, f_col], dim=1))

        if self.pool_type in ("global_avg", "flatten_fc", "strided_max2d"):
            return self.head(self.pool(feat))
        elif self.pool_type == "col_avg_max":
            p = torch.cat([self.avg_pool(feat), self.max_pool(feat)], dim=1)
            return self.head(p)[:, 0, 0, 1:N_MAX+1]
        else:
            return self.head(self.pool(feat))[:, 0, 0, 1:N_MAX+1]

eval_all = [preprocess_lp(*generate_raw_lp()) for _ in range(EVAL_SAMPLES)]
eval_sparse = [preprocess_lp(*generate_raw_lp("sparse")) for _ in range(500)]
eval_extreme = [preprocess_lp(*generate_raw_lp("extreme")) for _ in range(500)]
eval_oblique = [preprocess_lp(*generate_raw_lp("oblique3")) for _ in range(500)]

def eval_f1(model, data_list):
    model.eval()
    tp = fp = fn = 0
    with torch.no_grad():
        for i in range(0, len(data_list), 64):
            batch = data_list[i:i+64]
            xb = torch.tensor(np.stack([b[0] for b in batch]), device=DEVICE)
            yb = np.stack([b[1] for b in batch])
            preds = (torch.sigmoid(model(xb)) > 0.5).cpu().numpy()
            mask = (yb != 2.0)
            p_m, y_m = preds[mask], yb[mask]
            tp += int(((p_m == 1) & (y_m == 1)).sum())
            fp += int(((p_m == 1) & (y_m == 0)).sum())
            fn += int(((p_m == 0) & (y_m == 1)).sum())
    return (2 * tp) / max(2 * tp + fp + fn, 1)

variants = [
    ("1_GlobalAvgPool (1x1 ResNet)", "global_avg"),
    ("2_Flatten_Linear (VGG Style)", "flatten_fc"),
    ("3_Strided_MaxPool2D (4x4x2)", "strided_max2d"),
    ("4_ColMaxPool (1xW Max)", "col_max"),
    ("5_ColAvgPool (1xW Mean-Base)", "col_avg"),
    ("6_ColAvgMaxPool (1xW Dual)", "col_avg_max"),
]

results = []
for label, ptype in variants:
    model = ULPNetPoolVariant(ptype).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n▶️ Training {label} (Params: {n_params:,}) ...", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    it = iter(DataLoader(LPStreamDataset(), batch_size=BATCH_SIZE))

    model.train()
    for _ in range(STEPS):
        xb, yb = next(it)
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        logits = model(xb)
        mask = (yb != 2.0)
        loss = F.binary_cross_entropy_with_logits(
            logits[mask], yb[mask], pos_weight=torch.tensor(1.5, device=DEVICE)
        )
        loss.backward()
        opt.step()
        sched.step()

    f_all = eval_f1(model, eval_all)
    f_sp  = eval_f1(model, eval_sparse)
    f_ex  = eval_f1(model, eval_extreme)
    f_ob  = eval_f1(model, eval_oblique)
    results.append((label, n_params, f_all, f_sp, f_ex, f_ob))
    print(f"   ✅ {label}: Overall={f_all:.4f} | Sparse={f_sp:.4f} | Extreme={f_ex:.4f} | Oblique3={f_ob:.4f}", flush=True)

print("\n" + "="*102)
print(f"{'Pooling / Aggregation Method':<30} | {'Params':>11} | {'Overall':>8} | {'Sparse':>8} | {'Extreme':>8} | {'Oblique-3':>9}")
print("="*102)
for r in results:
    print(f"{r[0]:<30} | {r[1]:>11,} | {r[2]:>8.4f} | {r[3]:>8.4f} | {r[4]:>8.4f} | {r[5]:>9.4f}")
print("="*102)
