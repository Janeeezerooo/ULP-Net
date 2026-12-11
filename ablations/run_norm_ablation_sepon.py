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
STEPS = 1600          # 1600 * 64 = 102,400 instances
EVAL_SAMPLES = 1500

print(f"🚀 Preprocessing Normalization Ablation on {DEVICE} (Scale {M_MAX}x{N_MAX})", flush=True)

def generate_raw_lp(force_regime=None):
    m = random.randint(15, M_MAX)
    n = random.randint(15, N_MAX)
    regime = force_regime if force_regime else random.choices(
        ["dense", "sparse", "extreme", "oblique"], weights=[0.25, 0.30, 0.25, 0.20]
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
        if regime == "oblique" and k >= 2:
            for idx in range(0, len(unb_cols) - 1, 2):
                j1, j2 = unb_cols[idx], unb_cols[idx + 1]
                col1 = np.random.uniform(-4.0, 3.0, size=(m,)).astype(np.float32)
                col2 = -col1 - np.random.uniform(0.1, 1.5, size=(m,)).astype(np.float32)
                A[:, j1], A[:, j2] = col1, col2
                c[j1], c[j2] = random.uniform(1.0, 5.0), random.uniform(1.0, 5.0)
                y[j1] = y[j2] = 1.0
        else:
            for j in unb_cols:
                A[:, j] = -np.abs(A[:, j])
                if regime == "sparse":
                    A[:, j] *= (np.random.rand(m) < 0.25).astype(np.float32)
                c[j] = random.uniform(0.5, 5.0)
                y[j] = 1.0

    bounded_cols = [j for j in range(n) if y[j] == 0.0]
    for hn_col in random.sample(bounded_cols, min(2, len(bounded_cols))):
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

def format_tensor(A, b, c, y, norm_mode="scale_norm", ds_mean=0.0, ds_sd=1.0):
    m, n = A.shape
    X_pad = np.zeros((1, H, W), dtype=np.float32)
    if norm_mode == "scale_norm":
        r_norm = np.maximum(np.maximum(np.max(np.abs(A), axis=1), np.abs(b)), 1e-8)
        X_pad[0, 0, 1:n+1] = c / max(float(np.max(np.abs(c))), 1e-8)
        X_pad[0, 1:m+1, 0] = b / r_norm
        X_pad[0, 1:m+1, 1:n+1] = A / r_norm[:, None]
    elif norm_mode == "zscore":
        X_pad[0, 0, 1:n+1] = (c - ds_mean) / ds_sd
        X_pad[0, 1:m+1, 0] = (b - ds_mean) / ds_sd
        X_pad[0, 1:m+1, 1:n+1] = (A - ds_mean) / ds_sd
    else:  # raw
        X_pad[0, 0, 1:n+1] = c
        X_pad[0, 1:m+1, 0] = b
        X_pad[0, 1:m+1, 1:n+1] = A

    y_pad = np.full((N_MAX,), 2.0, dtype=np.float32)
    y_pad[:n] = y
    return X_pad, y_pad

# Estimate Dataset Mean & SD from 5,000 training samples for Z-score baseline
print("📊 Computing dataset-level Mean & SD for Z-score baseline...", flush=True)
calib_vals = []
for _ in range(5000):
    A, b, c, _ = generate_raw_lp()
    calib_vals.append(np.concatenate([A.ravel(), b.ravel(), c.ravel()]))
all_calib = np.concatenate(calib_vals)
DS_MEAN = float(np.mean(all_calib))
DS_SD = float(np.std(all_calib)) + 1e-8
print(f"   Dataset Calibration Stats -> Mean = {DS_MEAN:.4f}, SD = {DS_SD:.4f}", flush=True)

class NormStreamDataset(IterableDataset):
    def __init__(self, norm_mode):
        self.norm_mode = norm_mode

    def __iter__(self):
        while True:
            A, b, c, y = generate_raw_lp()
            yield format_tensor(A, b, c, y, self.norm_mode, DS_MEAN, DS_SD)

class ULPNetBase(nn.Module):
    def __init__(self, k=32):
        super().__init__()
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
        self.pool = nn.AdaptiveAvgPool2d((1, W))
        self.decoder = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 1, kernel_size=1)
        )

    def forward(self, x):
        f_row = self.row_conv(x).expand(-1, -1, H, W)
        f_col = self.col_conv(x).expand(-1, -1, H, W)
        feat = self.conv_blocks(torch.cat([f_row, f_col], dim=1))
        return self.decoder(self.pool(feat))[:, 0, 0, 1:N_MAX+1]

raw_eval_all = [generate_raw_lp() for _ in range(EVAL_SAMPLES)]
raw_eval_sparse = [generate_raw_lp("sparse") for _ in range(500)]
raw_eval_extreme = [generate_raw_lp("extreme") for _ in range(500)]
raw_eval_oblique = [generate_raw_lp("oblique") for _ in range(500)]

def eval_f1(model, raw_list, norm_mode):
    model.eval()
    tp = fp = fn = 0
    with torch.no_grad():
        for i in range(0, len(raw_list), 64):
            batch = [format_tensor(*item, norm_mode, DS_MEAN, DS_SD) for item in raw_list[i:i+64]]
            xb = torch.tensor(np.stack([b[0] for b in batch]), device=DEVICE)
            yb = np.stack([b[1] for b in batch])
            preds = (torch.sigmoid(model(xb)) > 0.5).cpu().numpy()
            mask = (yb != 2.0)
            p_m, y_m = preds[mask], yb[mask]
            tp += int(((p_m == 1) & (y_m == 1)).sum())
            fp += int(((p_m == 1) & (y_m == 0)).sum())
            fn += int(((p_m == 0) & (y_m == 1)).sum())
    return (2 * tp) / max(2 * tp + fp + fn, 1)

modes = [
    ("1_Raw_Unnormalized", "raw"),
    ("2_ZScore_Dataset_Mean_SD", "zscore"),
    ("3_ULPNet_RowObj_ScaleNorm", "scale_norm"),
]

results = []
for label, mode in modes:
    print(f"\n▶️ Training {label} ...", flush=True)
    model = ULPNetBase().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    it = iter(DataLoader(NormStreamDataset(mode), batch_size=BATCH_SIZE))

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

    f_all = eval_f1(model, raw_eval_all, mode)
    f_sp  = eval_f1(model, raw_eval_sparse, mode)
    f_ex  = eval_f1(model, raw_eval_extreme, mode)
    f_ob  = eval_f1(model, raw_eval_oblique, mode)
    results.append((label, f_all, f_sp, f_ex, f_ob))
    print(f"   ✅ {label}: Overall={f_all:.4f} | Sparse={f_sp:.4f} | Extreme={f_ex:.4f} | Oblique={f_ob:.4f}", flush=True)

print("\n" + "="*84)
print(f"{'Preprocessing Method':<28} | {'Overall':>8} | {'Sparse':>8} | {'Extreme':>8} | {'Oblique':>8}")
print("="*84)
for r in results:
    print(f"{r[0]:<28} | {r[1]:>8.4f} | {r[2]:>8.4f} | {r[3]:>8.4f} | {r[4]:>8.4f}")
print("="*84)
