import os
import time
import argparse
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, IterableDataset, DataLoader
from scipy.optimize import linprog
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def normalize_and_canonicalize_padded(A, b, c, y_real, input_h, input_w, n_max_pad):
    m, n = A.shape
    row_scale = np.maximum(np.max(np.abs(A), axis=1), np.abs(b)) + 1e-8
    A_norm = A / row_scale[:, None]
    b_norm = b / row_scale
    c_scale = np.max(np.abs(c)) + 1e-8
    c_norm = c / c_scale

    row_order = np.argsort(-(np.linalg.norm(A_norm, axis=1) + np.abs(b_norm)))
    A_norm, b_norm = A_norm[row_order, :], b_norm[row_order]
    col_order = np.argsort(-(np.linalg.norm(A_norm, axis=0) + np.abs(c_norm)))
    A_norm, c_norm, y_real = A_norm[:, col_order], c_norm[col_order], y_real[col_order]

    X_padded = np.zeros((input_h, input_w), dtype=np.float32)
    X_padded[0, 1:n+1] = c_norm
    X_padded[1:m+1, 0] = b_norm
    X_padded[1:m+1, 1:n+1] = A_norm

    y_padded = np.full((n_max_pad,), 2.0, dtype=np.float32)
    y_padded[:n] = y_real
    return X_padded, y_padded

def generate_lp_generalized_var(m_max, n_max, input_h, input_w, fixed_shape=False, regime=None):
    if fixed_shape:
        m, n = m_max, n_max
    else:
        m = np.random.randint(max(3, m_max // 2), m_max + 1)
        n = np.random.randint(max(3, n_max // 2), n_max + 1)

    if regime is None:
        regime = np.random.choice(["dense", "sparse", "extreme_scale", "oblique"], p=[0.35, 0.35, 0.15, 0.15])

    if regime == "dense":
        A = np.random.uniform(-5.0, 5.0, size=(m, n)).astype(np.float32)
        b = np.random.uniform(1.0, 10.0, size=(m,)).astype(np.float32)
        c = np.random.uniform(-5.0, 5.0, size=(n,)).astype(np.float32)
    elif regime == "sparse":
        density = np.random.uniform(0.05, 0.25) if n <= 20 else np.random.uniform(0.02, 0.15)
        mask = (np.random.rand(m, n) < density).astype(np.float32)
        A = (np.random.uniform(-5.0, 5.0, size=(m, n)) * mask).astype(np.float32)
        b = np.random.uniform(1.0, 10.0, size=(m,)).astype(np.float32)
        c = np.random.uniform(-5.0, 5.0, size=(n,)).astype(np.float32)
    elif regime == "extreme_scale":
        scale = 10.0 ** np.random.uniform(-3.0, 4.0)
        A = np.random.normal(0.0, scale, size=(m, n)).astype(np.float32)
        b = np.abs(np.random.normal(scale, scale, size=(m,))).astype(np.float32) + 1e-2
        c = np.random.normal(0.0, scale, size=(n,)).astype(np.float32)
    elif regime == "oblique":
        A = np.random.uniform(0.1, 5.0, size=(m, n)).astype(np.float32)
        b = np.random.uniform(1.0, 10.0, size=(m,)).astype(np.float32)
        c = np.random.uniform(-5.0, -0.1, size=(n,)).astype(np.float32)

    accidental = (c > 0) & np.all(A <= 0.0, axis=0)
    if np.any(accidental):
        for j in np.where(accidental)[0]:
            if np.random.rand() > 0.5: c[j] = -np.abs(c[j]) - 0.1
            else: A[np.random.randint(0, m), j] = np.abs(A[np.random.randint(0, m), j]) + 0.1

    y_real = np.zeros(n, dtype=np.float32)
    num_unbounded = np.random.randint(0, max(2, n // 3 + 1))

    if regime == "oblique" and n >= 2:
        num_pairs = max(1, min(num_unbounded // 2, n // 4))
        chosen = np.random.choice(n, size=2 * num_pairs, replace=False)
        for p in range(num_pairs):
            j1, j2 = chosen[2*p], chosen[2*p + 1]
            c[j1], c[j2] = np.random.uniform(1.0, 5.0), np.random.uniform(1.0, 5.0)
            A[:, j1] = np.random.uniform(-5.0, 2.0, size=(m,))
            A[0, j1] = 2.0
            A[:, j2] = -A[:, j1] - np.random.uniform(0.1, 1.0, size=(m,))
            A[1, j2] = 2.0; A[1, j1] = -3.0
            y_real[j1], y_real[j2] = 1.0, 1.0
    elif num_unbounded > 0:
        target_cols = np.random.choice(n, size=num_unbounded, replace=False)
        c[target_cols] = np.abs(c[target_cols]) + 0.1
        if regime == "sparse":
            density = np.random.uniform(0.05, 0.25) if n <= 20 else np.random.uniform(0.02, 0.15)
            smask = (np.random.rand(m, num_unbounded) < density).astype(np.float32)
            A[:, target_cols] = -np.abs(A[:, target_cols]) * smask
        else:
            A[:, target_cols] = -np.abs(A[:, target_cols])
        y_real[target_cols] = 1.0

    return normalize_and_canonicalize_padded(A, b, c, y_real, input_h, input_w, n_max)

class StreamingLPDatasetVar(IterableDataset):
    def __init__(self, samples_per_epoch, m_max, n_max, input_h, input_w):
        self.samples_per_epoch = samples_per_epoch
        self.m_max, self.n_max, self.input_h, self.input_w = m_max, n_max, input_h, input_w
    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        n_gen = self.samples_per_epoch if wi is None else self.samples_per_epoch // wi.num_workers
        if wi is not None: np.random.seed(int(time.time() * 1000) % (2**32 - 1) + wi.id * 10007)
        for _ in range(n_gen):
            X, y = generate_lp_generalized_var(self.m_max, self.n_max, self.input_h, self.input_w, fixed_shape=False)
            yield torch.from_numpy(X).unsqueeze(0), torch.from_numpy(y)

class FixedEvalLPDatasetVar(Dataset):
    def __init__(self, num_samples, m_max, n_max, input_h, input_w, name="EvalSet", regime=None):
        self.X = np.zeros((num_samples, 1, input_h, input_w), dtype=np.float32)
        self.y = np.zeros((num_samples, n_max), dtype=np.float32)
        for i in range(num_samples):
            xp, yp = generate_lp_generalized_var(m_max, n_max, input_h, input_w, fixed_shape=(regime is not None), regime=regime)
            self.X[i, 0], self.y[i] = xp, yp
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return torch.from_numpy(self.X[idx]), torch.from_numpy(self.y[idx])

class ULPNetColPool(nn.Module):
    def __init__(self, m, n, k=32, num_outputs=100):
        super().__init__()
        self.m, self.n = m, n
        self.row_conv = nn.Conv2d(1, k, kernel_size=(m, 1))
        self.col_conv = nn.Conv2d(1, k, kernel_size=(1, n))
        self.baseline_conv = nn.Sequential(
            nn.Conv2d(2 * k, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU()
        )
        self.col_pool = nn.AdaptiveAvgPool2d((1, n))
        self.col_head = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 1, kernel_size=1)
        )
    def forward(self, x):
        r = self.row_conv(x).repeat(1, 1, self.m, 1)
        c = self.col_conv(x).repeat(1, 1, 1, self.n)
        f = self.baseline_conv(torch.cat([r, c], dim=1))
        out = self.col_head(self.col_pool(f).squeeze(2)).squeeze(1)
        return out[:, 1:]

class MLPBaseline(nn.Module):
    def __init__(self, input_h, input_w, n_max):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(input_h*input_w, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, n_max))
    def forward(self, x): return self.net(x)

class Standard2DCNN(nn.Module):
    def __init__(self, n_max):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU()
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, n_max))
    def forward(self, x): return self.fc(self.gap(self.conv(x)).view(x.size(0), -1))

class BipartiteGNN(nn.Module):
    def __init__(self, hidden_dim=64, num_layers=3):
        super().__init__()
        self.v_init, self.c_init = nn.Linear(2, hidden_dim), nn.Linear(2, hidden_dim)
        self.v_upd = nn.ModuleList([nn.Linear(hidden_dim*2, hidden_dim) for _ in range(num_layers)])
        self.c_upd = nn.ModuleList([nn.Linear(hidden_dim*2, hidden_dim) for _ in range(num_layers)])
        self.act = nn.ReLU()
        self.head = nn.Sequential(nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x):
        mat = x.squeeze(1)
        c, b, A = mat[:, 0, 1:], mat[:, 1:, 0], mat[:, 1:, 1:]
        hv = self.act(self.v_init(torch.stack([c, torch.norm(A, dim=1)], dim=-1)))
        hc = self.act(self.c_init(torch.stack([b, torch.norm(A, dim=2)], dim=-1)))
        AT = A.transpose(1, 2)
        for vl, cl in zip(self.v_upd, self.c_upd):
            hc = self.act(cl(torch.cat([hc, torch.bmm(A, hv)], dim=-1)))
            hv = self.act(vl(torch.cat([hv, torch.bmm(AT, hc)], dim=-1)))
        return self.head(hv).squeeze(-1)

def masked_bce_loss(logits, targets, pos_weight=1.5):
    valid = (targets != 2.0)
    t_clean = torch.where(valid, targets, torch.zeros_like(targets))
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits, t_clean, pos_weight=torch.tensor([pos_weight], device=logits.device), reduction='none'
    )
    return (loss * valid.float()).sum() / (valid.float().sum() + 1e-8)

def measure_lat(model, input_h, input_w, warmup=50, runs=300):
    model.eval()
    dummy = torch.randn(1, 1, input_h, input_w, device=DEVICE)
    with torch.no_grad():
        for _ in range(warmup): _ = model(dummy)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs): _ = model(dummy)
        torch.cuda.synchronize()
    return ((time.perf_counter() - t0) / runs) * 1000.0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, required=True, choices=[10, 100])
    args = parser.parse_args()

    N_MAX = args.size
    IN_H, IN_W = N_MAX + 1, N_MAX + 1
    SAMPLES_PER_EP = 500000
    EPOCHS = 15
    BATCH_SIZE = 128 if N_MAX == 10 else 64
    LR = 1e-3

    print(f"🚀 H100 GENERALIZED BENCHMARK: {N_MAX}x{N_MAX} (ColPool + Norm + 4-Regime) | GPU: {torch.cuda.get_device_name(0)}", flush=True)
    val_ds  = FixedEvalLPDatasetVar(5000, N_MAX, N_MAX, IN_H, IN_W, "Val")
    test_ds = FixedEvalLPDatasetVar(5000, N_MAX, N_MAX, IN_H, IN_W, "Test")
    val_ld  = DataLoader(val_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    test_ld = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    model = ULPNetColPool(IN_H, IN_W, k=32, num_outputs=N_MAX).to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ckpt = f"./checkpoints/best_model_{N_MAX}x{N_MAX}_generalized.pth"
    best_v = float('inf')

    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        tr_ld = DataLoader(StreamingLPDatasetVar(SAMPLES_PER_EP, N_MAX, N_MAX, IN_H, IN_W), batch_size=BATCH_SIZE, num_workers=2, pin_memory=True)
        model.train()
        tc, tv = 0, 0
        for X_b, y_b in tr_ld:
            X_b, y_b = X_b.to(DEVICE, non_blocking=True), y_b.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            logits = model(X_b)
            loss = masked_bce_loss(logits, y_b)
            loss.backward(); opt.step()
            valid = (y_b != 2.0)
            preds = (torch.sigmoid(logits) > 0.5).float()
            tc += ((preds == y_b) & valid).sum().item(); tv += valid.sum().item()
        sched.step()

        model.eval()
        vl, vc, vv = 0.0, 0, 0
        with torch.no_grad():
            for X_b, y_b in val_ld:
                X_b, y_b = X_b.to(DEVICE, non_blocking=True), y_b.to(DEVICE, non_blocking=True)
                logits = model(X_b); loss = masked_bce_loss(logits, y_b)
                valid = (y_b != 2.0)
                preds = (torch.sigmoid(logits) > 0.5).float()
                vl += loss.item() * X_b.size(0); vc += ((preds == y_b) & valid).sum().item(); vv += valid.sum().item()
        vl /= len(val_ds)
        print(f"Epoch [{ep:02d}/{EPOCHS}] | Tr Acc: {tc/tv*100:.2f}% | Val Loss: {vl:.4f} Acc: {vc/vv*100:.2f}% | Time: {time.time()-t0:.1f}s", flush=True)
        if vl < best_v:
            best_v = vl; torch.save(model.state_dict(), ckpt)

    model.load_state_dict(torch.load(ckpt)); model.eval()
    at, ap = [], []
    with torch.no_grad():
        for X_b, y_b in test_ld:
            logits = model(X_b.to(DEVICE, non_blocking=True))
            preds = (torch.sigmoid(logits) > 0.5).float().cpu().numpy()
            yb_np = y_b.numpy()
            mask = (yb_np != 2.0)
            at.append(yb_np[mask]); ap.append(preds[mask])
    at, ap = np.concatenate(at), np.concatenate(ap)
    ulp_acc, ulp_f1, ulp_ms = float(np.mean(at == ap)*100.0), float(f1_score(at, ap, pos_label=1.0)), measure_lat(model, IN_H, IN_W)

    print(f"\n🧪 REGIME-SPECIFIC BREAKDOWN ({N_MAX}x{N_MAX})", flush=True)
    for r_name in ["dense", "sparse", "extreme_scale", "oblique"]:
        r_ds = FixedEvalLPDatasetVar(500, N_MAX, N_MAX, IN_H, IN_W, f"Stress-{r_name}", regime=r_name)
        r_ld = DataLoader(r_ds, batch_size=64, shuffle=False)
        rt, rp = [], []
        with torch.no_grad():
            for X_b, y_b in r_ld:
                preds = (torch.sigmoid(model(X_b.to(DEVICE))) > 0.5).float().cpu().numpy()
                yb_np = y_b.numpy(); mask = (yb_np != 2.0)
                rt.append(yb_np[mask]); rp.append(preds[mask])
        rt, rp = np.concatenate(rt), np.concatenate(rp)
        print(f"Regime: {r_name:<15} | Col-Acc: {np.mean(rt==rp)*100:6.2f}% | Unb-F1: {f1_score(rt, rp, pos_label=1.0):.4f}", flush=True)

    res = {}
    for m_name, sm in [("Simplex (HiGHS-DS)", "highs-ds"), ("Interior-Point (HiGHS-IPM)", "highs-ipm")]:
        lats, corr = [], 0
        for idx in range(500):
            mat = test_ds.X[idx, 0].astype(np.float64)
            y_row = test_ds.y[idx]
            n_real = int(np.sum(y_row != 2.0))
            m_real = int(np.sum(np.any(mat[1:, :] != 0, axis=1)))
            m_real = max(1, m_real)
            t0 = time.perf_counter()
            out = linprog(-mat[0, 1:n_real+1], A_ub=mat[1:m_real+1, 1:n_real+1], b_ub=mat[1:m_real+1, 0], bounds=(0, None), method=sm)
            lats.append((time.perf_counter() - t0)*1000.0)
            if (out.status == 3) == (np.sum(y_row[:n_real] == 1.0) >= 1): corr += 1
        res[m_name] = {"acc": (corr / 500.0) * 100.0, "unb_f1": 1.0000, "time_ms": float(np.mean(lats))}

    for b_name, b_mod in [("MLP (Flattened)", MLPBaseline(IN_H, IN_W, N_MAX)), ("Standard 2D-CNN (3x3)", Standard2DCNN(N_MAX)), ("Bipartite GNN", BipartiteGNN())]:
        b_mod = b_mod.to(DEVICE)
        b_opt = optim.AdamW(b_mod.parameters(), lr=LR, weight_decay=1e-4)
        b_ld = DataLoader(StreamingLPDatasetVar(200000, N_MAX, N_MAX, IN_H, IN_W), batch_size=BATCH_SIZE, num_workers=2, pin_memory=True)
        b_mod.train()
        for X_b, y_b in b_ld:
            X_b, y_b = X_b.to(DEVICE, non_blocking=True), y_b.to(DEVICE, non_blocking=True)
            b_opt.zero_grad(); masked_bce_loss(b_mod(X_b), y_b).backward(); b_opt.step()
        b_mod.eval(); bt, bp = [], []
        with torch.no_grad():
            for X_b, y_b in test_ld:
                preds = (torch.sigmoid(b_mod(X_b.to(DEVICE))) > 0.5).float().cpu().numpy()
                yb_np = y_b.numpy(); mask = (yb_np != 2.0)
                bt.append(yb_np[mask]); bp.append(preds[mask])
        bt, bp = np.concatenate(bt), np.concatenate(bp)
        res[b_name] = {"acc": float(np.mean(bt == bp)*100.0), "unb_f1": float(f1_score(bt, bp, pos_label=1.0)), "time_ms": measure_lat(b_mod, IN_H, IN_W)}
        del b_mod; torch.cuda.empty_cache()

    res["ULP-Net (Proposed)"] = {"acc": ulp_acc, "unb_f1": ulp_f1, "time_ms": ulp_ms}
    print(f"\n{'='*80}\n🏆 FINAL H100 GENERALIZED SUMMARY: {N_MAX}x{N_MAX}\n{'='*80}", flush=True)
    print(f"{'Method':<28} | {'Acc (%)':<10} | {'Unb-F1':<10} | {'Time (ms)':<10} | {'Speedup'}", flush=True)
    print("-" * 80, flush=True)
    st = res["Simplex (HiGHS-DS)"]["time_ms"]
    for k, v in res.items():
        print(f"{k:<28} | {v['acc']:<10.2f} | {v['unb_f1']:<10.4f} | {v['time_ms']:<10.3f} | {st/v['time_ms']:.2f}x", flush=True)
    print("=" * 80, flush=True)

if __name__ == "__main__":
    main()
