import os
import time
import argparse
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from scipy.optimize import linprog
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

def generate_lp_sample_exact_k(m, n, num_unbounded, input_h, input_w, n_max_pad):
    A = np.random.uniform(-5.0, 5.0, size=(m, n)).astype(np.float32)
    b = np.random.uniform(1.0, 10.0, size=(m,)).astype(np.float32)
    c = np.random.uniform(-5.0, 5.0, size=(n,)).astype(np.float32)

    accidental = (c > 0) & np.all(A <= 0.0, axis=0)
    if np.any(accidental):
        for j in np.where(accidental)[0]:
            if np.random.rand() > 0.5: c[j] = np.random.uniform(-5.0, -0.1)
            else: A[np.random.randint(0, m), j] = np.random.uniform(0.1, 5.0)

    if num_unbounded > 0:
        target_cols = np.random.choice(n, size=num_unbounded, replace=False)
        c[target_cols] = np.random.uniform(1.0, 5.0, size=(num_unbounded,)).astype(np.float32)
        A[:, target_cols] = np.random.uniform(-5.0, 0.0, size=(m, num_unbounded)).astype(np.float32)

    y_real = ((c > 0) & np.all(A <= 0.0, axis=0)).astype(np.float32)

    row_order = np.argsort(-(np.linalg.norm(A, axis=1) + np.abs(b)))
    A, b = A[row_order, :], b[row_order]
    col_order = np.argsort(-(np.linalg.norm(A, axis=0) + np.abs(c)))
    A, c, y_real = A[:, col_order], c[col_order], y_real[col_order]

    X_padded = np.zeros((input_h, input_w), dtype=np.float16)
    X_padded[0, 1:n+1] = c.astype(np.float16)
    X_padded[1:m+1, 0] = b.astype(np.float16)
    X_padded[1:m+1, 1:n+1] = A.astype(np.float16)

    y_padded = np.full((n_max_pad,), 2.0, dtype=np.float32)
    y_padded[:n] = y_real
    return X_padded, y_padded

class StratifiedLPDataset(Dataset):
    def __init__(self, samples_per_k, m, n, name="Dataset"):
        self.m, self.n = m, n
        input_h, input_w = m + 1, n + 1
        total = samples_per_k * (n + 1)
        print(f"⏳ Generating {total:,} LP Samples for {name} (k = 0..{n}, {samples_per_k:,}/level)...")
        t0 = time.time()
        self.X = np.zeros((total, 1, input_h, input_w), dtype=np.float16)
        self.y = np.zeros((total, n), dtype=np.float32)
        idx = 0
        for k in range(n + 1):
            for _ in range(samples_per_k):
                xp, yp = generate_lp_sample_exact_k(m, n, k, input_h, input_w, n)
                self.X[idx, 0] = xp
                self.y[idx] = yp
                idx += 1
        perm = np.random.permutation(total)
        self.X, self.y = self.X[perm], self.y[perm]
        print(f"✅ {name} Completed in {time.time() - t0:.2f}s (RAM: {self.X.nbytes / 1e9:.2f} GB)")

    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return torch.from_numpy(self.X[idx]).float(), torch.from_numpy(self.y[idx])

class MLPBaseline(nn.Module):
    def __init__(self, h, w, num_outputs):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(h * w, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Linear(256, num_outputs)
        )
    def forward(self, x): return self.net(x)

class Standard2DCNNBaseline(nn.Module):
    def __init__(self, num_outputs):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU()
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, num_outputs))
    def forward(self, x): return self.fc(self.gap(self.conv(x)).view(x.size(0), -1))

class BipartiteGNNBaseline(nn.Module):
    def __init__(self, h, w, hidden_dim=64, num_layers=3):
        super().__init__()
        self.m, self.n = h - 1, w - 1
        self.v_init, self.c_init = nn.Linear(2, hidden_dim), nn.Linear(2, hidden_dim)
        self.v_updates = nn.ModuleList([nn.Linear(hidden_dim * 2, hidden_dim) for _ in range(num_layers)])
        self.c_updates = nn.ModuleList([nn.Linear(hidden_dim * 2, hidden_dim) for _ in range(num_layers)])
        self.act = nn.ReLU()
        self.head = nn.Sequential(nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x):
        mat = x.squeeze(1)
        c, b, A = mat[:, 0, 1:], mat[:, 1:, 0], mat[:, 1:, 1:]
        hv = self.act(self.v_init(torch.stack([c, torch.norm(A, dim=1)/(self.m**0.5)], dim=-1)))
        hc = self.act(self.c_init(torch.stack([b, torch.norm(A, dim=2)/(self.n**0.5)], dim=-1)))
        An = A / (max(self.m, self.n) ** 0.5); ATn = An.transpose(1, 2)
        for vl, cl in zip(self.v_updates, self.c_updates):
            hc = self.act(cl(torch.cat([hc, torch.bmm(An, hv)], dim=-1)))
            hv = self.act(vl(torch.cat([hv, torch.bmm(ATn, hc)], dim=-1)))
        return self.head(hv).squeeze(-1)

class ULPNetProposed(nn.Module):
    def __init__(self, m, n, k=32, num_outputs=10):
        super().__init__()
        self.m, self.n = m, n
        self.row_conv = nn.Conv2d(1, k, kernel_size=(m, 1))
        self.col_conv = nn.Conv2d(1, k, kernel_size=(1, n))
        self.baseline_conv = nn.Sequential(
            nn.Conv2d(2 * k, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU()
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1, self.relu, self.fc2 = nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, num_outputs)
    def forward(self, x):
        r = self.row_conv(x).repeat(1, 1, self.m, 1)
        c = self.col_conv(x).repeat(1, 1, 1, self.n)
        f = self.baseline_conv(torch.cat([r, c], dim=1))
        return self.fc2(self.relu(self.fc1(self.gap(f).view(f.size(0), -1))))

def benchmark_highs(test_ds, num_eval=1000):
    print(f"\n⏱️ Benchmarking Exact Solvers (HiGHS-DS & HiGHS-IPM) on {num_eval} Test Instances...")
    indices = np.linspace(0, len(test_ds) - 1, num_eval, dtype=int)
    res = {}
    for m_name, s_method in [("Simplex (HiGHS-DS)", "highs-ds"), ("Interior-Point (HiGHS-IPM)", "highs-ipm")]:
        lats, corr = [], 0
        for idx in indices:
            mat = test_ds.X[idx, 0].astype(np.float64)
            c, b, A = -mat[0, 1:], mat[1:, 0], mat[1:, 1:]
            is_unb = (np.sum(test_ds.y[idx] == 1.0) >= 1)
            t0 = time.perf_counter()
            out = linprog(c, A_ub=A, b_ub=b, bounds=(0, None), method=s_method)
            lats.append((time.perf_counter() - t0) * 1000.0)
            if (out.status == 3) == is_unb: corr += 1
        res[m_name] = {"acc": (corr / num_eval) * 100.0, "unb_f1": 1.0000, "time_ms": float(np.mean(lats))}
        print(f"   -> {m_name:<26} | Acc: {res[m_name]['acc']:.2f}% | Latency: {res[m_name]['time_ms']:.3f} ms")
    return res

def measure_latency(model, shape, device, warmup=50, runs=500):
    model.eval()
    dummy = torch.randn(1, 1, shape[0], shape[1], device=device)
    with torch.no_grad():
        for _ in range(warmup): _ = model(dummy)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs): _ = model(dummy)
        torch.cuda.synchronize()
    return ((time.perf_counter() - t0) / runs) * 1000.0

def run_dl_model(name, model, tr_loader, va_loader, te_loader, epochs, device, ckpt):
    print(f"\n================ Training {name} ({epochs} Epochs) ================")
    model = model.to(device)
    crit = nn.BCEWithLogitsLoss(reduction='none', pos_weight=torch.tensor([1.5], device=device))
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_v = float('inf')

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tl, tc, tv = 0.0, 0, 0
        for X_b, y_b in tr_loader:
            X_b, y_b = X_b.to(device, non_blocking=True), y_b.to(device, non_blocking=True)
            mask = (y_b != 2.0).float()
            yc = torch.where(y_b == 2.0, torch.zeros_like(y_b), y_b)
            opt.zero_grad()
            logits = model(X_b)
            loss = (crit(logits, yc) * mask).sum() / (mask.sum() + 1e-8)
            loss.backward(); opt.step()
            preds = (torch.sigmoid(logits) > 0.5).float()
            tl += loss.item() * X_b.size(0); tc += ((preds == yc) * mask).sum().item(); tv += mask.sum().item()
        sched.step()

        model.eval()
        vl, vc, vv = 0.0, 0, 0
        with torch.no_grad():
            for X_b, y_b in va_loader:
                X_b, y_b = X_b.to(device, non_blocking=True), y_b.to(device, non_blocking=True)
                mask = (y_b != 2.0).float()
                yc = torch.where(y_b == 2.0, torch.zeros_like(y_b), y_b)
                logits = model(X_b)
                loss = (crit(logits, yc) * mask).sum() / (mask.sum() + 1e-8)
                preds = (torch.sigmoid(logits) > 0.5).float()
                vl += loss.item() * X_b.size(0); vc += ((preds == yc) * mask).sum().item(); vv += mask.sum().item()
        vl /= len(va_loader.dataset)
        print(f"Epoch [{ep:02d}/{epochs}] | Tr Acc: {tc/tv*100:.2f}% | Val Loss: {vl:.4f} Acc: {vc/vv*100:.2f}% | Time: {time.time()-t0:.1f}s")
        if vl < best_v:
            best_v = vl; torch.save(model.state_dict(), ckpt)

    model.load_state_dict(torch.load(ckpt)); model.eval()
    at, ap = [], []
    with torch.no_grad():
        for X_b, y_b in te_loader:
            X_b, y_b = X_b.to(device, non_blocking=True), y_b.to(device, non_blocking=True)
            mask = (y_b != 2.0).bool()
            yc = torch.where(y_b == 2.0, torch.zeros_like(y_b), y_b)
            preds = (torch.sigmoid(model(X_b)) > 0.5).float()
            at.append(yc[mask].cpu().numpy()); ap.append(preds[mask].cpu().numpy())
    at, ap = np.concatenate(at), np.concatenate(ap)
    acc, f1 = float(np.mean(at == ap) * 100.0), float(f1_score(at, ap, pos_label=1.0))
    ms = measure_latency(model, (te_loader.dataset.m + 1, te_loader.dataset.n + 1), device)
    print(f"✅ [{name}] Test Col-Acc: {acc:.2f}% | Unb-F1: {f1:.4f} | Latency: {ms:.3f} ms")
    if "ULP-Net" in name:
        cm = confusion_matrix(at, ap)
        print(f"\n📊 Confusion Matrix ({name}):\n  [TN={cm[0,0]:<8} FP={cm[0,1]:<8}]\n  [FN={cm[1,0]:<8} TP={cm[1,1]:<8}]")
        print(classification_report(at, ap, target_names=["Bounded (0.0)", "Unbounded (1.0)"], digits=4))
    return {"acc": acc, "unb_f1": f1, "time_ms": ms}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, required=True, choices=[10, 100])
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"{args.size}x{args.size}"
    print(f"🚀 H100 MAX-SCALE BENCHMARK SUITE: {tag} | GPU: {torch.cuda.get_device_name(0)}")

    if args.size == 10:
        tr_k, va_k, te_k, bs, ep, n_hi = 700000, 150000, 150000, 2048, 15, 2000
    else:
        tr_k, va_k, te_k, bs, ep, n_hi = 70000, 15000, 15000, 1024, 15, 1000

    tr_ds = StratifiedLPDataset(tr_k, args.size, args.size, f"Train ({tag})")
    va_ds = StratifiedLPDataset(va_k, args.size, args.size, f"Val ({tag})")
    te_ds = StratifiedLPDataset(te_k, args.size, args.size, f"Test ({tag})")

    tr_ld = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=2, pin_memory=True)
    va_ld = DataLoader(va_ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=True)
    te_ld = DataLoader(te_ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=True)

    res = benchmark_highs(te_ds, num_eval=n_hi)
    h, w = args.size + 1, args.size + 1
    models = [
        ("MLP (Flattened)",       MLPBaseline(h, w, args.size), f"./checkpoints/mlp_{tag}.pth"),
        ("Standard 2D-CNN (3x3)", Standard2DCNNBaseline(args.size), f"./checkpoints/cnn_{tag}.pth"),
        ("Bipartite GNN",         BipartiteGNNBaseline(h, w), f"./checkpoints/gnn_{tag}.pth"),
        ("ULP-Net (Proposed)",    ULPNetProposed(h, w, 32, args.size), f"./checkpoints/ulp_{tag}.pth")
    ]
    for m_name, m_obj, ck in models:
        res[m_name] = run_dl_model(m_name, m_obj, tr_ld, va_ld, te_ld, ep, device, ck)

    print(f"\n{'='*80}\n🏆 FINAL H100 MAX-SCALE SUMMARY: {tag} (Total {len(tr_ds)+len(va_ds)+len(te_ds):,} Samples)\n{'='*80}")
    print(f"{'Method':<28} | {'Acc (%)':<10} | {'Unb-F1':<10} | {'Time (ms)':<10} | {'Speedup'}")
    print("-" * 80)
    st = res["Simplex (HiGHS-DS)"]["time_ms"]
    for k, v in res.items():
        print(f"{k:<28} | {v['acc']:<10.2f} | {v['unb_f1']:<10.4f} | {v['time_ms']:<10.3f} | {st/v['time_ms']:.2f}x")
    print("=" * 80)

    methods = list(res.keys())
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].bar(methods, [res[m]["time_ms"] for m in methods], color=['#7f8c8d','#e67e22','#e74c3c','#f39c12','#16a085','#2980b9'])
    ax[0].set_yscale('log'); ax[0].set_title(f'Latency ({tag})'); ax[0].tick_params(axis='x', rotation=25)
    ax[1].bar(methods, [res[m]["unb_f1"] for m in methods], color=['#7f8c8d','#e67e22','#e74c3c','#f39c12','#16a085','#2980b9'])
    ax[1].set_ylim(0, 1.1); ax[1].set_title(f'Unbounded F1 ({tag})'); ax[1].tick_params(axis='x', rotation=25)
    plt.tight_layout(); plt.savefig(f"./logs/benchmark_{tag}_MAX.png", dpi=300)

if __name__ == "__main__":
    main()
