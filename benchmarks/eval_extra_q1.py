import time
import numpy as np
import torch
from scipy.optimize import linprog
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score
from benchmark_10_100_generalized import ULPNetColPool, FixedEvalLPDatasetVar, normalize_and_canonicalize_padded

DEVICE = torch.device("cpu")

def eval_instance_level(n_max, ckpt_path, num_samples=5000):
    in_h, in_w = n_max + 1, n_max + 1
    model = ULPNetColPool(in_h, in_w, k=32, num_outputs=n_max).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()

    np.random.seed(42)
    ds = FixedEvalLPDatasetVar(num_samples, n_max, n_max, in_h, in_w, name="InstEval")
    X_tensor = torch.from_numpy(ds.X)
    y_true_cols = ds.y

    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.sigmoid(logits).numpy()

    valid_mask = (y_true_cols != 2.0)
    pred_cols = (probs > 0.5).astype(np.float32)

    inst_true = np.array([int(np.any(y_true_cols[i, valid_mask[i]] == 1.0)) for i in range(num_samples)])
    inst_pred = np.array([int(np.any(pred_cols[i, valid_mask[i]] == 1.0)) for i in range(num_samples)])

    acc = accuracy_score(inst_true, inst_pred) * 100
    prec, rec, f1, _ = precision_recall_fscore_support(inst_true, inst_pred, average="binary")
    tn, fp, fn, tp = confusion_matrix(inst_true, inst_pred).ravel()
    fpr = (fp / (fp + tn)) * 100

    print(f"\n📊 INSTANCE-LEVEL DETECTION ({n_max}x{n_max}, N={num_samples})")
    print(f"   Problem-Level Acc : {acc:.2f}% | Unbounded F1: {f1:.4f}")
    print(f"   Precision: {prec:.4f} | Recall: {rec:.4f} | False Positive Rate (FPR): {fpr:.2f}%")
    print(f"   Confusion Matrix  : TP={tp}, TN={tn}, FP={fp}, FN={fn}")

def eval_structured_industrial_benchmarks(ckpt_path="checkpoints/best_model_100x100_generalized.pth", n_max=100, num_instances=500):
    in_h, in_w = n_max + 1, n_max + 1
    model = ULPNetColPool(in_h, in_w, k=32, num_outputs=n_max).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()

    np.random.seed(123)
    domains = ["Production_Planning", "Network_Flow_MinCost", "Blending_Diet_LP", "Portfolio_Arbitrage"]
    print(f"\n🏭 STRUCTURED INDUSTRIAL & NETLIB-STYLE BENCHMARK (Zero-Shot on 100x100 Model, N={num_instances}/domain)")
    print("-" * 85)
    print(f"{'Domain Family':<24} | {'Avg Size':<10} | {'Inst-Acc (%)':<12} | {'ULP-Net (ms)':<12} | {'HiGHS (ms)':<10} | {'Speedup'}")
    print("-" * 85)

    for dom in domains:
        correct = 0
        t_ulp, t_highs = 0.0, 0.0
        sizes_m, sizes_n = [], []
        valid_count = 0

        while valid_count < num_instances:
            m = np.random.randint(20, 95)
            n = np.random.randint(20, 95)
            is_unb = (valid_count % 2 == 1)

            if dom == "Production_Planning":
                A = np.abs(np.random.exponential(2.0, size=(m, n))) * (np.random.rand(m, n) < 0.25)
                b = np.random.uniform(10.0, 100.0, size=(m,))
                c = np.random.uniform(1.0, 20.0, size=(n,))
                if is_unb:
                    u_col = np.random.randint(0, n)
                    A[:, u_col] = 0.0
            elif dom == "Network_Flow_MinCost":
                A = np.zeros((m, n), dtype=np.float32)
                for j in range(n):
                    u, v = np.random.choice(m, 2, replace=False)
                    A[u, j] = 1.0; A[v, j] = -1.0
                b = np.zeros(m, dtype=np.float32)
                b[0] = 10.0; b[-1] = -10.0
                c = np.random.uniform(-5.0, 5.0, size=(n,))
                if is_unb:
                    u_col = np.random.randint(0, n)
                    A[:, u_col] = -np.abs(A[:, u_col])
                    c[u_col] = np.abs(c[u_col]) + 2.0
            elif dom == "Blending_Diet_LP":
                A = -np.abs(np.random.uniform(0.5, 10.0, size=(m, n))) * (np.random.rand(m, n) < 0.4)
                b = -np.random.uniform(5.0, 50.0, size=(m,))
                c = np.random.uniform(-10.0, -0.5, size=(n,))
                if is_unb:
                    u_col = np.random.randint(0, n)
                    c[u_col] = np.random.uniform(2.0, 10.0)
            else:
                A = np.random.normal(0.0, 1.5, size=(m, n)) * (np.random.rand(m, n) < 0.15)
                b = np.random.uniform(1.0, 20.0, size=(m,))
                c = np.random.normal(0.0, 2.0, size=(n,))
                if is_unb:
                    u_col = np.random.randint(0, n)
                    A[:, u_col] = -np.abs(A[:, u_col])
                    c[u_col] = np.abs(c[u_col]) + 1.5

            A, b, c = A.astype(np.float32), b.astype(np.float32), c.astype(np.float32)

            t0 = time.perf_counter()
            res = linprog(-c, A_ub=A, b_ub=b, bounds=(0, None), method="highs")
            t_highs += (time.perf_counter() - t0) * 1000.0

            if res.status not in [0, 3]:
                continue
            gt_unb = 1 if res.status == 3 else 0

            t1 = time.perf_counter()
            xp, _ = normalize_and_canonicalize_padded(A, b, c, np.zeros(n, dtype=np.float32), in_h, in_w, n_max)
            with torch.no_grad():
                logits = model(torch.from_numpy(xp).unsqueeze(0).unsqueeze(0))
                preds = (torch.sigmoid(logits[0, :n]).numpy() > 0.5)
            t_ulp += (time.perf_counter() - t1) * 1000.0

            pred_unb = 1 if np.any(preds) else 0
            if pred_unb == gt_unb:
                correct += 1
            sizes_m.append(m); sizes_n.append(n)
            valid_count += 1

        acc = (correct / num_instances) * 100.0
        avg_ulp = t_ulp / num_instances
        avg_highs = t_highs / num_instances
        spd = avg_highs / avg_ulp
        print(f"{dom:<24} | {int(np.mean(sizes_m)):>2}x{int(np.mean(sizes_n)):<6} | {acc:>10.2f}% | {avg_ulp:>10.3f} | {avg_highs:>8.3f} | {spd:>6.2f}x")
    print("-" * 85)

if __name__ == "__main__":
    eval_instance_level(10, "checkpoints/best_model_10x10_generalized.pth")
    eval_instance_level(100, "checkpoints/best_model_100x100_generalized.pth")
    eval_structured_industrial_benchmarks()
