import os
import urllib.request
import numpy as np
import torch
from scipy.io import loadmat
from scipy.optimize import linprog
from benchmark_10_100_generalized import ULPNetColPool, normalize_and_canonicalize_padded

DEVICE = torch.device("cpu")
NETLIB_PROBLEMS = ["afiro", "sc50b", "adlittle", "blend", "share2b"]
os.makedirs("netlib_data", exist_ok=True)

def fetch_netlib_mat(name):
    path = f"netlib_data/lp_{name}.mat"
    if not os.path.exists(path):
        urls = [
            f"https://suitesparse-collection-website.herokuapp.com/mat/LPnetlib/lp_{name}.mat",
            f"https://sparse.tamu.edu/mat/LPnetlib/lp_{name}.mat"
        ]
        last_err = None
        for url in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"})
                with urllib.request.urlopen(req, timeout=15) as resp, open(path, "wb") as out:
                    out.write(resp.read())
                break
            except Exception as e:
                last_err = e
        if not os.path.exists(path):
            raise last_err

    data = loadmat(path)
    prob = data["Problem"][0, 0]
    A_eq = prob["A"].toarray().astype(np.float64)
    b_eq = prob["b"].flatten().astype(np.float64)
    aux = prob["aux"][0, 0]
    c_min = aux["c"].flatten().astype(np.float64)
    lo = aux["lo"].flatten().astype(np.float64)
    hi = aux["hi"].flatten().astype(np.float64)
    return A_eq, b_eq, c_min, lo, hi

def to_standard_ineq(A_eq, b_eq, c_min, lo, hi):
    finite_lo = np.isfinite(lo)
    shift = np.where(finite_lo, lo, 0.0)
    b_shifted = b_eq - A_eq @ shift

    A_rows = [A_eq, -A_eq]
    b_rows = [b_shifted, -b_shifted]

    for j in range(len(c_min)):
        if np.isfinite(hi[j]):
            row = np.zeros(len(c_min))
            row[j] = 1.0
            A_rows.append(row.reshape(1, -1))
            b_rows.append(np.array([hi[j] - shift[j]]))

    A_ub = np.vstack(A_rows).astype(np.float32)
    b_ub = np.concatenate(b_rows).astype(np.float32)
    c_max = (-c_min).astype(np.float32)
    return A_ub, b_ub, c_max

def run_netlib_eval(ckpt_path="checkpoints/best_model_100x100_generalized.pth", n_max=100):
    in_h, in_w = n_max + 1, n_max + 1
    model = ULPNetColPool(in_h, in_w, k=32, num_outputs=n_max).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()

    print("\n" + "=" * 95)
    print("🌐 NETLIB REAL-WORLD BENCHMARK EVALUATION (Zero-Shot on 100x100 ULP-Net)")
    print("=" * 95)
    print(f"{'Problem':<10} | {'Raw (m x n)':<12} | {'Std (m x n)':<12} | {'Orig (Bounded)':<16} | {'Perturbed (Unb.)':<18} | {'Max Prob'}")
    print("-" * 95)

    for name in NETLIB_PROBLEMS:
        try:
            A_eq, b_eq, c_min, lo, hi = fetch_netlib_mat(name)
            m_raw, n_raw = A_eq.shape
            A_ub, b_ub, c_max = to_standard_ineq(A_eq, b_eq, c_min, lo, hi)
            m_std, n_std = A_ub.shape

            A_in = A_ub[:n_max, :n_max]
            b_in = b_ub[:n_max]
            c_in = c_max[:n_max]
            n_eff = A_in.shape[1]

            xp, _ = normalize_and_canonicalize_padded(A_in, b_in, c_in, np.zeros(n_eff, dtype=np.float32), in_h, in_w, n_max)
            with torch.no_grad():
                probs_orig = torch.sigmoid(model(torch.from_numpy(xp).unsqueeze(0).unsqueeze(0))[0, :n_eff]).numpy()
            pred_orig = "Unbounded (FP)" if np.any(probs_orig > 0.5) else "Bounded (OK)"

            A_unb = A_in.copy()
            c_unb = c_in.copy()
            found_unb = False
            for col_idx in range(n_eff):
                A_test = A_unb.copy()
                c_test = c_unb.copy()
                A_test[:, col_idx] = np.minimum(A_test[:, col_idx], 0.0)
                c_test[col_idx] = abs(c_test[col_idx]) + 5.0
                res = linprog(-c_test, A_ub=A_test, b_ub=b_in, bounds=(0, None), method="highs")
                if res.status == 3:
                    A_unb, c_unb = A_test, c_test
                    found_unb = True
                    break

            if found_unb:
                xp_u, _ = normalize_and_canonicalize_padded(A_unb, b_in, c_unb, np.zeros(n_eff, dtype=np.float32), in_h, in_w, n_max)
                with torch.no_grad():
                    probs_unb = torch.sigmoid(model(torch.from_numpy(xp_u).unsqueeze(0).unsqueeze(0))[0, :n_eff]).numpy()
                pred_unb = "Unbounded (TP)" if np.any(probs_unb > 0.5) else "Bounded (FN)"
                max_p = f"{probs_orig.max():.2f} / {probs_unb.max():.2f}"
            else:
                pred_unb = "N/A"
                max_p = f"{probs_orig.max():.2f} / -"

            print(f"{name.upper():<10} | {f'{m_raw}x{n_raw}':<12} | {f'{m_std}x{n_std}':<12} | {pred_orig:<16} | {pred_unb:<18} | {max_p}")
        except Exception as e:
            print(f"{name.upper():<10} | Error: {e}")
    print("=" * 95)

if __name__ == "__main__":
    run_netlib_eval()
