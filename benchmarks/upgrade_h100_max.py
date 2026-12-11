with open("train_1000x1000_20M.py.bak", "r") as f:
    code = f.read()

# 1. Maximize Batch Size to 128 + Enable inplace ReLU
code = code.replace("BATCH_SIZE = 64", "BATCH_SIZE = 128")
code = code.replace("nn.ReLU()", "nn.ReLU(inplace=True)")

# 2. Inject OOM-Safe Auto-Shrinking + H100 bfloat16 Autocast helper
helper_fn = '''
def safe_train_step(model, opt, crit, X_b, y_b, sub_bs=None):
    if sub_bs is None:
        sub_bs = X_b.size(0)
    while sub_bs >= 1:
        try:
            opt.zero_grad(set_to_none=True)
            total_loss = 0.0
            total_corr = 0
            n_total = X_b.size(0)
            for i in range(0, n_total, sub_bs):
                xb = X_b[i:i+sub_bs].to(DEVICE, non_blocking=True)
                yb = y_b[i:i+sub_bs].to(DEVICE, non_blocking=True)
                scale = xb.size(0) / n_total
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(xb)
                    loss = crit(logits, yb) * scale
                loss.backward()
                total_loss += loss.item() * n_total
                preds = (torch.sigmoid(logits.float()) > 0.5).float()
                total_corr += (preds == yb).sum().item()
            opt.step()
            return total_loss, total_corr, sub_bs
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and sub_bs > 1:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                new_bs = max(1, sub_bs // 2)
                print(f"⚠️ [Auto-OOM Guard] VRAM limit hit at batch={sub_bs} -> Auto-shrinking to {new_bs}", flush=True)
                sub_bs = new_bs
            else:
                raise e
'''

code = code.replace("def run():", helper_fn + "\ndef run():")

# 3. Optimize DataLoaders (num_workers=4, persistent_workers=True)
code = code.replace("num_workers=2, pin_memory=True", "num_workers=4, pin_memory=True, persistent_workers=True")

# 4. Replace Main Training Loop with OOM-Safe bfloat16 step
old_main_loop = """        for X_b, y_b in tr_ld:
            X_b, y_b = X_b.to(DEVICE, non_blocking=True), y_b.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            logits = model(X_b)
            loss = crit(logits, y_b)
            loss.backward(); opt.step()
            preds = (torch.sigmoid(logits) > 0.5).float()
            tl += loss.item() * X_b.size(0); tc += (preds == y_b).sum().item(); tv += y_b.numel()"""

new_main_loop = """        cur_sub_bs = BATCH_SIZE
        for X_b, y_b in tr_ld:
            b_loss, b_corr, cur_sub_bs = safe_train_step(model, opt, crit, X_b, y_b, cur_sub_bs)
            tl += b_loss; tc += b_corr; tv += y_b.numel()"""

assert old_main_loop in code, "Main loop pattern not found!"
code = code.replace(old_main_loop, new_main_loop)

# 5. Use bfloat16 in Validation & Test inference for 2x speedup
old_val_block = """        with torch.no_grad():
            for X_b, y_b in val_ld:
                X_b, y_b = X_b.to(DEVICE, non_blocking=True), y_b.to(DEVICE, non_blocking=True)
                logits = model(X_b); loss = crit(logits, y_b)
                preds = (torch.sigmoid(logits) > 0.5).float()
                vl += loss.item() * X_b.size(0); vc += (preds == y_b).sum().item(); vv += y_b.numel()"""

new_val_block = """        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            for X_b, y_b in val_ld:
                X_b, y_b = X_b.to(DEVICE, non_blocking=True), y_b.to(DEVICE, non_blocking=True)
                logits = model(X_b); loss = crit(logits, y_b)
                preds = (torch.sigmoid(logits.float()) > 0.5).float()
                vl += loss.item() * X_b.size(0); vc += (preds == y_b).sum().item(); vv += y_b.numel()"""

assert old_val_block in code, "Val block pattern not found!"
code = code.replace(old_val_block, new_val_block)

# 6. Replace Baseline Training Loop with OOM-Safe bfloat16 step
old_base_loop = """        for X_b, y_b in b_ld:
            X_b, y_b = X_b.to(DEVICE, non_blocking=True), y_b.to(DEVICE, non_blocking=True)
            b_opt.zero_grad(); crit(b_mod(X_b), y_b).backward(); b_opt.step()"""

new_base_loop = """        b_sub_bs = BATCH_SIZE
        for X_b, y_b in b_ld:
            _, _, b_sub_bs = safe_train_step(b_mod, b_opt, crit, X_b, y_b, b_sub_bs)"""

assert old_base_loop in code, "Baseline loop pattern not found!"
code = code.replace(old_base_loop, new_base_loop)

with open("train_1000x1000_20M.py", "w") as f:
    f.write(code)

print("✅ Upgraded train_1000x1000_20M.py successfully with bfloat16 + Batch=128 + Auto-OOM Guard!")
