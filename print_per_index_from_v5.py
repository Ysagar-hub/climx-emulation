import sys
from pathlib import Path
import numpy as np

REPO = Path(r"D:\ClimX\ClimX-main")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import train_v5_daily as v5

NAMES = ["TXx","TNn","SU","TR","FD","ID","WSDI","CSDI","GSL","Rx5day","CDD","CWD","R95p","R10mm","SDII"]
Y_all = v5.Y_all
oof_ens = v5.best_alpha * v5.oof_f["hgb"] + (1.0 - v5.best_alpha) * v5.oof_f["ridge"]
P_all = v5.compute_indices_from_fields(oof_ens)
np.savez_compressed(REPO / "v5_oof_cache.npz", Y_all=Y_all, oof_hgb=v5.oof_f["hgb"], oof_ridge=v5.oof_f["ridge"], best_alpha=np.array([v5.best_alpha]))

_, n_idx, h, w = Y_all.shape
cos_w = np.maximum(np.cos(np.deg2rad(np.linspace(-90.0, 90.0, h))), 0.0)[:, None]
w_mat = np.broadcast_to(cos_w, (h, w))

for i, name in enumerate(NAMES):
    yt, yp = Y_all[:, i], P_all[:, i]
    var_t = np.var(yt, axis=0, ddof=0)
    mse = np.mean((yt - yp) ** 2, axis=0)
    valid = var_t > 1e-6
    r2 = np.where(valid, 1.0 - np.divide(mse, np.where(valid, var_t, 1.0)), np.nan)
    nnse = np.where(valid, r2 / (2.0 - r2), np.nan)
    m = valid & np.isfinite(nnse)
    idx_nnse = float(np.sum(nnse[m] * w_mat[m]) / np.sum(w_mat[m])) if np.any(m) else np.nan
    mean_r2 = float(np.nanmean(r2[valid])) if np.any(valid) else np.nan
    rmse = float(np.sqrt(np.mean(mse)))
    print(f"{i:2d} {name:7s}  nNSE={idx_nnse:+7.4f}  mean_r2={mean_r2:+9.3f}  rmse={rmse:8.3f}")
