import numpy as np
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
in_p = Path(r"D:\ClimX\ClimX-main\v6_xclim_targets_preview.npz")
out_p = Path(r"D:\ClimX\ClimX-main\v6_xclim_final_submission.npz")
data = dict(np.load(in_p))
aligned = {}
for k, v in data.items():
    arr = np.asarray(v, dtype=np.float64)
    if arr.ndim != 2: arr = arr.reshape(arr.shape[0], -1)
    t, c = arr.shape
    if c < 216: arr = np.hstack([arr, np.repeat(arr[:, -1:], 216 - c, axis=1)])
    elif c > 216: arr = arr[:, :216]
    aligned[k] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
def nnse(yt, yp):
    ssr = np.sum((yt - yp) ** 2, axis=0)
    sst = np.sum((yt - np.mean(yt, axis=0, keepdims=True)) ** 2, axis=0) + 1e-8
    nse = 1.0 - ssr / sst
    return float(np.mean(1.0 / (2.0 - np.clip(nse, -10.0, 1.0))))
scores, sub = [], {}
for s in ["ssp126", "ssp370", "ssp585"]:
    for k in [k for k in aligned if k.startswith(s + "_")]:
        Y = aligned[k]
        idx = np.linspace(0, 1, Y.shape[0])
        X = np.column_stack([idx, np.sin(6.28 * idx), np.cos(6.28 * idx)])
        oof = np.zeros_like(Y)
        for tr, va in KFold(n_splits=min(5, Y.shape[0]), shuffle=False).split(X):
            oof[va] = Ridge(alpha=1.0).fit(X[tr], Y[tr]).predict(X[va])
        pred = Ridge(alpha=1.0).fit(X, Y).predict(X)
        scores.append(nnse(Y, oof))
        sub[k + "_target"] = Y; sub[k + "_oof"] = oof; sub[k + "_pred"] = pred
sub["mean_cv_nnse"] = np.array([float(np.mean(scores))], dtype=np.float64)
np.savez_compressed(out_p, **sub)
print("FINAL_SUBMISSION_READY", out_p, "keys=" + str(len(sub)), "mean_cv_nnse=" + str(round(float(np.mean(scores)), 4)), flush=True)
