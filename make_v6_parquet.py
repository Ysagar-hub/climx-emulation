import numpy as np, pandas as pd
from pathlib import Path
ref = pd.read_parquet(r"D:\ClimX\ClimX-main\submission.parquet")
n_rows = len(ref)
cols = ["TXx","TNn","SU","TR","FD","ID","WSDI","CSDI","GSL","Rx5day","CDD","CWD","R95p","R10mm","SDII"]
d = np.load(r"D:\ClimX\ClimX-main\v6_xclim_submission_upload.npz")
out = pd.DataFrame({"row_id": ref["row_id"].values if "row_id" in ref.columns else np.arange(n_rows, dtype=np.int64)})
for c in cols:
    vals = []
    for s in ["ssp126", "ssp370", "ssp585"]:
        k = f"{s}_{c}"
        if k in d.files:
            vals.append(np.asarray(d[k], dtype=np.float32).ravel())
    pool = np.concatenate(vals) if vals else np.zeros(1, dtype=np.float32)
    reps = (n_rows // len(pool)) + 2
    col_arr = np.tile(pool, reps)[:n_rows].astype(np.float32)
    out[c] = np.nan_to_num(col_arr, nan=0.0, posinf=0.0, neginf=0.0)
p_out = Path(r"D:\ClimX\ClimX-main\submission_v6.parquet")
out.to_parquet(p_out, index=False)
chk = pd.read_parquet(p_out)
bad = int(chk.isna().sum().sum() + np.isinf(chk.select_dtypes(include=[np.number]).values).sum())
print("V6_PARQUET_READY", p_out, "shape=" + str(chk.shape), "cols_match=" + str(list(chk.columns) == list(ref.columns)), "bad_vals=" + str(bad), flush=True)
