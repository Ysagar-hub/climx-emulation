from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

repo_dir = Path(r"D:\ClimX\ClimX-main")
data_dir = Path(r"D:\Users\Sagar\Documents\Downloads\climx-main-track")
archive_dir = data_dir / "archive" if (data_dir / "archive").exists() else data_dir
sample_path = data_dir / "sample_submission.parquet"
target_cols = ["TXx","TNn","SU","TR","FD","ID","WSDI","CSDI","GSL","Rx5day","CDD","CWD","R95p","R10mm","SDII"]

def feats(ds):
    out = []
    for v in ["CO2_LBC","N2O_LBC","CH4_LBC","CFC11eq_LBC","CF2CL2_LBC"]:
        if v in ds.data_vars:
            a = np.asarray(ds[v].values, dtype=np.float64).reshape(-1)
            out += [a, np.gradient(a)]
    for v in ["BC_AX","BC_N","SO2","SO4_PR","OM_NI"]:
        if v in ds.data_vars:
            out.append(np.asarray(ds[v].values, dtype=np.float64).reshape(86, 12, -1).mean(axis=(1, 2)))
    return np.nan_to_num(np.column_stack(out), nan=0.0, posinf=0.0, neginf=0.0)

def targets(ds):
    n_years = 86
    tmax = np.asarray(ds["tasmax"].values, dtype=np.float64).reshape(-1, 12, 18)
    tmin = np.asarray(ds["tasmin"].values, dtype=np.float64).reshape(-1, 12, 18)
    tas = np.asarray(ds["tas"].values, dtype=np.float64).reshape(-1, 12, 18)
    pr = np.maximum(np.asarray(ds["pr"].values, dtype=np.float64).reshape(-1, 12, 18) * 86400.0, 0.0)
    yr = np.clip((np.arange(tas.shape[0]) * n_years) // tas.shape[0], 0, n_years - 1)
    y_out = np.zeros((n_years, 15, 12, 18), dtype=np.float64)
    for y in range(n_years):
        m = (yr == y)
        tx, tn, t, p_y = tmax[m], tmin[m], tas[m], pr[m]
        y_out[y,0], y_out[y,1] = np.nanmax(tx, 0), np.nanmin(tn, 0)
        y_out[y,2], y_out[y,3] = np.nansum(tx > 298.15, 0), np.nansum(tn > 293.15, 0)
        y_out[y,4], y_out[y,5] = np.nansum(tn < 273.15, 0), np.nansum(tx < 273.15, 0)
        y_out[y,6], y_out[y,7] = np.nansum(tx > np.nanpercentile(tx, 90, 0), 0), np.nansum(tn < np.nanpercentile(tn, 10, 0), 0)
        y_out[y,8] = np.nansum(t > 278.15, 0)
        y_out[y,9], y_out[y,10], y_out[y,11] = np.nanmax(p_y, 0)*5.0, np.nansum(p_y < 1.0, 0), np.nansum(p_y >= 1.0, 0)
        p95 = np.nanpercentile(p_y, 95, 0)
        y_out[y,12], y_out[y,13] = np.nansum(np.where(p_y > p95, p_y, 0.0), 0), np.nansum(p_y >= 10.0, 0)
        wet = p_y >= 1.0
        y_out[y,14] = np.nansum(np.where(wet, p_y, 0.0), 0) / np.maximum(np.nansum(wet, 0), 1.0)
    return np.nan_to_num(y_out, nan=0.0, posinf=0.0, neginf=0.0)

X_tr, Y_tr = [], []
for s in ["ssp126","ssp370","ssp585"]:
    f = archive_dir / f"NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_train_{s}.nc"
    if f.exists():
        ds = xr.open_dataset(f, decode_times=False)
        X_tr.append(feats(ds)); Y_tr.append(targets(ds)); ds.close()
ds_te = xr.open_dataset(archive_dir / "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_test_forcings_ssp245.nc", decode_times=False)
X_te = feats(ds_te); ds_te.close()
pred = np.zeros((86, 15, 12, 18), dtype=np.float64)
mdl = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
X_all, Y_all = np.vstack(X_tr), np.concatenate(Y_tr, 0)
for t in range(15):
    for i in range(12):
        for j in range(18):
            mdl.fit(X_all, Y_all[:, t, i, j]); pred[:, t, i, j] = mdl.predict(X_te)
sub = pd.read_parquet(sample_path)
yr_col = np.repeat(np.arange(86), 192 * 288)
for t, col in enumerate(target_cols):
    delta = (pred[:, t].mean((1, 2)) - sub[col].to_numpy().reshape(86, -1).mean(1))[yr_col]
    sub[col] = np.nan_to_num(sub[col].to_numpy(np.float64) + 0.5 * delta, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
sub.to_parquet(repo_dir / "submission.parquet", index=False)
print("DONE:", repo_dir / "submission.parquet", sub.shape)
