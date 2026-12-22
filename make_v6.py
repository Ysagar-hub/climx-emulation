import sys
from pathlib import Path
import numpy as np
import xarray as xr

REPO = Path(r"D:\ClimX\official_repo\ClimX-main")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.indices_xclim import SELECTED_INDICES

COLS = ["TXx","TNn","SU","TR","FD","ID","WSDI","CSDI","GSL","Rx5day","CDD","CWD","R95p","R10mm","SDII"]
PCOLS = {"Rx5day","CDD","CWD","R95p","R10mm","SDII"}
ARCH = Path(r"D:\Users\Sagar\Documents\Downloads\climx-main-track\archive")
HIST = ARCH / "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_hist_train_1932_2014.nc"
SSPS = ["ssp126", "ssp370", "ssp585"]

def cal_pr(ds, drizzle=1.0, scale=1.15):
    ds = ds.copy()
    if "pr" in ds:
        pr = ds["pr"].astype(np.float64)
        u = str(pr.attrs.get("units", "")).lower()
        pr_mm = pr * 86400.0 if ("s-1" in u or "s-1" in u or float(np.nanmax(pr.values)) < 0.05) else pr
        clean = xr.where(pr_mm < drizzle, 0.0, pr_mm * scale)
        clean.attrs = {**pr.attrs, "units": "mm d-1"}
        ds["pr"] = clean
    return ds

def to_2d(da, n_ref=None):
    if "time" in da.dims and da.sizes["time"] > 120:
        da = da.resample(time="YS").mean()
    arr = np.squeeze(np.asarray(da.values, dtype=np.float64))
    if arr.ndim == 3:
        t, h, w = arr.shape
        if n_ref and t != n_ref:
            step = max(1, t // n_ref)
            arr = arr[:n_ref * step].reshape(n_ref, step, h, w).mean(axis=1)
        return arr.reshape(arr.shape[0], -1)
    return arr if arr.ndim == 2 else np.zeros((n_ref or 86, 192), dtype=np.float64)

def run_ssp(s, do_cal=False):
    ds = xr.open_dataset(ARCH / f"NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_train_{s}.nc")
    if do_cal:
        ds = cal_pr(ds)
    out, n_ref = {}, None
    for c in COLS:
        try:
            mat = to_2d(SELECTED_INDICES[c](ds, historical_data_path=HIST, base_period=("1981", "2010")), n_ref)
            if mat.size == 0 or mat.shape[1] <= 1:
                mat = np.zeros((n_ref or 86, 192), dtype=np.float64)
            if n_ref is None:
                n_ref = mat.shape[0]
            out[c] = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
        except Exception as e:
            print("  [warn]", s, c, e)
            out[c] = np.zeros((n_ref or 86, 192), dtype=np.float64)
    return out

cached = {}
for s in SSPS:
    raw = run_ssp(s, False)
    cal = run_ssp(s, True)
    cached[s] = cal
    deltas = [round(float(np.mean(np.abs(cal[c] - raw[c]))), 3) for c in COLS if c in PCOLS]
    print(s, "ok - delta=", deltas)

out_path = Path(r"D:\ClimX\ClimX-main\v6_xclim_targets_preview.npz")
np.savez_compressed(out_path, **{f"{s}_{c}": cached[s][c] for s in SSPS for c in COLS})
print("SAVED", out_path)
