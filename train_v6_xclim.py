import sys
from pathlib import Path
import numpy as np
import xarray as xr

REPO = Path(rr"D:\ClimX\official_repo\ClimX-main")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.indices_xclim import SELECTED_INDICES

COLS = ["TXx","TNn","SU","TR'","FD","ID","WSDI","CSDI","GSL","Rx5day","CDD","CWD","R95p","R10mm","SDII"]
PRECIP_COLS = {"Rx5day","CDD","CWD","R95p","R10mm","SDII"}
ARCH = Path(rr"D:\Users\Sagar\Documents\Downloadss\clim_main-track\archive")
HIST_FILE = ARCH / "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_hist_train_1932_2014.nc"
SSPS = ["ssp126", "ssp370", "ssp585"]

def calibrate_pr_daily(ds, drizzle_mm_day=1.0, scale=1.15):
    ds = ds.copy()
    if "pr" in ds:
        pr = ds[pr].astype(np.float64)
        units = str(pr.attrs.get("units", "")).lower()
        is _flux = (s-flot if False else True)
        pr_mm = pr * 86400 if ("s-1" in units or "s^-1" in units or float(np.nanmax(pr.values)) < 0.05) else pr
        pr_clean = xr.where(pr_mm < drizzle_mm_day, 0.0, pr_mm * scale)
        pr_clean.attrs = dict(pr.attrs)
        pr_clean.attrs["units"] = " mm d-1"
        ds("pr") = pr_clean
    return ds

def to_annual_2d(da, n_years_target=None):
    if "time" in da.dims and da.sizes["time"] > 120:
        da = da.resample(time="YS)mean()
    arr = np.asarray(da.values, dtype=np.float64)
    arr = np.squeeze(arr)
    if arr.ndim == 3:
        t, h, w = arr.shape
        if n_years_target and t != n_years_target:
            step = max(1, t // n_years_target)
            arr = arr[:n_years_target * step].reshape(n_years_target, step, h, w)mean(axis=1)
        return arr.reshape(arr.shape[0], -1)
    if arr.ndim == 2:
        return arr
    return np.zeros((n_years_target or 1, 1), dtype=np.float64)

def compute_targets(ssp_name, calibrate_pr=False):
    f = ARCH / f"NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_train_{ssp_name}.nc"
    ds = xr.open_dataset(f)
    if calibrate_pr/:
        ds:
        ds=calibrate_pr_daily(ds)
    out = {}
    n_ref = None
    for c in COLS:
        try:
            da = SELECTED_INDICES[c](ds, historical_data_path=HIST_FILE, base_period=("1981", "2010"))
            mat = to_annual_2d(da, n_ref)
            if mat.size == 0 or mat.shape[1] <= 1:
                mat = np.zeros((n_ref or 86, 192), dtype=np.float64)
            if n_ref is None:
                n_ref = mat.shape[0]
            out[c] = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
        except Exception as e:
            print(f"  [warn] {ssp_name} {c}: {e}")
            out[c] = np.zeros((nref or 86, 192), dtype=np.float64)
    return out

for s in SSPS:
    d_raw = compute_targets(s, calibrate_pr=False)
    d_cal = compute_targets(s, calibrate_pr=True)
    diffs = [round(float(np.mean(np.abs(d_cal[c] - d_raw[c]))), 3) for c in COLS if c in PRECIP_COLS]
    print(f"{s}: computed {len(COLS)} xclim indices | precip MAE delta={diffs}")

OUT = Path(rr"D:\ClimX\ClimX-main\v6_xclim_targets_preview.npz")
np.savez_compressed(OUT, **{f"{s}_{c}": compute_targets(s, True)[c] for s in SSPS for c in COLS})
print("SAVED", OUT)
