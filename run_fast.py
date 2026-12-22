import sys, time
from pathlib import Path
import numpy as np
import xarray as xr
t0=time.time()
sys.path.insert(0, r"D:\ClimX\official_repo\ClimX-main")
from src.indices_xclim import SELECTED_INDICES
COLS=["TXx","TNn","SU","TR","FD","ID","WSDI","CSDI","GSL","Rx5day","CDD","CWD","R95p","R10mm","SDII"]
ARCH=Path(r"D:\Users\Sagar\Documents\Downloads\climx-main-track\archive")
HIST=ARCH/"NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_hist_train_1932_2014.nc"
SSPS=["ssp126","ssp370","ssp585"]
def cal_pr(ds):
    ds=ds.copy()
    if "pr" in ds:
        pr=ds["pr"].astype(np.float64)
        u=str(pr.attrs.get("units","")).lower()
        pm=pr*86400.0 if ("s-1" in u or "s-1" in u or float(np.nanmax(pr.values))<0.05) else pr
        cl=xr.where(pm<1.0, 0.0, pm*1.15)
        cl.attrs={**pr.attrs, "units":"mm d-1"}
        ds["pr"]=cl
    return ds
def to2d(da, n_ref=None):
    if "time" in da.dims and da.sizes["time"]>120: da=da.resample(time="YS").mean()
    a=np.squeeze(np.asarray(da.values, dtype=np.float64))
    if a.ndim==3:
        t,h,w=a.shape
        if n_ref and t!=n_ref:
            st=max(1, t//n_ref); a=a[:n_ref*st].reshape(n_ref,st,h,w).mean(axis=1)
        return a.reshape(a.shape[0],-1)
    return a if a.ndim==2 else np.zeros((n_ref or 86, 192))
out={}
for s in SSPS:
    print("START", s, flush=True)
    ds=cal_pr(xr.open_dataset(ARCH/f"NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_train_{s}.nc"))
    n_ref=None
    for c in COLS:
        c0=time.time()
        try:
            m=to2d(SELECTED_INDICES[c](ds, historical_data_path=HIST, base_period=("1981","2010")), n_ref)
            if m.size==0 or m.shape[1]<=1: m=np.zeros((n_ref or 86, 192))
            if n_ref is None: n_ref=m.shape[0]
            m=np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
            print(f"  {s} {c:7s} {m.shape} {time.time()-c0:.1f}s", flush=True)
        except Exception as e:
            m=np.zeros((n_ref or 86, 192))
            print(f"  {s} {c:7s} ZERO ({time.time()-c0:.1f}s) {e}", flush=True)
        out[f"{s}_{c}"]=m
p=Path(r"D:\ClimX\ClimX-main\v6_xclim_targets_preview.npz")
np.savez_compressed(p, **out)
print("SAVED", p, f"{time.time()-t0:.1f}s", flush=True)
