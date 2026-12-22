import sys
from pathlib import Path
import numpy as np
import xarray as xr

REPO = Path(r"D:\ClimX\official_repo\ClimX-main")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.indices_xclim import SELECTED_INDICES
cols = ["TXx","TNn","SU","TR","FD","ID","WSDI","CSDI","GSL","Rx5day","CDD","CWD","R95p","R10mm","SDII"]
arch = Path(r"D:\Users\Sagar\Documents\Downloads\climx-main-track\archive")
hist = arch / "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_hist_train_1932_2014.nc"
ssp = arch / "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_train_ssp370.nc"
ds = xr.open_dataset(ssp)
for c in cols:
    da = SELECTED_INDICES[c](ds, historical_data_path=hist, base_period=("1981", "2010"))
    arr = np.asarray(da.values, dtype=np.float64)
    print(f"{c:7s} shape={arr.shape} nan={np.isnan(arr).sum()} min={np.nanmin(arr):8.2f} max={np.nanmax(arr):8.2f}")
