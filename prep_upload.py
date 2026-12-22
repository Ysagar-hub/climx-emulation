import numpy as np
from pathlib import Path
src = Path(r"D:\ClimX\ClimX-main\v6_xclim_final_submission.npz")
out = Path(r"D:\ClimX\ClimX-main\v6_xclim_submission_upload.npz")
d = np.load(src)
clean = {}
for k in d.files:
    if k.endswith("_pred"):
        base = k[:-5]
        arr = np.nan_to_num(np.asarray(d[k], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        clean[base] = arr
np.savez_compressed(out, **clean)
chk = np.load(out)
nans = sum(int(np.isnan(chk[x]).sum() + np.isinf(chk[x]).sum()) for x in chk.files)
print("UPLOAD_FILE_READY", out, "keys=" + str(len(chk.files)), "shape=" + str(chk[chk.files[0]].shape), "bad_vals=" + str(nans), flush=True)
