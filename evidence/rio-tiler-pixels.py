"""The same map tile from the same file, with 2 versions of rasterio. How many pixels differ? Needs uv. About a minute.

    python3 rio-tiler-pixels.py
"""
import pathlib
import subprocess
import sys
import tempfile
import urllib.request

RIO_TILER = "7.8.1"
FILE = f"https://raw.githubusercontent.com/cogeotiff/rio-tiler/{RIO_TILER}/tests/fixtures/cog_nodata.tif"
READ = """
import sys, numpy as np, rasterio
from rio_tiler.io import Reader
with Reader(sys.argv[1]) as s:
    np.savez(sys.argv[2], low=np.asarray(s.tile(43, 24, 7).data), high=np.asarray(s.tile(348, 196, 10).data))
print("rasterio", rasterio.__version__, "with GDAL", rasterio.__gdal_version__)
"""
COUNT = """
import sys, numpy as np
a, b = (np.load(f) for f in sys.argv[1:])
for k, name in (("low", "zoomed out (tile 7/43/24)"), ("high", "zoomed in (tile 10/348/196)")):
    print(f"{name}: {np.mean(a[k] != b[k]):.1%} of {a[k].size} pixels differ")
"""
with tempfile.TemporaryDirectory() as tmp:
    d = pathlib.Path(tmp)
    urllib.request.urlretrieve(FILE, d / "in.tif")
    for v in ("1.4.3", "1.5.2"):
        subprocess.run(["uv", "run", "-q", "--no-project", "--python", "3.12", "--with", f"rasterio=={v}", "--with", f"rio-tiler=={RIO_TILER}", "python", "-W", "ignore", "-c", READ, d / "in.tif", d / f"{v}.npz"], check=True)
    sys.exit(subprocess.run(["uv", "run", "-q", "--no-project", "--with", "numpy", "python", "-c", COUNT, d / "1.4.3.npz", d / "1.5.2.npz"]).returncode)
