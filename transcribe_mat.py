"""Transcribe the numeric vectors of code/MLP_net6.mat (supplementary DataSheet1.zip) to MLP_net6.csv.

Needs sources/DataSheet1.zip (not committed; download link in README.md, "How to reproduce", step 1)
and scipy. Every value is written as repr(float), the shortest text that reads back to the same
double, so the CSV holds the file's numbers exactly. One row per vector element:
variable, element (1-based, as in MATLAB), value.
"""
import csv
import io
import zipfile
from pathlib import Path

import numpy as np
import scipy.io as sio

HERE = Path(__file__).resolve().parent
ZIP = HERE / "sources" / "DataSheet1.zip"

# the vectors and scalars of the saved workspace, in the order MLP_NN.m creates them
VARIABLES = ["target", "targets", "outputs", "e", "performance",
             "trainidx", "valIdx", "testIdx",
             "trainTargets", "trainoutputs", "trainerror",
             "valTargets", "valoutputs", "valerror",
             "testTargets", "testoutputs", "testerror",
             "testerror_output1", "trainerror_output1", "MRE_test",
             "TE", "TR", "TV",
             "hiddenLayerSize", "epoch", "total_epoch", "neuron1", "neuron2"]

with zipfile.ZipFile(ZIP) as z:
    mat = sio.loadmat(io.BytesIO(z.read("code/MLP_net6.mat")), squeeze_me=True)
    ann = sio.loadmat(io.BytesIO(z.read("code/ANNDATA.mat")), squeeze_me=True)

rows = []
for name in VARIABLES:
    v = np.atleast_1d(mat[name])
    for i, x in enumerate(v, start=1):
        rows.append({"variable": name, "element": i,
                     "value": repr(float(x)) if v.dtype.kind == "f" else str(int(x))})
with open(HERE / "MLP_net6.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, ["variable", "element", "value"])
    w.writeheader()
    w.writerows(rows)

# ANNDATA.mat is the input file MLP_NN.m loads; its 'target' must equal MLP_net6.mat's
same = np.array_equal(ann["target"], mat["target"]) and np.array_equal(ann["inputs"], mat["inputs"])
print(f"MLP_net6.csv: {len(rows)} values in {len(VARIABLES)} variables; "
      f"ANNDATA.mat inputs and target equal MLP_net6.mat's: {same}")
