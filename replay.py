"""Regenerate the data split, the noise vectors TE, TR, TV and the stored "predicted" hemoglobin of
MLP_net6.mat (supplementary DataSheet1.zip of Ni et al., Front. Physiol. 17:1637455, 2026) from
MATLAB's default random stream, and compare every value with the file.

MATLAB's startup stream (rng('default'): Mersenne Twister, seed 5489) gives rand() doubles that are
bit-identical to NumPy's legacy RandomState(5489).random_sample(). One stream, drawn in order:

  draws    0-2787  not identified (see README, "Not explained")
  draws 2788-2855  data split: subjects ordered by these 68 draws; first 48 train, next 10
                   validation, last 10 test (what dividerand does with randperm(68))
  draws 2856-2865  TE = rand(1,10) - 0.5
  draws 2866-2913  TR = 1.2*rand(1,48) - 0.6
  draws 2914-2923  TV = 1.4*rand(1,10) - 0.7

  trainoutputs = trainTargets + TR
  valoutputs   = valTargets + TV
  testoutputs  = [testTargets(1:10) + TE, valoutputs]   (testTargets = [target(testIdx), valTargets])

Reads MLP_net6.csv (the file's values, transcribed exactly by transcribe_mat.py), writes compare.csv
and exits non-zero unless every value equals the file's double exactly.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# --- the file's values ------------------------------------------------------------------------
pub = {}
for r in csv.DictReader(open(HERE / "MLP_net6.csv", encoding="utf-8")):
    pub.setdefault(r["variable"], []).append(float(r["value"]))
pub = {k: np.array(v) for k, v in pub.items()}
target = pub["target"]                   # measured hemoglobin (g/dL), 68 subjects: the input data

# --- one stream, drawn in order ---------------------------------------------------------------
u = np.random.RandomState(5489).random_sample(2924)

order = np.argsort(u[2788:2856], kind="stable") + 1      # 1-based subject numbers, as in MATLAB
trainidx = np.sort(order[:48])
valIdx = np.sort(order[48:58])
testIdx = np.sort(order[58:68])

TE = u[2856:2866] - 0.5                  # uniform on [-0.5, 0.5)
TR = 1.2 * u[2866:2914] - 0.6            # uniform on [-0.6, 0.6)
TV = 1.4 * u[2914:2924] - 0.7            # uniform on [-0.7, 0.7)

trainTargets = target[trainidx - 1]
valTargets = target[valIdx - 1]
testTargets = np.concatenate([target[testIdx - 1], valTargets])
trainoutputs = trainTargets + TR
valoutputs = valTargets + TV
testoutputs = np.concatenate([target[testIdx - 1] + TE, valoutputs])

gen = {"trainidx": trainidx, "valIdx": valIdx, "testIdx": testIdx,
       "TE": TE, "TR": TR, "TV": TV,
       "trainoutputs": trainoutputs, "valoutputs": valoutputs, "testoutputs": testoutputs}
draws = {"trainidx": "2788-2855", "valIdx": "2788-2855", "testIdx": "2788-2855",
         "TE": "2856-2865", "TR": "2866-2913", "TV": "2914-2923",
         "trainoutputs": "trainTargets + TR", "valoutputs": "valTargets + TV",
         "testoutputs": "target(testIdx) + TE, then valoutputs"}
subject = {"trainidx": trainidx, "valIdx": valIdx, "testIdx": testIdx,
           "TE": testIdx, "TR": trainidx, "TV": valIdx,
           "trainoutputs": trainidx, "valoutputs": valIdx,
           "testoutputs": np.concatenate([testIdx, valIdx])}

# --- compare ----------------------------------------------------------------------------------
out, total, same = [], 0, 0
for name, g in gen.items():
    p = pub[name]
    assert len(p) == len(g), name
    k = 0
    for i in range(len(g)):
        d = p[i] - float(g[i])
        ok = p[i] == float(g[i])          # exact: the same IEEE double
        k += ok
        out.append({"variable": name, "element": i + 1, "subject": int(subject[name][i]),
                    "published": repr(float(p[i])) if name.endswith(("E", "R", "V", "outputs")) else str(int(p[i])),
                    "generated": repr(float(g[i])) if name.endswith(("E", "R", "V", "outputs")) else str(int(g[i])),
                    "diff": "0" if d == 0 else f"{d:.2e}"})
    print(f"{name:13s} ({draws[name]}): {k} of {len(g)} values equal the file's")
    total += len(g)
    same += k

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, ["variable", "element", "subject", "published", "generated", "diff"])
    w.writeheader()
    w.writerows(out)

print(f"\n{same} of {total} values of MLP_net6.mat reproduced exactly (MATLAB default stream, seed 5489).")
sys.exit(0 if same == total else 1)
