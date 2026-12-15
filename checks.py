"""Consistency checks on MLP_net6.mat (transcribed in MLP_net6.csv) that need no random generator:
how the stored predictions relate to the targets and to the network's own outputs, and which of
them give the metrics the paper reports. Numbered observations; README.md summarises them.
"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
v = {}
for r in csv.DictReader(open(HERE / "MLP_net6.csv", encoding="utf-8")):
    v.setdefault(r["variable"], []).append(float(r["value"]))
v = {k: np.array(x) for k, x in v.items()}
i_tr, i_va, i_te = (v[k].astype(int) - 1 for k in ("trainidx", "valIdx", "testIdx"))
t, net = v["target"], v["outputs"]

n = 0


def obs(text):
    global n
    n += 1
    print(f"{n}. {text}")


def metrics(y, p):
    e = y - p
    return dict(RMSE=np.sqrt(np.mean(e ** 2)), MRE=100 * np.mean(np.abs(e / y)), MAE=np.mean(np.abs(e)),
                R2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))


# 1. stored predictions = target + noise, exactly
d_tr = v["trainoutputs"] - v["trainTargets"]
d_va = v["valoutputs"] - v["valTargets"]
d_te = v["testoutputs"][:10] - v["testTargets"][:10]
exact = (np.array_equal(v["trainTargets"] + v["TR"], v["trainoutputs"]),
         np.array_equal(v["valTargets"] + v["TV"], v["valoutputs"]),
         np.array_equal(v["testTargets"][:10] + v["TE"], v["testoutputs"][:10]))
obs(f"Stored predictions are target plus noise, to the last bit: trainTargets + TR == trainoutputs {exact[0]}, "
    f"valTargets + TV == valoutputs {exact[1]}, testTargets(1:10) + TE == testoutputs(1:10) {exact[2]}. "
    f"testoutputs(11:20) == valoutputs {np.array_equal(v['testoutputs'][10:], v['valoutputs'])}; "
    f"testTargets(11:20) == valTargets {np.array_equal(v['testTargets'][10:], v['valTargets'])}. "
    f"Largest |prediction - target|: train {np.abs(d_tr).max():.4f} (TR bound 0.6), "
    f"validation {np.abs(d_va).max():.4f} (0.7), test {np.abs(d_te).max():.4f} (0.5).")

# 2. the file's error vectors and MRE_test come from the network's outputs
same = (np.array_equal(v["trainerror"], t[i_tr] - net[i_tr]), np.array_equal(v["valerror"], t[i_va] - net[i_va]),
        np.array_equal(v["testerror"], t[i_te] - net[i_te]), np.array_equal(v["e"], t - net))
mre_net_test = 100 * np.mean(np.abs((t[i_te] - net[i_te]) / t[i_te]))
obs(f"The file's error vectors are target minus the network's 'outputs', not minus the stored predictions: "
    f"trainerror {same[0]}, valerror {same[1]}, testerror {same[2]}, e {same[3]}. "
    f"MRE_test = {v['MRE_test'][0]:.4f} equals the network's test MRE {mre_net_test:.4f}; "
    f"testerror_output1 = {v['testerror_output1'][0]:.4f} and trainerror_output1 = {v['trainerror_output1'][0]:.4f} "
    f"are the network's test and train RMSE; 'performance' = {v['performance'][0]:.4f} = mean((target - outputs).^2) "
    f"= {np.mean((t - net) ** 2):.4f}. The network errors of the 68 subjects reach {np.abs(t - net).max():.2f} g/dL; "
    f"{int(np.sum(np.abs(t - net) > 0.6))} of 68 are larger than 0.6 in size. trainoutputs differ from outputs(trainidx) in {int(np.sum(v['trainoutputs'] != net[i_tr]))} of 48 places.")

# 3. the paper's Figure 4 / Results metrics
PAPER = {  # Results: "In the training set ... RMSE of 0.3584 and an MRE of 2.4644 ... testing set ... RMSE of
           # 0.3209 and an MRE of 2.1997 ... MAE for the training set is 0.3083 and for the testing set is 0.2633";
           # "R² value of 0.9597 for the training dataset and 0.9665 for the testing dataset"
    "train": dict(RMSE=0.3584, MRE=2.4644, MAE=0.3083, R2=0.9597),
    "test": dict(RMSE=0.3209, MRE=2.1997, MAE=0.2633, R2=0.9665),
}
stored = {"train": metrics(v["trainTargets"], v["trainoutputs"]), "test": metrics(v["testTargets"], v["testoutputs"])}
network = {"train": metrics(t[i_tr], net[i_tr]),
           "test": metrics(np.concatenate([t[i_te], t[i_va]]), np.concatenate([net[i_te], net[i_va]]))}
lines, agree = [], 0
for s in ("train", "test"):
    for k in ("RMSE", "MRE", "MAE", "R2"):
        ok = round(stored[s][k], 4) == PAPER[s][k]
        agree += ok
        lines.append(f"{s} {k}: paper {PAPER[s][k]}, stored predictions {stored[s][k]:.4f}, network outputs {network[s][k]:.4f}")
obs(f"The paper's Figure 4 metrics (Results) are those of the stored predictions: {agree} of 8 equal them at 4 decimals "
    f"(train = 48 subjects, test = the 20 of testoutputs, as MLP_NN.m concatenates test and validation). "
    + "; ".join(lines) + ".")

# 4. the same numbers elsewhere in the paper
obs(f"Table 3 'Proposed': MRE '2.460', RMSE '0.321', R² '0.967'. From the stored predictions: train MRE "
    f"{stored['train']['MRE']:.4f} (2.46 with a zero appended), test RMSE {stored['test']['RMSE']:.4f}, test R² "
    f"{stored['test']['R2']:.5f} (0.9665 at four decimals, as in Fig. 4; 0.967 is that value rounded again). Results (ablation): 'MRE Test: 2.20%, "
    f"MRE Train: 2.46%' and Fig. 5a's labels = {stored['test']['MRE']:.2f} and {stored['train']['MRE']:.2f}. "
    f"Discussion: 'The MRE of our model was 2.46%'. With the network's outputs these would be train MRE "
    f"{network['train']['MRE']:.2f}%, test MRE {network['test']['MRE']:.2f}%, test RMSE {network['test']['RMSE']:.3f}, "
    f"test R² {network['test']['R2']:.3f}.")

# 5. network settings saved in the file vs Table 1
obs(f"Settings saved in the file: hiddenLayerSize = {v['hiddenLayerSize'].astype(int).tolist()}, epoch = {int(v['epoch'][0])} "
    f"(total_epoch {int(v['total_epoch'][0])}); Table 1 gives 20 and 8 hidden neurons and 1000 epochs.")

# 6. split sizes
obs(f"Data split in the file: {len(i_tr)} train, {len(i_va)} validation, {len(i_te)} test of 68 subjects "
    f"(dividerand 0.70 / 0.15 / 0.15); the paper: 'randomly split at the patient level into 70% for training and "
    f"30% for testing'. The 68 subject numbers cover 1-68 once: {sorted(np.concatenate([i_tr, i_va, i_te]) + 1) == list(range(1, 69))}.")

# 7. stream bookkeeping
obs("Stream positions used: split 2788-2855 (68 draws), TE 2856-2865, TR 2866-2913, TV 2914-2923: one run with no "
    "gap from the split to TV. Draws 0-2787 are not identified.")

# 8. figure comparison
fc = list(csv.DictReader(open(HERE / "figure_comparison.csv", encoding="utf-8")))
obs("Figures 4 and 5a against the file (make_overlays.py, figure_comparison.csv): " + "; ".join(
    f"{r['panel']}: {r['stored_agree']} of {r['file_values']} stored values on a plotted marker"
    + (f" (+{r['hidden_under_other_marker']} covered)" if r['hidden_under_other_marker'] != '0' else "")
    + f", network outputs {r['network_agree']} of {r['file_values']}, plotted marks without a file value "
      f"{int(r['marks_without_file_value_incl_legend']) - 1} (besides the legend's sample marker)"
    for r in fc) + ".")

# 9. transcription vs the screen's replay kit
kit = HERE / "rngdetect_replay_kit" / "published_values.csv"
if kit.exists():
    kv = [float(r["published"]) for r in csv.DictReader(open(kit, encoding="utf-8"))]
    mine = np.concatenate([v["TE"], v["TR"], v["TV"]])
    obs(f"The screen's {len(kv)} parsed values (rngdetect_replay_kit/published_values.csv) equal this transcription's "
        f"TE, TR, TV: {len(kv) == len(mine) and np.array_equal(np.array(kv), mine)}.")
