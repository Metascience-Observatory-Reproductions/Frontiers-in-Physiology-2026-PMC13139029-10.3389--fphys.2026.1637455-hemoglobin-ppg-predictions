# Reproducing data in "An approach to machine learning-based non-invasive hemoglobin estimation using multi-wavelength PPG signal features" with a random number generator

**Summary**

- The supplementary MATLAB workspace `MLP_net6.mat` stores the model's "predicted" hemoglobin for all 68 subjects (`trainoutputs`, `valoutputs`, `testoutputs`). Each of these 68 values equals the subject's measured hemoglobin plus a uniform draw from MATLAB's default random stream (`rng('default')`, Mersenne Twister seed 5489): `1.2*rand - 0.6` for the 48 training subjects, `rand - 0.5` for 10 test subjects and `1.4*rand - 0.7` for 10 validation subjects. The noise vectors are saved in the same file as `TR`, `TE` and `TV`.
- In total 214 of 214 values reproduce exactly, to the last bit of the double: the 68 noise values, the 78 stored predictions and the 68 subject numbers of the train / validation / test split, which come from the 68 draws immediately before the noise (draws 2788-2855, then 2856-2923).
- The paper presents these values as the MLP network's predictions. All eight Figure 4 metrics in the Results (train RMSE 0.3584, MRE 2.4644, MAE 0.3083, R² 0.9597; test 0.3209, 2.1997, 0.2633, 0.9665) are recomputed exactly from the stored predictions. Figures 4 and 5a plot them point for point.
- The network's own outputs, saved in the same file as `outputs`, give a test MRE of 9.86% (`MRE_test` in the file) and a train MRE of 6.76%. The paper does not say any values were simulated or generated.

## Paper

Bukao Ni, Chaochao Wang, Yanhong Yang, Xiaojun Ji, Abdulilah Mohammad Mayet, Xiaotian Pan, Jun Sun, Xinjun Miao. "An approach to machine learning-based non-invasive hemoglobin estimation using multi-wavelength PPG signal features". *Frontiers in Physiology* 17, 1637455 (2026). DOI: [10.3389/fphys.2026.1637455](https://doi.org/10.3389/fphys.2026.1637455). Europe PMC: [PMC13139029](https://europepmc.org/article/PMC/PMC13139029).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## How to reproduce

1. **Find the published values.** Download the article's supplementary file `DataSheet1.zip`
   from the article page (https://doi.org/10.3389/fphys.2026.1637455, "Supplementary Material")
   or from the PMC Open Access copy at
   https://pmc-oa-opendata.s3.amazonaws.com/PMC13139029.1/DataSheet1.zip. Unzip it and open
   `code/MLP_net6.mat` in MATLAB or GNU Octave (`load MLP_net6.mat`). The values are the
   workspace variables `TE` (1 × 10), `TR` (1 × 48), `TV` (1 × 10), `trainoutputs` (1 × 48),
   `valoutputs` (1 × 10), `testoutputs` (1 × 20) and the split indices `trainidx` (1 × 48),
   `valIdx` (1 × 10), `testIdx` (1 × 10). `MLP_net6.csv` in this repository is a transcription of
   these and the file's other numeric vectors (`target`, `outputs`, the error vectors), one row per
   element, each value written with all its digits, so you can check it against the original.
   `transcribe_mat.py` made it.
2. **Get the code.**
   ```
   git clone https://github.com/Metascience-Observatory-Reproductions/Frontiers-in-Physiology-2026-PMC13139029-10.3389--fphys.2026.1637455-hemoglobin-ppg-predictions.git
   cd Frontiers-in-Physiology-2026-PMC13139029-10.3389--fphys.2026.1637455-hemoglobin-ppg-predictions
   ```
3. **Install.** Python 3, then
   ```
   pip install -r requirements.txt
   ```
   `replay.py` needs only NumPy. Its legacy `RandomState(5489).random_sample()` gives exactly the
   doubles of MATLAB's `rand` after `rng('default')`; that stream has not changed between NumPy
   versions. `replay.m` runs in MATLAB or GNU Octave.
4. **Run the replay.**
   ```
   python replay.py
   ```
   It prints:
   ```
   trainidx      (2788-2855): 48 of 48 values equal the file's
   valIdx        (2788-2855): 10 of 10 values equal the file's
   testIdx       (2788-2855): 10 of 10 values equal the file's
   TE            (2856-2865): 10 of 10 values equal the file's
   TR            (2866-2913): 48 of 48 values equal the file's
   TV            (2914-2923): 10 of 10 values equal the file's
   trainoutputs  (trainTargets + TR): 48 of 48 values equal the file's
   valoutputs    (valTargets + TV): 10 of 10 values equal the file's
   testoutputs   (target(testIdx) + TE, then valoutputs): 20 of 20 values equal the file's

   214 of 214 values of MLP_net6.mat reproduced exactly (MATLAB default stream, seed 5489).
   ```
   Success is the last line `214 of 214 ...` and exit status 0. It writes `compare.csv`, with the
   file's value, the generated value and their difference for every element.
5. **Check it by hand, without this repository's code.** In a plain Python session:
   ```python
   import numpy as np
   u = np.random.RandomState(5489).random_sample(2924)   # MATLAB rng('default'); rand
   print([float(x) for x in u[2856:2859] - 0.5])          # TE(1:3)
   print([float(x) for x in 1.2 * u[2866:2869] - 0.6])    # TR(1:3)
   print(float(17.5 + (1.2 * u[2866] - 0.6)))             # trainoutputs(1) = target(1) + TR(1)
   ```
   Output:
   ```
   [0.2266370996049608, 0.029745693905774973, 0.32908073749932965]
   [0.13027137409431366, -0.33641287826260696, -0.11246406923838614]
   17.630271374094313
   ```
   These are `TE(1:3)`, `TR(1:3)` and `trainoutputs(1)` of `MLP_net6.mat`, digit for digit.
   In MATLAB the same is `rng('default'); d = rand(1, 2924); d(2857:2859) - 0.5` and
   `1.2 * d(2867:2869) - 0.6`.
6. **The other language.** `octave --no-gui --quiet replay.m` (or `replay` in MATLAB) ends with
   `214 of 214 values of MLP_net6.mat reproduced exactly in MATLAB/Octave.`

## Dataset

The supplement `DataSheet1.zip` holds a folder `code/` with the PPG recordings (`1.csv` to `68.csv`, `Final Dataset Hb PPG1.csv`), the network inputs `ANNDATA.mat` (8 features × 68 subjects and the measured hemoglobin `target`), two MATLAB scripts (`MLP_NN.m`, `plotresult.m`) and `MLP_net6.mat`, a saved MATLAB workspace (header: created 9 August 2024). The workspace holds the trained network, its outputs `outputs` for all 68 subjects, the split indices, and the train / validation / test targets and "outputs" that `plotresult.m` draws as Figure 4.

What the paper says:

- Methods: "For designing and testing the MLP structure, MATLAB software was utilized due to its comprehensive suite of tools for neural network training and evaluation." and "the dataset was randomly split at the patient level into 70% for training and 30% for testing".
- Results: "The sole output of the network was the predicted hemoglobin level." "Specifically, the model achieves an R² value of 0.9597 for the training dataset and 0.9665 for the testing dataset". "In the training set, the residuals are mostly clustered close to zero with an RMSE of 0.3584 and an MRE of 2.4644, demonstrating minimal errors in predictions. Similarly, the testing set maintains a low error profile with an RMSE of 0.3209 and an MRE of 2.1997". "Red + Infrared with age/sex yielded MRE Test: 2.20%, MRE Train: 2.46% (Figure 5a)".
- Figure 4 caption: "Evaluation of MLP model performance on (a) training and (b) testing datasets."
- Data availability: "The original contributions presented in the study are included in the article/Supplementary Material."

The only random elements the paper mentions are the data split and the cross-validation seeds. It does not mention noise, simulated predictions, `TE`, `TR` or `TV`.

## Finding

The complete program, in MATLAB (the language of the authors' scripts), for a fresh session:

```matlab
rng('default')        % MATLAB's startup stream: Mersenne Twister, seed 5489

% Measured hemoglobin (g/dL) of the 68 subjects: 'target' in ANNDATA.mat and MLP_net6.mat
target = [17.5 12.2 13.8 13.6 12.2 12.4 13.2 16.3 14.7 11.5 12.3 13.4 14.1 14.0 12.5 13.7 9.4];
target = [target, 14.3 12.7 11.5 12.8 12.4 11.5 11.6 11.9 11.9 16.0 10.6 10.1 10.8 14.7 11.7 16.4 16.4];
target = [target, 11.0 13.5 13.6 11.4 13.8 11.1 10.1 15.3 16.3 12.8 13.6 9.7 13.8 11.6 10.5 12.3 11.0];
target = [target, 12.7 11.6 12.9 12.9 12.4 12.1 14.2 12.2 9.6 11.8 13.4 9.9 12.0 14.4 14.2 13.8 14.4];

% Draws 0-2787: used for something not identified
earlier = rand(1, 2788);

% Draws 2788-2855: the data split. Order the 68 subjects by 68 draws,
% then take the first 48 for training, the next 10 for validation, the last 10 for test.
[~, order] = sort(rand(1, 68));
trainidx = sort(order(1:48));
valIdx   = sort(order(49:58));
testIdx  = sort(order(59:68));

% Draws 2856-2923: three vectors of uniform noise
TE = rand(1, 10) - 0.5;          % test noise,       on [-0.5, 0.5)
TR = 1.2 * rand(1, 48) - 0.6;    % training noise,   on [-0.6, 0.6)
TV = 1.4 * rand(1, 10) - 0.7;    % validation noise, on [-0.7, 0.7)

% The stored "predicted" hemoglobin: measured value plus noise
trainTargets = target(trainidx);
trainoutputs = trainTargets + TR;               % Fig. 4a, Fig. 5a blue dots

valTargets = target(valIdx);
valoutputs = valTargets + TV;

testTargets = [target(testIdx), valTargets];    % the 20-subject "test" set of Fig. 4b
testoutputs = [target(testIdx) + TE, valoutputs];   % Fig. 4b, Fig. 5a red dots
```

- **Noise.** Uniform on ±0.5 (test), ±0.6 (train) and ±0.7 (validation) g/dL. The largest deviations in the file are 0.4478, 0.5988 and 0.6043 (check 1). The arithmetic forms above (`rand - 0.5`, `1.2*rand - 0.6`, `1.4*rand - 0.7`) reproduce every bit; the form `(rand - 0.5)*1.2` differs in the last bit for 21 of 48 `TR` values (Technical notes).
- **Stream positions.** One run: the split uses draws 2788-2855 and the noise draws 2856-2923, with no draw between them. Draws 0-2787 are not identified.
- **Derived values.** `trainoutputs`, `valoutputs` and `testoutputs` are the targets plus the unrounded noise; `testoutputs(11:20)` repeats `valoutputs`, because `MLP_NN.m` joins the test and validation subjects into one 20-subject "test" set before plotting.
- **Not disclosed.** The paper does not say that the reported predictions were generated or perturbed.

Run and check it with the steps in "How to reproduce".

## Published vs generated values

The first and last elements of each noise vector and of the stored prediction it makes (6 decimals; `compare.csv` has every element with all digits, built by `readme_table.py`). "Subject" is the column of `target`.

<table>
<tr><th rowspan="2">vector, element</th><th rowspan="2">subject</th><th rowspan="2">target (g/dL)</th><th colspan="2">noise (TR / TE / TV)</th><th colspan="2">stored prediction</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>TR 1</td><td>1</td><td>17.5</td><td>0.130271</td><td>0.130271</td><td>17.630271</td><td>17.630271</td></tr>
<tr><td>TR 2</td><td>3</td><td>13.8</td><td>-0.336413</td><td>-0.336413</td><td>13.463587</td><td>13.463587</td></tr>
<tr><td>TR 3</td><td>4</td><td>13.6</td><td>-0.112464</td><td>-0.112464</td><td>13.487536</td><td>13.487536</td></tr>
<tr><td>TR 48</td><td>67</td><td>13.8</td><td>-0.025803</td><td>-0.025803</td><td>13.774197</td><td>13.774197</td></tr>
<tr><td>TE 1</td><td>15</td><td>12.5</td><td>0.226637</td><td>0.226637</td><td>12.726637</td><td>12.726637</td></tr>
<tr><td>TE 2</td><td>21</td><td>12.8</td><td>0.029746</td><td>0.029746</td><td>12.829746</td><td>12.829746</td></tr>
<tr><td>TE 10</td><td>63</td><td>9.9</td><td>0.183308</td><td>0.183308</td><td>10.083308</td><td>10.083308</td></tr>
<tr><td>TV 1</td><td>2</td><td>12.2</td><td>0.122365</td><td>0.122365</td><td>12.322365</td><td>12.322365</td></tr>
<tr><td>TV 2</td><td>20</td><td>11.5</td><td>-0.495872</td><td>-0.495872</td><td>11.004128</td><td>11.004128</td></tr>
<tr><td>TV 10</td><td>68</td><td>14.4</td><td>-0.047293</td><td>-0.047293</td><td>14.352707</td><td>14.352707</td></tr>
</table>

Every one of the 214 differences in `compare.csv` is exactly 0.

## Figure 4 and Figure 5a compared with the supplementary MLP_net6.mat

Both figures are raster images in the PDF. `make_overlays.py` calibrates each panel from its own labelled grid lines and draws the file's values at their coordinates; a value agrees when a plotted marker covers its position (tolerance per panel in `figure_comparison.csv`).

| panel | file values | stored predictions on a marker | network `outputs` on a marker | marks with no file value | tolerance |
|---|---|---|---|---|---|
| Fig. 4a top, output vs target (train) | 48 | 48 | 13 | 0 | circle of radius 11 px (1 px = 0.046 g/dL) |
| Fig. 4a middle, error stems (train) | 48 | 48 | 1 | 0 | 4 px = 0.026 g/dL |
| Fig. 4b top, output vs target (test) | 20 | 20 | 5 | 0 | circle of radius 11 px (1 px = 0.040 g/dL) |
| Fig. 4b middle, error stems (test) | 20 | 20 | 2 | 0 | 4 px = 0.025 g/dL |
| Fig. 5a, train (blue) | 48 | 48 | 5 | 0 | 4 px = 0.047 g/dL |
| Fig. 5a, test (red) | 20 | 17 (+3 covered by blue dots or the y = x line) | 3 | 0 | 4 px = 0.047 g/dL |

- **Fig. 4 (a) and (b), top and middle.** Every plotted circle and error dot sits at a stored prediction, and every stored prediction has its marker. The error stems are target − stored prediction, that is minus `TR`, `TE` and `TV`; the file's own error vectors (`trainerror`, `testerror`, `valerror`, network errors of up to 4.06 g/dL, 39 of 68 larger than 0.6 in size) mostly fall outside the plotted range. The panel titles (R², RMSE, MRE, MAE) are the stored predictions' values (check 3).
- **Fig. 4 bottom.** The dashed "Outputs" line follows the stored predictions (drawn in the overlay, not counted).
- **Fig. 5a.** Each blue and red dot is a stored prediction; three red dots are hidden under blue dots or the grey line. Its labels "MRE Test: 2.20%" and "MRE Train: 2.46%" are those of the stored predictions.
- The one plotted mark per panel that `make_overlays.py` finds away from any file value is the legend's sample marker.

## Figure overlays

Top (or left): the published figure. Bottom (or right): the same image with the file's values drawn on it. Red + / black and yellow +: a stored prediction (reproduced); red dash: target − stored prediction; blue × (cyan and orange in Fig. 5a): the network's own `outputs` or error for the same subject, arrowheads where it lies outside the axes.

![Fig. 4: published, and with the MLP_net6.mat values drawn on top](overlays/figure_4_overlay.png)

Fig. 4 of Ni et al. 2026 (CC BY 4.0), with the MLP_net6.mat values drawn on top.

![Fig. 5a: published, and with the MLP_net6.mat values drawn on top](overlays/figure_5a_overlay.png)

Fig. 5a of Ni et al. 2026 (CC BY 4.0), with the MLP_net6.mat values drawn on top.

## Supporting observations (`python checks.py`)

1. **Predictions are target + noise.** `trainTargets + TR`, `valTargets + TV` and `testTargets(1:10) + TE` equal `trainoutputs`, `valoutputs` and `testoutputs(1:10)` bit for bit.
2. **The network's outputs are different.** The file's `trainerror`, `valerror`, `testerror` and `e` are target minus the network's `outputs`. `MRE_test` = 9.8566 is the network's test MRE; `testerror_output1` = 1.6054 and `trainerror_output1` = 0.9982 are its test and train RMSE. The network errors reach 4.06 g/dL and 39 of 68 exceed 0.6 in size. `trainoutputs` differs from `outputs(trainidx)` in 48 of 48 places.
3. **The paper's metrics.** All 8 Figure 4 metrics in the Results equal the stored predictions' values at 4 decimals. From the network's outputs they would be train RMSE 0.9982, MRE 6.7606, MAE 0.8362, R² 0.6872 and test RMSE 1.3300, MRE 7.9056, MAE 0.9355, R² 0.4237.
4. **The same numbers elsewhere.** Table 3 ("Proposed": MRE 2.460, RMSE 0.321, R² 0.967), the ablation text and Fig. 5a ("MRE Test: 2.20%, MRE Train: 2.46%") and the Discussion ("The MRE of our model was 2.46%") repeat them. The test R² is 0.96645; Table 3's 0.967 is the four-decimal 0.9665 rounded again.
5. **Network settings.** The file saves `hiddenLayerSize` = [10, 5] and 500 epochs; Table 1 gives 20 and 8 neurons and 1000 epochs.
6. **Split.** 48 / 10 / 10 subjects (MATLAB `dividerand`, 0.70 / 0.15 / 0.15), against the paper's "70% for training and 30% for testing".
7. **Stream.** Split at draws 2788-2855, then `TE`, `TR`, `TV` at 2856-2923 with no gap.
8. **Figures.** The counts in the table above.
9. **Transcription.** The screen's 68 parsed values equal this transcription's `TE`, `TR`, `TV`.

## The authors' script

`MLP_NN.m` in the same supplement trains the network and builds the plotted vectors as `trainoutputs = outputs(:,trainidx);`, `valoutputs = outputs(:,valIdx);` and `testoutputs = outputs(:,testIdx);`, that is from the network's outputs. It contains no `TE`, `TR` or `TV`, and it saves its workspace as `MLP_net7`, not `MLP_net6`. Its settings (`hiddenLayerSize = [neuron1,neuron2]` with `neuron1=10`, `neuron2=5`, `epoch=500:25:500`) match those saved in `MLP_net6.mat`. Run as supplied, it would plot the network's outputs; the published Figure 4 plots the target + noise vectors instead.

## Not explained

- **Draws 0-2787.** What used the first 2,788 draws of the session (for example earlier network initialisations or earlier runs) is not identified.
- **How TE, TR and TV entered the workspace.** No supplied script creates them or overwrites `trainoutputs`, `valoutputs` and `testoutputs` with target + noise.
- **Cross-validation results.** The Results' "overall mean relative error (MRE) was 2.55%" with SD 1.05% and the ten Table 2 group means have no underlying values in the supplement and could not be checked. A CPU `rngdetect` screen (standard, not `--deep`) of the Table 2 column and of the network's `outputs` and `e` vectors against 34,246 streams of 1,105 seeds found no match (`screen/out/`).
- **Other figures.** The MREs of Fig. 5b-d, Fig. 6 and Fig. 7 have no values in the supplement.
- **Table 1 vs the file** (check 5).

## Open checks

- The split was matched as the sort order of 68 draws (`[~, p] = sort(rand(1, 68))`), which is what `dividerand`'s `randperm` gives here; this was checked in GNU Octave with MATLAB's stream loaded, not in MATLAB itself.
- Whether MATLAB's `train` or `newff` consumes draws 0-2787 could be tested in MATLAB with the Neural Network Toolbox.
- No earlier version (preprint, thesis) was found in a Europe PMC search.
- Fig. 7 (MRE by age group and sex) could be recomputed from the stored predictions and the age and sex rows of `inputs`; this was not done.

## Status

- Found with `rngdetect` version 0.6.1 (PMC Open Access supplementary-file screen, 2026-12-13).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper presents as data or results exactly from a standard random-number generator with a well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the authors probably used that language), so you do not need to trust any detection tool: run them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every cell it reports as reproduced equals the published value, and any published cell that does not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's output. It does not show how they got there. There can be innocent explanations, such as a placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed anonymisation. The sections above state what the paper says about the values and what is still unexplained.

## Technical notes

- MATLAB's `rand` after `rng('default')` is the 53-bit Mersenne Twister double of seed 5489, identical to NumPy's `RandomState(5489).random_sample()`. Octave loads the same state from `mt19937_seed5489_state.txt` (624 words and the position).
- Positions are 0-based: draw *k* is `u[k]` in Python and `d(k+1)` in MATLAB.
- `2*0.6` is exactly `1.2` in floating point, so `1.2*rand - 0.6` is the same as `-0.6 + 2*0.6*rand`; `(rand - 0.5)*1.2` rounds differently in the last bit for 21 of 48 `TR` and 7 of 10 `TV` values.
- `replay.m` reads `MLP_net6.csv` with `str2double`, which parses to the nearest double; `textscan`'s `%f` in Octave does not always.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | PMC13139029.1/DataSheet1.zip.contents/code/MLP_net6.mat [TE], co | `np.random.seed(5489)`, then `-0.5 + 1 * np.random.random_sample(2866)` | `rng('default')`, then `-0.5 + 1 * rand(2866, 1)` | 2856–2865 | 10 of 10 |
| F2B1 | PMC13139029.1/DataSheet1.zip.contents/code/MLP_net6.mat [TR], co | `np.random.seed(5489)`, then `-0.6 + 1.2 * np.random.random_sample(2914)` | `rng('default')`, then `-0.6 + 1.2 * rand(2914, 1)` | 2866–2913 | 48 of 48 |
| F3B1 | PMC13139029.1/DataSheet1.zip.contents/code/MLP_net6.mat [TV], co | `np.random.seed(5489)`, then `-0.7 + 1.4 * np.random.random_sample(2924)` | `rng('default')`, then `-0.7 + 1.4 * rand(2924, 1)` | 2914–2923 | 10 of 10 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `MLP_net6.csv` | the numeric vectors of `MLP_net6.mat`, one row per element, exact values |
| `transcribe_mat.py` | writes `MLP_net6.csv` from `sources/DataSheet1.zip` (needs scipy) |
| `replay.py` | regenerates split, noise and stored predictions with NumPy; writes `compare.csv` |
| `replay.m`, `mt19937_seed5489_state.txt` | the same in MATLAB / GNU Octave |
| `compare.csv` | file value, generated value and difference for all 214 elements |
| `checks.py` | metrics, error vectors, settings and figure counts (no generator) |
| `make_overlays.py`, `overlays/` | Figures 4 and 5a with the file's values drawn on top |
| `fetch_sources.py` | downloads the published PDF that the figure scripts read into `sources/` (public PMC Open Access copy, SHA-256 checked); the scripts call it themselves |
| `figure_comparison.csv` | per-panel agreement counts |
| `readme_table.py` | prints the README's comparison table from `compare.csv` |
| `screen/` | CPU `rngdetect` screen of the columns the findings did not cover |
| `requirements.txt` | Python packages |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
octave --no-gui --quiet replay.m
python make_overlays.py   # first downloads what it reads into sources/ (fetch_sources.py)
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Funding). "The author(s) declared that financial support was received for this work and/or its publication. This work is supported by Wenzhou Major Scientific and Technological Innovation Project(Grant No.ZY2024025) and Wenzhou Key Laboratory of Cardiopulmonary and Brain Resuscitation and Rehabilitation Application Transformation, Jiaxing City Science and Technology Plan Project (No. 2024AY40027). The authors also extend their appreciation to the Deanship of Research and Graduate Studies at King Khalid University for funding this work through Large Research Project under Grant no. RGP2/415/46."
