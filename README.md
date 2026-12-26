# TomoDETR

TomoDETR locates particles in 3D cryo-electron tomograms. It learns from point annotations and refines its predictions across overlapping windows.

[**Interactive 3D demo**](https://jackbo04.github.io/TomoDETR/#crowded) · [Paper](https://openreview.net/forum?id=i45Kyug4G9) · [Quick start](#quick-start) · [Results](#results) · [BibTeX](CITATION.bib) · [中文说明](README.zh-CN.md)

<p align="center">
  <a href="https://jackbo04.github.io/TomoDETR/#crowded">
    <img src="docs/figures/ts-89-8.png" width="720" alt="The same crop in two views. DeepFinder merges four particles into one foreground and returns two unmatched centers. TomoDETR matches all four.">
  </a>
</p>

**Four particles, one connected region.** In this [CZII sample](site/assets/volume/PROVENANCE.md), the rings mark reference centers. DeepFinder’s two estimates (crosses) fall outside the 3 nm tolerance. TomoDETR’s four predictions (blue dots) all match. The counts describe this crop only.

<details>
<summary><strong>Watch the recorded predictions at each stage</strong></summary>

![Recorded stages, from the tomogram through local predictions to the refined centers](site/assets/stages/recorded-stages.gif)

The local detector finds all four particles and produces two extra predictions in this crop. After refinement and selection, the four correct picks remain. The animation switches between recorded outputs.

[Inspect three baseline pipelines in another region](https://jackbo04.github.io/TomoDETR/#native-traces) · [Figure provenance](site/assets/stages/PROVENANCE.md)

</details>

## How it works

1. **Detect locally.** A 3D detector predicts a set of continuous coordinates and particle classes for each window using point annotations.
2. **Refine across windows.** The Cross-Window Query Refiner (CWQR) lets neighboring candidates from overlapping windows exchange information. It adjusts their coordinates and class scores.
3. **Select centers.** Validation data sets the thresholds for selecting the final predictions. Each tomogram gets its own output files.

The six-class detector has 6,983,784 parameters. CWQR adds 468,506 parameters and 2.9% measured inference time in the [reported timing experiment](https://jackbo04.github.io/TomoDETR/#efficiency).

## Quick start

Use Python 3.10+ and PyTorch 2.3+ for your device. A CUDA-enabled installation is recommended for training.

```bash
git clone https://github.com/JackBo04/TomoDETR.git
cd TomoDETR
python -m pip install -e '.[test]'
python -m tomodetr --help
python -m pytest -q
```

The release includes code, configurations and selected examples. Supply your own data for training and evaluation. Pretrained checkpoints and full datasets are not bundled.

<details>
<summary><strong>Run the full workflow on synthetic data</strong></summary>

Use a new output directory. The [example](examples/smoke.py) creates small synthetic volumes and runs a shortened training schedule to check the pipeline. Its scores have no benchmark meaning.

```bash
python examples/smoke.py --device cpu --output outputs/smoke
```

</details>

<details>
<summary><strong>Train, calibrate and predict on CZII</strong></summary>

Prepare a JSON manifest with tomogram paths and point annotations (`z,y,x,class_id`). See [data preparation](docs/DATA.md) for coordinate conversion and dataset-specific formats. Start each run with new or empty output directories.

```bash
python -m tomodetr train-detector --config configs/czii.yaml \
  --manifest data.json --output outputs/detector --device cuda:0

python -m tomodetr export --config configs/czii.yaml \
  --manifest data.json --detector outputs/detector/latest.pt \
  --output cache --device cuda:0

python -m tomodetr train-cwqr --config configs/czii.yaml \
  --manifest data.json --cache cache --output outputs/cwqr --device cuda:0

python -m tomodetr calibrate --config configs/czii.yaml \
  --manifest data.json --cache cache --cwqr outputs/cwqr/latest.pt \
  --output outputs/calibration --device cuda:0

python -m tomodetr predict --config configs/czii.yaml \
  --manifest data.json --cache cache --cwqr outputs/cwqr/latest.pt \
  --calibration outputs/calibration/calibration.json \
  --output outputs/predictions --device cuda:0
```

Use [SHREC2021](configs/shrec.yaml) or [DeePiCt](configs/deepict.yaml) for the other benchmarks. To measure the detector alone, omit `--cwqr` during calibration and prediction and use separate output directories. See the [training guide](docs/GETTING_STARTED.md).

</details>

## Results

Cross-window refinement improved mean scores in all four settings. The largest paired gain was **6.09 F₁ points on SHREC2021**.

| Method | CZII weighted F₄ | SHREC2021 F₁ | DeePiCt VPP pooled F₁ | DeePiCt Defocus pooled F₁ |
|---|---:|---:|---:|---:|
| DeepETPicker | 60.13 | 92.06 ± 0.71 | 81.47 ± 5.73 | 80.04 ± 1.40 |
| DeepFinder | 51.65 | 79.59 ± 2.52 | 77.80 ± 8.24 | 77.25 ± 1.85 |
| OCTOPI | 66.61 | 85.40 ± 0.62 | 72.60 ± 17.75 | 72.33 ± 4.01 |
| TomoDETR w/o CWQR | 70.07 ± 0.40 | 86.99 ± 2.31 | 80.16 ± 5.25 | 79.08 ± 0.90 |
| **TomoDETR** | **72.92 ± 0.45** | **93.08 ± 0.16** | **82.34 ± 5.91** | **81.67 ± 0.56** |
| CWQR paired gain | +2.85 ± 0.18 | +6.09 ± 2.18 | +2.18 ± 0.73 | +2.58 ± 0.45 |

Scores are percentages. Gains are percentage points. Values show the mean ± sample standard deviation across three training seeds for CZII and SHREC2021 or three fixed splits for DeePiCt. External CZII baselines are single reproduced runs. Each dataset or imaging condition uses a separately trained model.

<details>
<summary><strong>What changes when we predict points instead of heatmaps?</strong></summary>

On CZII, both formulations used the same backbone, training data and update budget. This comparison isolates the detector before cross-window refinement.

| Formulation | Weighted F₄ |
|---|---:|
| Dense Gaussian heatmap + center extraction | 67.77 ± 0.54 |
| Direct point-set prediction | 70.07 ± 0.40 |
| Paired improvement | **+2.30 ± 0.15** |

</details>

## Repository guide

| Path | Contents |
| --- | --- |
| [tomodetr/](tomodetr/) | Local 3D detector, CWQR, losses, data handling, metrics and CLI |
| [configs/](configs/) | CZII, SHREC2021 and DeePiCt configurations |
| [examples/](examples/) | Manifest examples, coordinate conversion and a synthetic workflow |
| [tests/](tests/) | Model, evaluation, calibration and prediction checks |
| [docs/](docs/) | [Data preparation](docs/DATA.md), [paper alignment](docs/PAPER_ALIGNMENT.md) and [validation](docs/VALIDATION.md) |

## Citation and license

[Download the software citation](CITATION.bib) · [Project page](https://jackbo04.github.io/TomoDETR/) · [MIT license](LICENSE)

<details>
<summary><strong>Copy BibTeX</strong></summary>

```bibtex
@misc{zou2026tomodetr_software,
  title  = {{TomoDETR}: Point-Set Prediction with Cross-Window Refinement
            for {Cryo-ET} Particle Localization},
  author = {Huangbo Zou and Suyi Chen and Mengxue Wang and Yilai Li
            and Zhaoqian Wang and Haibin Ling},
  year   = {2026},
  note   = {Research software},
  url    = {https://github.com/JackBo04/TomoDETR}
}
```

</details>

Code and documentation are available under the MIT license. Scientific data retain their [original terms](site/assets/PROVENANCE.md). The comparison figure uses the recorded [foreground](site/assets/stages/surface.json) and [coordinates](site/assets/volume/scene.json) from sample TS_89_8.
