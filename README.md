# HTX xData Technical Test – HDB resale prices

Analysis of Singapore HDB resale prices (Jan 1990 – Sep 2020) for the HTX xData Data Scientist technical test. The repository has one notebook per task group:

| Notebook | Tasks | What it covers |
| --- | --- | --- |
| `notebooks/1_model_prediction.ipynb` | Model Prediction I and II | Data cleaning, exploratory analysis, a baseline plus Ridge, random forest and LightGBM on two time windows, SHAP drivers, strategies to curb resale price inflation (Task I); considerations for building the model in-house for users (Task II) |
| `notebooks/2_link_analysis.ipynb` | Link Analysis I, II and III (bonus) | A k-nearest-neighbour similarity graph of 80,374 listings (Jan 2017 – Sep 2020) and its components (Task I); Louvain community detection and PageRank (Task II); a GraphSAGE graph neural network for price prediction (Task III) |

Everything runs on a CPU. No GPU is needed or used.

## Repository structure

```
technical-test/
├── data/
│   ├── raw/HDB/            # the five HDB resale price CSV files (included)
│   └── processed/          # cleaned data, created when notebook 1 runs (not committed)
├── notebooks/
│   ├── 1_model_prediction.ipynb
│   └── 2_link_analysis.ipynb
├── outputs/
│   └── figures/            # charts saved by the notebooks
├── slides/                 # presentation slides (PDF)
├── src/
│   ├── __init__.py
│   ├── cleaning.py         # loading, cleaning and remaining-lease calculation
│   ├── modelling.py        # time windows, models, metrics, tuning
│   └── graph.py            # listing features, kNN graph construction, component summary
├── requirements.txt
└── README.md
```

The notebooks call the functions in `src/`, so cleaning and modelling logic is shared and lives in one place.

## Requirements

- **Python 3.12** (developed and tested on 3.12.10)
- Windows, macOS or Linux
- About 1 GB of free disk space for the virtual environment, most of it PyTorch

All library versions are pinned in `requirements.txt`. It includes an extra package index so that pip installs the CPU-only build of PyTorch, which is much smaller than the GPU build.

## Setup

Run these commands from the repository root.

**1. Clone the repository**

```bash
git clone https://github.com/nahpaign/technical-test.git
cd technical-test
```

**2. Create and activate a virtual environment**

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**3. Install the libraries**

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**4. Check the installation (optional)**

```bash
python -c "import pandas, lightgbm, networkx, torch; print('OK', torch.__version__, 'GPU in use:', torch.cuda.is_available())"
```

This should print `OK 2.16.0+cpu GPU in use: False`.

## Running the notebooks

1. Start Jupyter from the repository root with the virtual environment active:

   ```bash
   jupyter notebook
   ```

   Or open the folder in VS Code and select the `.venv` interpreter as the notebook kernel.

2. Open each notebook in `notebooks/` and run all cells in order (**Kernel → Restart & Run All** in Jupyter, or **Run All** in VS Code).

The two notebooks are independent: each loads and cleans the raw data itself, so they can be run in either order. Running notebook 1 first also saves the cleaned dataset to `data/processed/hdb_resale_clean.csv`.

**Approximate run times on a laptop CPU**

| Notebook | Run time | Slowest steps |
| --- | --- | --- |
| `1_model_prediction` | about 10 minutes | Random forest, LightGBM tuning (time-ordered cross-validation) |
| `2_link_analysis` | about 60 minutes | GraphSAGE training (Task III, about 50 minutes: 4 model versions × 3 seeds); Louvain runs |

For a quicker check of Task III, set `SEEDS = [42]` in its first code cell. This trains each model once and cuts Task III to about 15–20 minutes.

To run a notebook from the terminal instead (this also checks that every cell runs without errors):

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/1_model_prediction.ipynb
```

## Outputs

- Charts are saved to `outputs/figures/`: `01`–`17` (including `16b`) from notebook 1, and `la_00`–`la_10` (including `la_00b` and `la_00c`) from notebook 2.
- The cleaned dataset is written to `data/processed/` (excluded from git, as it is recreated on each run).

## Reproducibility

- **Fixed random seeds** for all models, graph algorithms and samples (seed 42; the Task III neural networks use seeds 42, 43 and 44 and report the mean and standard deviation).
- **Pinned library versions** in `requirements.txt`.
- **Time-based evaluation:** models are always tested on later months than they are trained on, so results reflect how a model would be used in practice.
- **CPU only:** the code never moves data or models to a GPU, so results do not depend on hardware.

Small differences in the last decimal place can occur across machines, because nearest-neighbour ties and multi-threaded CPU arithmetic may resolve slightly differently. These do not change any finding.

## Troubleshooting

- **PowerShell won't run `Activate.ps1`** ("running scripts is disabled"): allow scripts for the current window only, then activate again:

  ```powershell
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
  ```

- **`py -3.12` is not found:** install Python 3.12 from python.org, or use the full path to a Python 3.12 executable.
- **The notebook can't find `src`:** open and run the notebooks from inside the repository. They locate the repository root automatically whether the working folder is the root or `notebooks/`.
- **Wrong kernel:** if imports fail inside Jupyter or VS Code, check that the notebook kernel is the `.venv` interpreter, not a system Python.

## Data

HDB resale flat prices from [data.gov.sg](https://data.gov.sg), as provided with the test: five CSV files covering January 1990 to September 2020 (826,581 transactions). The files are included in `data/raw/HDB/` so the notebooks run without any download.