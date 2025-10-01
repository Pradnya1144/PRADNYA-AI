# TwinDrugX: Phase-1 Prototype

TwinDrugX is a **digital twin drug discovery system**.  
This Phase-1 prototype integrates a drug dataset and applies **clustering + visualization** to group drugs by chemical similarity.

## Features
- Preprocessing and cleaning of drug dataset
- Clustering (KMeans) to group drugs into similarity clusters
- PCA visualization of drug clusters
- Distribution plots of molecular descriptors

## Project Structure
- `data/` → input dataset
- `src/` → preprocessing, clustering, visualization scripts
- `results/` → output CSV + plots
- `notebooks/` → interactive Jupyter notebooks
- `requirements.txt` → dependencies

## How to Run
```bash
pip install -r requirements.txt
python src/preprocess.py
python src/clustering.py
python src/visualize.py
