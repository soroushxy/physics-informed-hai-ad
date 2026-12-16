# HAI 23.05 Dataset Placement & Preprocessing

Raw CSVs, processed `.npy` arrays, and trained checkpoints are intentionally excluded from Git (`data/raw/**`, `data/processed/**`, `checkpoints/`).

## 1. Download HAI 23.05
Obtain the **HAI 23.05 (HIL-based Augmented ICS)** dataset from the official repository:
- https://github.com/icsdataset/hai/tree/master/hai-23.05

Place the raw CSV files under `data/raw/hai-23.05/`:
```text
data/raw/hai-23.05/
├── hai-train1.csv
├── hai-train2.csv
├── hai-train3.csv
├── hai-train4.csv
├── hai-test1.csv
├── hai-test2.csv
├── label-test1.csv
└── label-test2.csv
```

## 2. Generate Processed & Physics Features
Run the preprocessing and physics-feature extraction notebooks in order from the repository root:
1. `notebooks/00_exploration_and_preprocessing/00_data_preprocessing.ipynb` — generates `data/processed/{train,test,labels,timestamps,scaler}/`.
2. `notebooks/v2_physics_hybrid/05_physics_features_extraction.ipynb` — generates the 41-feature physics arrays in `data/processed/physics/`.
