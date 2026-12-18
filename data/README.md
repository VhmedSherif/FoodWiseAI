# Data sources (not included in this repository)

The notebooks read the raw files directly from Google Drive after mounting Drive in Google Colab. No raw dataset is stored in this repository or downloaded into the local workspace.

## Drive structure inspected

```text
FoodWiseAI/
└── data/
    └── raw/                         # folder ID: 1lYcUzUw8lhyCY_KZDY6BsOT7XjDTSFFc
        ├── m5/                      # folder ID: 1QByKxyV-OQ9yKDW-GopkTBsazBoaOLNr
        │   ├── calendar.csv
        │   ├── sales_train_evaluation.csv
        │   ├── sales_train_validation.csv
        │   ├── sell_prices.csv
        │   └── sample_submission.csv
        └── fruits/                  # folder ID: 1yQN_2R_ZaVY8cMHiCbDIXdnjHW8F-2Vd
            └── bdd69gyhv8-1/
                ├── Original Image.zip
                └── Augmented Image.zip
```

Drive folder: https://drive.google.com/drive/folders/1lYcUzUw8lhyCY_KZDY6BsOT7XjDTSFFc

## M5 Forecasting — Accuracy (Walmart)

- `sales_train_evaluation.csv` is the default sales file because it contains the longest available daily history.
- `calendar.csv` supplies dates, weekdays, months, events, and state-specific SNAP indicators.
- `sell_prices.csv` supplies weekly item-store prices and is read in chunks.
- EDA uses full-data totals for state/store/category comparisons and a reproducible representative sample for long-format daily analysis.
- ML uses two item series per store-category, aggregated to weekly item-store sales for fast Colab training.

M5 competition information: https://www.kaggle.com/competitions/m5-forecasting-accuracy

## Fresh and Rotten Fruits

- Source: Nusrat Sultana, Musfika Jahan, and Mohammad Shorif Uddin (2022), *Fresh and Rotten Fruits Dataset for Machine-Based Evaluation of Fruit Quality*, Mendeley Data V1.
- DOI: https://doi.org/10.17632/bdd69gyhv8.1
- The source describes 3,200 original images in 16 classes (eight fruits × Fresh/Rotten) and 12,335 separately augmented images.
- **Only `Original Image.zip` is used.** `Augmented Image.zip` is deliberately ignored so original images can be split into train/validation/test before any new augmentation.
- Images are read from the ZIP on mounted Drive; the notebooks do not extract the raw image archive into the repository.

If Colab cannot see the folder, open the Drive folder, add a shortcut to **My Drive**, and rerun the mount cell. The notebooks search under `/content/drive` for the required filenames.
