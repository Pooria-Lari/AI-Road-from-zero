from pathlib import Path
import pandas as pd

data_dir = Path(__file__).parent / "Dataset"

for file in data_dir.glob("*.csv"):
    print("\n=====", file.name, "=====")   # اول اسم، بعد خواندن

    try:
        df = pd.read_csv(file, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        print("(utf-8 نبود، با cp1252 خوانده شد)")
        df = pd.read_csv(file, encoding="cp1252", low_memory=False)

    print("shape:", df.shape)
    print(df.head())
    print(df.dtypes.value_counts())
    print("missing:", df.isna().sum().sum())
