from pathlib import Path
import pandas as pd

data_dir = Path(__file__).parent / "Dataset"

# اسم فایل‌ها برعکس است
train = pd.read_csv(data_dir / "UNSW_NB15_testing-set.csv", encoding="utf-8-sig")
test = pd.read_csv(data_dir / "UNSW_NB15_training-set.csv", encoding="utf-8-sig")

for name, df in [("train", train), ("test", test)]:
    print("\n=====", name, df.shape, "=====")
    print(df["label"].value_counts(normalize=True))
    print(df["attack_cat"].value_counts())

print(train.select_dtypes(exclude="number").nunique())