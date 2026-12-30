from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

data_dir = Path(__file__).parent / "Dataset"
train = pd.read_csv(data_dir / "UNSW_NB15_testing-set.csv", encoding="utf-8-sig")
test = pd.read_csv(data_dir / "UNSW_NB15_training-set.csv", encoding="utf-8-sig")

drop_cols = ["id", "attack_cat", "label"]
X_train, y_train = train.drop(columns=drop_cols), train["label"]
X_test, y_test = test.drop(columns=drop_cols), test["label"]

cat_cols = ["proto", "service", "state"]
num_cols = [c for c in X_train.columns if c not in cat_cols]

preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", StandardScaler(), num_cols),
])

A = preprocess.fit_transform(X_train)
B = preprocess.transform(X_test)

print("before:", X_train.shape, X_test.shape)
print("after: ", A.shape, B.shape)