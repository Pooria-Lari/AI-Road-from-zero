from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

# ---------- 1. خواندن داده (اسم فایل‌ها برعکس است) ----------
data_dir = Path(__file__).parent / "Dataset"
train = pd.read_csv(data_dir / "UNSW_NB15_testing-set.csv", encoding="utf-8-sig")
test = pd.read_csv(data_dir / "UNSW_NB15_training-set.csv", encoding="utf-8-sig")

# ---------- 2. جدا کردن ورودی و خروجی ----------
drop_cols = ["id", "attack_cat", "label"]
X_train, y_train = train.drop(columns=drop_cols), train["label"]
X_test, y_test = test.drop(columns=drop_cols), test["label"]

# ---------- 3. پیش‌پردازش ----------
cat_cols = ["proto", "service", "state"]

preprocess = ColumnTransformer(
    [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols)],
    remainder="passthrough",
)

# ---------- 4. مدل ----------
model = Pipeline([
    ("prep", preprocess),
    ("clf", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
])

model.fit(X_train, y_train)
pred = model.predict(X_test)

# ---------- 5. ارزیابی ----------
cm = confusion_matrix(y_test, pred)
print(cm)
print(classification_report(y_test, pred, digits=3))

# ---------- 6. تحلیل خطا ----------
rates = pd.Series(pred, index=test.index).groupby(test["attack_cat"]).mean()
print("\nShare predicted as attack:")
print(rates.sort_values())

importance = pd.Series(
    model.named_steps["clf"].feature_importances_,
    index=model.named_steps["prep"].get_feature_names_out(),
)
print("\nTop features:")
print(importance.nlargest(8))