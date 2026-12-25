# ML Pipeline Decision Guide
# ترتیب تصمیم‌گیری (قانون کلی)

همیشه از خودت این سوال‌ها را به ترتیب بپرس:

## قدم ۱: داده‌ی من چه شکلی است؟

- ستون عددی داری؟ → StandardScaler (برای مدل‌های حساس به مقیاس مثل Logistic, SVM, KNN).
- ستون دسته‌ای/متنی داری؟ → OneHotEncoder (یا OrdinalEncoder اگر ترتیبی است).
- NaN داری؟ → SimpleImputer.
- هر دو نوع ستون داری؟ → ColumnTransformer (هر گروه مسیر خودش).

قانون: این‌ها همیشه باید باشند (مگر اینکه داده‌ات از قبل تمیز و همه عددی باشد). پس این تصمیم نیست، پیش‌فرض است.

## قدم ۲: خروجی من چیست؟

- پیوسته (رگرسیون) → LinearRegression، Ridge، ... + معیار MSE/RMSE/R².
- دسته‌ای (دسته‌بندی) → LogisticRegression، KNN، DecisionTree، SVM، ... + معیار accuracy/F1/ROC-AUC.

قانون: نوع خروجی، نوع مدل و معیار را تعیین می‌کند.

## قدم ۳: داده‌ی من متوازن است؟

- بله → class_weight و SMOTE لازم نیست.
- نه (نامتوازن) → یکی از این‌ها: class_weight='balanced' (ساده‌تر) یا SMOTE (داده‌ی مصنوعی) یا هر دو. معیار: F1_macro یا Recall کلاس اقلیت (نه accuracy).

قانون: فقط اگر نامتوازن بود، سراغ این‌ها برو.

## قدم ۴: مدل من چقدر حساس به مقیاس است؟

- حساس (Logistic, SVM, KNN, Neural Net) → StandardScaler واجب.
- غیرحساس (Tree, Random Forest, XGBoost) → StandardScaler لازم نیست (ولی ضرری هم ندارد).

قانون: برای مدل‌های فاصله‌محور/گرادیانی، مقیاس‌بندی کن؛ برای درختی، لازم نیست.

## قدم ۵: چطور ارزیابی/انتخاب کنم؟

- فقط می‌خواهم بدانم مدل چقدر خوب است → cross_val_score (روی train).
- می‌خواهم بهترین پارامتر را پیدا کنم → GridSearchCV (روی train).
- ارزیابی نهایی روی داده‌ی دیده‌نشده → predict(X_test) (فقط یک بار، در آخر).

قانون: همیشه X_test را برای ارزیابی نهایی کنار بگذار. cross_val_score و GridSearchCV روی X_train کار می‌کنند.

## خلاصه در یک فلوچارت ذهنی

    داده
     │
     ├─ NaN دارد؟ → SimpleImputer
     ├─ ستون دسته‌ای دارد؟ → OneHotEncoder
     ├─ ستون عددی دارد و مدل حساس است؟ → StandardScaler
     ├─ هر دو نوع ستون؟ → ColumnTransformer
     │
     ├─ خروجی پیوسته؟ → رگرسیون + MSE/R²
     ├─ خروجی دسته‌ای؟ → دسته‌بندی + F1/ROC-AUC
     │
     ├─ نامتوازن؟ → class_weight یا SMOTE (فقط روی train)
     │
     ├─ انتخاب پارامتر؟ → GridSearchCV روی X_train
     ├─ ارزیابی کلی؟ → cross_val_score روی X_train
     └─ ارزیابی نهایی؟ → predict(X_test) یک بار

## نکته‌ی مهم: این‌ها «تصمیم» نیستند، «پیش‌فرض» هستند

خیلی از این‌ها همیشه باید باشند:

- SimpleImputer اگر NaN داری.
- OneHotEncoder اگر ستون دسته‌ای داری.
- ColumnTransformer اگر هر دو نوع داری.
- StandardScaler اگر مدل حساس به مقیاس است.
- train_test_split همیشه (برای ارزیابی نهایی).
- StratifiedKFold همیشه در داده‌ی نامتوازن (برای cross-validation).

پس این‌ها را همیشه انجام بده؛ تصمیم واقعی فقط این‌هاست:

1. کدام مدل؟ (بر اساس نوع خروجی و داده)
2. نامتوازن است؟ → class_weight یا SMOTE
3. چه معیاری؟ (بر اساس اولویت کسب‌وکار: accuracy/F1/recall/AUC)
4. چه پارامترهایی را tune کنم؟ (با GridSearchCV)