# ML Decision Checklist: From Data to Evaluation
# چک‌لیست تصمیم‌گیری (از داده تا ارزیابی)

## ۱. نوع مسئله را مشخص کن

- خروجی پیوسته است؟ → رگرسیون (LinearRegression، Ridge، ...) + معیار MSE/RMSE/R².
- خروجی دسته‌ای/برچسب است؟ → دسته‌بندی (LogisticRegression، KNN، Tree، SVM، ...) + معیار accuracy/F1/ROC-AUC.
- خروجی نداری (فقط می‌خواهی گروه‌بندی کنی)؟ → خوشه‌بندی (KMeans، Agglomerative، DBSCAN) + معیار Inertia/Silhouette.

## ۲. داده را بررسی کن

- NaN داری؟ → SimpleImputer (median برای عددی، most_frequent برای دسته‌ای).
- ستون دسته‌ای/متنی داری؟ → OneHotEncoder (یا OrdinalEncoder اگر ترتیبی است).
- ستون عددی داری؟ → StandardScaler (اگر مدل حساس به مقیاس است).
- هر دو نوع ستون داری؟ → ColumnTransformer (هر گروه مسیر خودش).
- فقط عددی و بدون NaN داری؟ → preprocessing لازم نیست (مگر scaler برای مدل حساس).

## ۳. مدل را انتخاب کن (بر اساس نوع مسئله و داده)

- رگرسیون: LinearRegression, Ridge, Lasso, RandomForestRegressor, GradientBoostingRegressor.
- دسته‌بندی: LogisticRegression, KNN, DecisionTreeClassifier, RandomForestClassifier, SVC, GradientBoostingClassifier.
- خوشه‌بندی: KMeans, AgglomerativeClustering, DBSCAN.

کدام مدل؟ اول ساده‌ترین را امتحان کن (LogisticRegression/LinearRegression)، بعد پیچیده‌تر. اگر داده غیرخطی است، درخت/جنگل/SVM.

## ۴. مدل حساس به مقیاس است؟

- حساس: Logistic, SVM, KNN, Neural Net, PCA → StandardScaler واجب.
- غیرحساس: Tree, Random Forest, XGBoost → StandardScaler لازم نیست.

## ۵. داده متوازن است؟

- متوازن: کاری لازم نیست.
- نامتوازن: یکی از این‌ها → class_weight='balanced' (ساده‌تر) یا SMOTE (داده‌ی مصنوعی). معیار: F1_macro یا Recall کلاس اقلیت (نه accuracy). stratify=y در train_test_split واجب.

## ۶. ارزیابی و انتخاب

- فقط می‌خواهم بدانم مدل چقدر خوب است → cross_val_score روی X_train (با cv=StratifiedKFold در نامتوازن).
- می‌خواهم بهترین پارامتر را پیدا کنم → GridSearchCV (فضای کوچک) یا RandomizedSearchCV (فضای بزرگ) روی X_train.
- ارزیابی نهایی روی داده‌ی دیده‌نشده → predict(X_test) فقط یک بار در آخر.
- مدل چندکلاسه است؟ → classification_report + roc_auc_score(multi_class='ovr').
- مدل دوکلاسه و نامتوازن؟ → classification_report + PR Curve (precision_recall_curve + average_precision_score) + threshold tuning.

## ۷. آستانه (فقط دوکلاسه)

- آستانه‌ی پیش‌فرض 0.5 → predict.
- می‌خواهی Recall کلاس اقلیت را بالا ببری؟ → آستانه را پایین بیاور (y_proba >= 0.3).
- آستانه را روی validation/train انتخاب کن، نه test.

## فلوچارت ذهنی (یک نگاه)

    داده
     ├─ نوع خروجی؟ → رگرسیون / دسته‌بندی / خوشه‌بندی
     ├─ NaN؟ → SimpleImputer
     ├─ ستون دسته‌ای؟ → OneHotEncoder
     ├─ هر دو نوع؟ → ColumnTransformer
     ├─ مدل حساس به مقیاس؟ → StandardScaler
     ├─ نامتوازن؟ → class_weight / SMOTE + stratify + F1_macro/Recall
     ├─ انتخاب پارامتر؟ → GridSearchCV / RandomizedSearchCV (روی train)
     ├─ ارزیابی کلی؟ → cross_val_score (روی train)
     ├─ ارزیابی نهایی؟ → predict(X_test) (یک بار، آخر)
     └─ دوکلاسه نامتوازن؟ → PR Curve + threshold tuning

## جدول سریع «کِی چه ابزاری؟»

| موقعیت | ابزار |
|---|---|
| NaN عددی | SimpleImputer(strategy='median') |
| NaN دسته‌ای | SimpleImputer(strategy='most_frequent') |
| ستون دسته‌ای | OneHotEncoder(handle_unknown='ignore') |
| ستون عددی + مدل حساس | StandardScaler |
| هر دو نوع ستون | ColumnTransformer |
| مدل + preprocessing | Pipeline |
| داده نامتوازن | class_weight='balanced' یا SMOTE |
| تقسیم نامتوازن | train_test_split(..., stratify=y) |
| ارزیابی پایدار | cross_val_score + StratifiedKFold |
| انتخاب پارامتر | GridSearchCV (کوچک) / RandomizedSearchCV (بزرگ) |
| معیار نامتوازن | scoring='f1_macro' یا recall |
| ارزیابی نهایی | predict(X_test) یک بار |
| منحنی ROC (دوطبقه) | roc_curve, roc_auc_score |
| منحنی PR (نامتوازن) | precision_recall_curve, average_precision_score |
| تنظیم آستانه | (y_proba >= thr).astype(int) |

## قانون طلایی

هر بار که شک کردی، از خودت بپرس:

1. خروجی من چیست؟ (پیوسته/دسته‌ای/بدون برچسب) → نوع مدل و معیار.
2. داده‌ام چه شکلی است؟ (NaN، دسته‌ای، مقیاس) → preprocessing.
3. متوازن است؟ → class_weight/SMOTE و معیار.
4. در چه مرحله‌ای هستم؟ (انتخاب پارامتر / ارزیابی کلی / ارزیابی نهایی) → GridSearch / cross_val_score / predict.

و مهم‌تر از همه: این‌ها را حفظ نکن؛ یک بار روی کاغذ بنویس و کنار دستت بگذار. در پروژه‌های واقعی، حتی حرفه‌ای‌ها هم به این چک‌لیست نگاه می‌کنند.