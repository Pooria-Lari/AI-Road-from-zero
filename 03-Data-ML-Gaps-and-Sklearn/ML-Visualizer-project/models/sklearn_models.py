from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def models(task, k):
    if task == "classification":
        return {
            "Baseline": DummyClassifier(),
            "Logistic Regression": LogisticRegression(max_iter=2000),
            "Naive Bayes": GaussianNB(),
            "KNN": KNeighborsClassifier(k),
            "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=0),
            "SVM (RBF)": SVC(C=10),
            "Random Forest": RandomForestClassifier(30, max_depth=8, random_state=0),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=50, random_state=0),
        }
    return {
        "Baseline": DummyRegressor(),
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(),
        "Lasso": Lasso(alpha=0.1),
        "KNN": KNeighborsRegressor(k),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=0),
        "SVR (RBF)": TransformedTargetRegressor(SVR(C=10), transformer=StandardScaler()),
        "Random Forest": RandomForestRegressor(30, max_depth=8, random_state=0),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=50, random_state=0),
    }
