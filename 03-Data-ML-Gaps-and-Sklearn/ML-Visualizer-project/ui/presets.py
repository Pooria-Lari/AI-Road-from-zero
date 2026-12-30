LEVELS = ["Simple", "Balanced", "Complex"]


def table(keys, *rows):
    return {level: dict(zip(keys.split(), row)) for level, row in zip(LEVELS, rows)}


GD = "optimizer lr epochs"
PRESETS = {
    "Linear Regression": table(GD, ("GD", .1, 300), ("GD", .05, 1000), ("GD", .02, 5000)),
    "Ridge Regression": table("optimizer lr epochs alpha", ("GD", .05, 1000, 5),
                              ("GD", .05, 1000, 1), ("GD", .02, 3000, .01)),
    "Polynomial Regression": table("optimizer lr epochs special", ("Momentum", .02, 1000, 2),
                                   ("Momentum", .02, 3000, 4), ("Momentum", .02, 8000, 7)),
    "Logistic Regression": table(GD, ("GD", .5, 300), ("GD", .1, 2000), ("GD", .1, 5000)),
    "Neural Network (MLP)": table("optimizer lr epochs special", ("Adam", .05, 500, 4),
                                  ("Adam", .03, 1500, 8), ("Adam", .02, 4000, 16)),
    "K-Means": table("special lr epochs", (2, .1, 100), (3, .1, 100), (5, .1, 200)),
    "KNN": table("special", (15,), (5,), (1,)),
    "Decision Tree": table("special", (2,), (4,), (8,)),
    "SVM": table("alpha", (.1,), (1,), (100,)),
    "Random Forest": table("special", (1,), (3,), (10,)),
    "Gradient Boosting": table("special", (2,), (5,), (10,)),
}
