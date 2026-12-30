from . import scratch

CHOICES = ["Manual", "scikit-learn"]
current = "Manual"


def models(task, k):
    if current == "Manual":
        return scratch.models(task, k)
    try:
        from . import sklearn_models
    except ImportError:
        raise ValueError("Install it first: pip install scikit-learn")
    zoo = sklearn_models.models(task, k)
    for model in zoo.values():
        model.classify = task == "classification"
    return zoo
