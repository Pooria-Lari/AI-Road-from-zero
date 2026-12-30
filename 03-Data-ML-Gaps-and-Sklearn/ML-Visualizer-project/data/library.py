import numpy as np

sin, cos, exp, log, pi, ab = np.sin, np.cos, np.exp, np.log, np.pi, np.abs

# name: (x_min, x_max, function, noise)
REG = {
    "house_price": (40, 200, lambda x: 3 * x + 50, 30),
    "salary_experience": (0, 20, lambda x: 4 * x + 20, 6),
    "study_score": (0, 10, lambda x: 20 / (1 + exp(5 - x)) * 4 + 10, 5),
    "car_value_age": (0, 15, lambda x: 100 * exp(-0.2 * x), 4),
    "ad_sales_saturation": (0, 50, lambda x: 30 * log(x + 1), 6),
    "temperature_energy": (-5, 40, lambda x: 0.15 * (x - 18) ** 2 + 20, 5),
    "projectile": (0, 10, lambda x: 50 * x - 4.9 * x**2, 5),
    "cubic": (-4, 4, lambda x: x**3 - 6 * x, 4),
    "quartic": (-3, 3, lambda x: x**4 - 5 * x**2, 3),
    "daily_cycle": (0, 24, lambda x: 8 * sin(2 * pi * x / 24) + 20, 1),
    "damped_wave": (0, 15, lambda x: 20 * exp(-0.2 * x) * cos(2 * x), 1),
    "trend_season": (0, 20, lambda x: 2 * x + 6 * sin(x), 2),
    "step_function": (0, 10, lambda x: 10 * np.floor(x / 2), 2),
    "v_shape": (-10, 10, lambda x: 3 * ab(x), 3),
    "square_root": (0, 100, lambda x: 5 * np.sqrt(x), 3),
    "piecewise": (0, 10, lambda x: np.where(x < 5, 4 * x, 40 - 4 * x), 2),
    "weak_signal": (0, 10, lambda x: x, 8),
    "negative_trend": (0, 30, lambda x: 90 - 2.5 * x, 5),
}


def regression(lo, hi, f, noise, seed):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(lo, hi, 100))
    return x[:, None], f(x) + rng.normal(0, noise, 100)


# name: (rule(a, b) -> class, fraction of flipped labels); a, b are in [-3, 3]
CLS = {
    "xor": (lambda a, b: a * b > 0, 0),
    "circle": (lambda a, b: a**2 + b**2 < 4, 0),
    "ring": (lambda a, b: ab(a**2 + b**2 - 4) < 2, 0),
    "diagonal": (lambda a, b: a + b > 0, 0),
    "noisy_diagonal": (lambda a, b: a - b > 0, 0.12),
    "vertical_bands": (lambda a, b: sin(1.5 * a) > 0, 0),
    "checkerboard": (lambda a, b: (np.floor(a / 1.5) + np.floor(b / 1.5)) % 2 == 0, 0),
    "sine_boundary": (lambda a, b: b > 1.5 * sin(2 * a), 0),
    "parabola_boundary": (lambda a, b: b > a**2 - 2, 0),
    "square_inside": (lambda a, b: (ab(a) < 1.5) & (ab(b) < 1.5), 0),
    "diamond": (lambda a, b: ab(a) + ab(b) < 2.8, 0),
    "spiral": (lambda a, b: sin(np.arctan2(b, a) + 2.5 * np.hypot(a, b)) > 0, 0),
    "imbalanced": (lambda a, b: a + b > 2.8, 0),
    "noisy_circle": (lambda a, b: a**2 + b**2 < 4, 0.1),
}


def classification(rule, flip, seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, (150, 2))
    y = rule(X[:, 0], X[:, 1]) ^ (rng.random(150) < flip)
    return X, y.astype(float)


# name: (centers, spread)
CLU = {
    "two_groups": ([(-3, 0), (3, 0)], 0.8),
    "four_corners": ([(-4, -4), (-4, 4), (4, -4), (4, 4)], 0.9),
    "five_groups": ([(-5, 0), (0, 5), (5, 0), (0, -5), (0, 0)], 0.8),
    "overlapping": ([(-1, 0), (1, 0), (0, 1.7)], 0.8),
    "stretched_line": ([(-6, -3), (0, 0), (6, 3)], 1.2),
    "tight_clusters": ([(-2, 2), (2, 2), (0, -2)], 0.25),
}


def clustering(centers, spread, seed):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(c, spread, (40, 2)) for c in centers])
    return X, np.zeros(len(X))


LIBRARY = {}
for prefix, table, maker in [("reg", REG, regression), ("cls", CLS, classification),
                             ("clu", CLU, clustering)]:
    for name, spec in table.items():
        LIBRARY[f"{prefix}_{name}"] = lambda seed, s=spec, m=maker: m(*s, seed)
