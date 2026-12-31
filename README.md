# AI-Road-from-zero

My structured, hands-on path from zero Python to Machine Learning / AI Engineering.
Every folder is a stage of the roadmap: course notebooks, practice, from-scratch implementations, and projects, committed as I go.

> **Goal:** become job-ready as a Machine Learning / AI Engineer.
> **Approach:** fewer courses, more projects. Each stage ends with something I built, not just something I watched.

---

## Progress

| Stage | Folder | Status |
|---|---|---|
| 1. Python fundamentals, OOP, data libraries (NumPy, pandas, Matplotlib, Seaborn) | [`01-Basic-Python`](01-Basic-Python) | Done |
| 2. Classical ML: regression, classification, clustering, recommender systems | [`02-Classic-Machine-Learning`](02-Classic-Machine-Learning) | Done |
| 3. scikit-learn in depth: pipelines, evaluation, feature engineering, ML from scratch, end-to-end projects | [`03-Data-ML-Gaps-and-Sklearn`](03-Data-ML-Gaps-and-Sklearn) | Done |
| 4. Deep Learning (PyTorch): MLP, CNN, transfer learning, RNN/LSTM, Transformers | [`04-Deep-Learning`](04-Deep-Learning) | In progress |
| 5. MLOps: FastAPI, Docker, experiment tracking, deployment | planned | Planned |
| 6. LLMs and RAG | planned | Planned |

SQL is being learned in parallel.

---

## Repository structure

```
AI-Road-from-zero/
├── 01-Basic-Python/
│   ├── Deitel-book/              exercises from the Deitel Python book
│   ├── Jadi-Course/              Python course notebooks: data structures, functions, OOP,
│   │                             decorators and generators, libraries (NumPy, pandas,
│   │                             Matplotlib, Seaborn, RegEx), web scraping, JSON and API
│   ├── LeetCode-Problems/        algorithm practice
│   └── Projects/                 Attendance system, Tic-Tac-Toe
│
├── 02-Classic-Machine-Learning/
│   └── Jadi-Course/              regression, classification, clustering, recommender systems
│
├── 03-Data-ML-Gaps-and-Sklearn/
│   ├── Scikit-learn-Mastery/
│   │   ├── 01-Pipeline-and-Preprocessing/    Pipeline, ColumnTransformer, imputers, scalers, encoders, leakage
│   │   ├── 02-Evaluation-and-CV/             cross-validation, GridSearchCV, imbalance handling, thresholds
│   │   ├── 03-Feature-Engineering/           feature selection and importance
│   │   └── 04-From-Scratch-NumPy/            linear and logistic regression with gradient descent
│   ├── Projects/
│   │   ├── End-to-End/                       churn prediction workflow (small practice dataset)
│   │   ├── IDS-Project/                      network intrusion detection on UNSW-NB15
│   │   └── Workflow/                         reusable ML workflow notebook
│   ├── ML-Pipeline-Decision-Guide.md         my decision guide for building pipelines
│   └── ML-Decision-Checklist-From-Data-to-Evaluation.md
│
└── 04-Deep-Learning/                         in progress
```

---

## Featured projects

| Project | What it is |
|---|---|
| [**ML-Visualizer**](https://github.com/Pooria-Lari/ML-Visualizer) | A desktop app (Python and Tkinter) that trains and visualizes 12 ML models. Most models are implemented from scratch with NumPy (decision trees, random forest, gradient boosting, SVM, MLP, Lasso, and more). |
| [**IDS-Project**](https://github.com/Pooria-Lari/IDS-Project) | Machine-learning network intrusion detection on UNSW-NB15: leakage-aware preprocessing, class-imbalance handling, per-attack-type error analysis, and an honest limitations section. |

Both live in their own repositories. The copies inside this repo are early working versions.

---
## Achievements

Verified certificates from Maktabkhooneh, earned while following this roadmap.

| | |
|---|---|
| <a href="https://maktabkhooneh.org/certificates/MK-O13ZU2/?lang=en"><img src="Assets/certificates/Pooria Lari-MK-5PSAGB.png" alt="Certificate 1" width="420"></a> | <a href="https://maktabkhooneh.org/certificates/MK-5PSAGB/?lang=en"><img src="Assets/certificates/Pooria Lari-MK-O13ZU2.png" alt="Certificate 2" width="420"></a> |
| **Advanced Python Programming**<br>Mr. Jadi Mirmirani · 6 hours · 12/19/2026<br>[Verify certificate](https://maktabkhooneh.org/certificates/MK-5PSAGB/?lang=en) | **Machine Learning with Python**<br>Mr. Jadi Mirmirani · 13 hours · 12/22/2026<br>[Verify certificate](https://maktabkhooneh.org/certificates/MK-O13ZU2/?lang=en) |

---

## What I practice at each stage

- **Python and data tools:** clean, modular code, OOP, NumPy vectorization, pandas (groupby, merge, time series), plotting for EDA.
- **Classical ML:** choosing models, avoiding data leakage, cross-validation, hyperparameter tuning, imbalanced data, threshold tuning, interpreting results.
- **From scratch:** gradient descent, backpropagation, and core models in plain NumPy, to understand what the libraries do.
- **Engineering habits:** every stage ends with a project, a README, and commits in GitHub.

---

## Tech stack

Python, NumPy, pandas, Matplotlib, Seaborn, scikit-learn, imbalanced-learn, SciPy, Jupyter, Tkinter. PyTorch is next.

---

## How to run

```bash
git clone https://github.com/Pooria-Lari/AI-Road-from-zero.git
cd AI-Road-from-zero
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn scipy jupyter
jupyter notebook
```

Some notebooks load datasets from their local `Assets/` or `Data/` folders. Large datasets (for example UNSW-NB15) are not stored in the repository; each project README says where to download them.

---
## Resources

What I learned from, and how I used each one.

### Books
| Book                                                               | What I used it for |
|--------------------------------------------------------------------|---|
| Python for Programmers by Paul Deitel, Harvey Deitel                                         | [...] |
| Hands-On Machine Learning, 2nd Edition By Aurélien Géron           | [...] |
| Deep Learning by Ian Goodfellow, Yoshua Bengio and Aaron Courville | [...] |
| AI Engineering by Chip Huyen                                       | [...] |

### Maktabkhooneh


### AI assistants
I used Claude and DeepSeek as study partners alongside the books and courses.

---

## Notes and credits

- Notebooks under `Jadi-Course` and `Deitel-book` are my personal study notes while following those courses and books. The original content belongs to its authors.
- Datasets belong to their original sources and licenses.
- This repository is a learning log. The projects listed above are the polished work.

---

## Contact

Pooria Lari
GitHub: [@Pooria-Lari](https://github.com/Pooria-Lari)
LinkedIn: [Pooria Lari](https://www.linkedin.com/in/pooria-lari/)
