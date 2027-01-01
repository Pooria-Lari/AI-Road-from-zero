# AI-Road-from-zero

My structured, hands-on path from zero Python to Machine Learning / AI Engineering.
Every folder is a stage of the roadmap: course notebooks, practice, from-scratch implementations, and projects, committed as I go.

> **Goal:** become job-ready as a Machine Learning / AI Engineer.
> **Approach:** fewer courses, more projects. Each stage ends with something I built, not just something I watched.

---

<table>
<tr>
<td>

**Table of contents**

---

- [Progress](#progress)
- [Repository structure](#repository-structure)
- [Featured projects](#featured-projects)
- [Achievements](#achievements)
- [What I practice at each stage](#what-i-practice-at-each-stage)
- [Tech stack](#tech-stack)
- [How to run](#how-to-run)
- [Resources](#resources)
  - [Books](#books)
  - [Maktabkhooneh](#maktabkhooneh)
    - [Main track](#main-track)
    - [Parallel / Supplementary track](#parallel--supplementary-track)
- [AI assistants](#ai-assistants)
  - [Rules the coach follows](#rules-the-coach-follows)
- [Notes and credits](#notes-and-credits)
- [Contact](#contact)

</td>
</tr>
</table>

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

|                               Cover                               | Book | What I used it for |
|:-----------------------------------------------------------------:|---|---|
|  <img src="Assets/books/Python-for-Programmers.jpg" width="90">   | **Python for Programmers** — Paul Deitel, Harvey Deitel | Core Python, OOP, and data structures |
| <img src="Assets/books/Hands-On-Machine-Learning.jpg" width="90"> | **Hands-On Machine Learning (2nd Ed.)** — Aurélien Géron | Classical ML workflows, scikit-learn, and end-to-end projects |
|       <img src="Assets/books/Deep-Learning.jpg" width="90">       | **Deep Learning** — Ian Goodfellow, Yoshua Bengio, Aaron Courville | Theoretical foundations of neural networks and backpropagation |
|      <img src="Assets/books/AI-Engineering.jpg" width="90">       | **AI Engineering** — Chip Huyen | LLM applications, RAG, and production AI systems |

### Maktabkhooneh

#### Main track

<table>
<tr>
<td align="center" width="220">
<img src="Assets/courses/maktabkhooneh/python-comprehensive.webp" width="200"><br>
<b>Comprehensive Python Programming</b><br>
Jadi Mirmirani · 17h<br>
<sub>Beginner to Advanced</sub><br>
<a href="https://maktabkhooneh.org/course/%D8%A2%D9%85%D9%88%D8%B2%D8%B4-%D8%A8%D8%B1%D9%86%D8%A7%D9%85%D9%87-%D9%86%D9%88%DB%8C%D8%B3%DB%8C-%D8%A8%D8%A7-%D9%BE%D8%A7%DB%8C%D8%AA%D9%88%D9%86-%D9%85%D9%82%D8%AF%D9%85%D8%A7%D8%AA%DB%8C-mk346/"><sub>View course →</sub></a>
</td>
<td align="center" width="220">
<img src="Assets/courses/maktabkhooneh/machine-learning-python.webp" width="200"><br>
<b>Machine Learning with Python</b><br>
Jadi Mirmirani · 13h<br>
<sub>Beginner</sub><br>
<a href="https://maktabkhooneh.org/course/%DB%8C%D8%A7%D8%AF%DA%AF%DB%8C%D8%B1%DB%8C-%D9%85%D8%A7%D8%B4%DB%8C%D9%86-%D9%BE%D8%A7%DB%8C%D8%AA%D9%88%D9%86-mk1318/"><sub>View course →</sub></a>
</td>
<td align="center" width="220">
<img src="Assets/courses/maktabkhooneh/deep-learning-tensorflow-keras.webp" width="200"><br>
<b>Deep Learning with TensorFlow &amp; Keras</b><br>
Alireza Akhavanpour · 41h<br>
<sub>Beginner</sub><br>
<a href="https://maktabkhooneh.org/course/%D8%AF%D9%88%D8%B1%D9%87-%D8%AC%D8%A7%D9%85%D8%B9-%DB%8C%D8%A7%D8%AF%DA%AF%DB%8C%D8%B1%DB%8C-%D8%B9%D9%85%DB%8C%D9%82-tensorflow-keras-mk5653/"><sub>View course →</sub></a>
</td>
</tr>
<tr>
<td align="center" width="220">
<img src="Assets/courses/maktabkhooneh/generative-ai-llm.webp" width="200"><br>
<b>Generative AI with LLMs</b><br>
Alireza Akhavanpour · 22h<br>
<sub>Beginner to Advanced</sub><br>
<a href="https://maktabkhooneh.org/course/%D9%87%D9%88%D8%B4-%D9%85%D8%B5%D9%86%D9%88%D8%B9%DB%8C-%D9%85%D9%88%D9%84%D8%AF-%D9%85%D8%AF%D9%84-%D8%B2%D8%A8%D8%A7%D9%86%DB%8C-%D8%A8%D8%B2%D8%B1%DA%AF-llm-mk9853/"><sub>View course →</sub></a>
</td>
<td align="center" width="220">
<img src="Assets/courses/maktabkhooneh/vision-language-models.webp" width="200"><br>
<b>Vision-Language Models (VLM)</b><br>
Alireza Akhavanpour · 6h<br>
<sub>Intermediate</sub><br>
<a href="https://maktabkhooneh.org/course/%D9%85%D8%AF%D9%84-%D8%B2%D8%A8%D8%A7%D9%86%DB%8C-%D8%AA%D8%B5%D9%88%DB%8C%D8%B1%DB%8Cvlm-%D8%AF%D8%B1%DA%A9-%D8%AA%D8%B5%D9%88%DB%8C%D8%B1-%D9%88%DB%8C%D8%AF%DB%8C%D9%88-%D9%81%D8%A7%DB%8C%D9%86%D8%AA%DB%8C%D9%88%D9%86-mk12415/"><sub>View course →</sub></a>
</td>
<td></td>
</tr>
</table>

#### Parallel / Supplementary track

<table>
<tr>
<td align="center" width="220">
<img src="Assets/courses/maktabkhooneh/git-github.webp" width="200"><br>
<b>Git &amp; GitHub</b><br>
Jadi Mirmirani · 8h<br>
<sub>Beginner to Advanced</sub><br>
<a href="https://maktabkhooneh.org/course/%D8%A2%D9%85%D9%88%D8%B2%D8%B4-%DA%AF%DB%8C%D8%AA-%D8%AC%D8%A7%D8%AF%DB%8C-mk12029/"><sub>View course →</sub></a>
</td>
<td align="center" width="220">
<img src="Assets/courses/maktabkhooneh/applied-machine-learning.webp" width="200"><br>
<b>Applied Machine Learning</b><br>
Soheil Tehranipour · 21h<br>
<sub>Advanced</sub><br>
<a href="https://maktabkhooneh.org/course/%D8%A2%D9%85%D9%88%D8%B2%D8%B4-%DB%8C%D8%A7%D8%AF%DA%AF%DB%8C%D8%B1%DB%8C-%D9%85%D8%A7%D8%B4%DB%8C%D9%86-%DA%A9%D8%A7%D8%B1%D8%A8%D8%B1%D8%AF%DB%8C-mk2450/"><sub>View course →</sub></a>
</td>
<td align="center" width="220">
<img src="Assets/courses/maktabkhooneh/opencv-computer-vision.webp" width="200"><br>
<b>Image Processing &amp; Computer Vision with OpenCV</b><br>
Alireza Akhavanpour · 21h<br>
<sub>Beginner</sub><br>
<a href="https://maktabkhooneh.org/course/%D8%A2%D9%85%D9%88%D8%B2%D8%B4-%D9%BE%D8%B1%D8%AF%D8%A7%D8%B2%D8%B4-%D8%AA%D8%B5%D9%88%DB%8C%D8%B1-%D8%A8%DB%8C%D9%86%D8%A7%DB%8C%DB%8C-%D9%85%D8%A7%D8%B4%DB%8C%D9%86-opencv-mk1664/"><sub>View course →</sub></a>
</td>
</tr>
<tr>
<td align="center" width="220">
<img src="Assets/courses/maktabkhooneh/ai-agent-n8n.webp" width="200"><br>
<b>Building AI Agents with n8n</b><br>
Soheil Tehranipour · 14h<br>
<sub>Beginner to Advanced</sub><br>
<a href="https://maktabkhooneh.org/course/%D8%A2%D9%85%D9%88%D8%B2%D8%B4-%D8%B9%D9%85%D9%84%DB%8C-%D8%B3%D8%A7%D8%AE%D8%AA-ai-agent-n8n-mk11887/"><sub>View course →</sub></a>
</td>
<td align="center" width="220">
<img src="Assets/courses/maktabkhooneh/agentic-ai-python.webp" width="200"><br>
<b>Agentic AI with Python</b><br>
Alireza Akhavanpour · 20h<br>
<sub>Beginner to Advanced</sub><br>
<a href="https://maktabkhooneh.org/course/%D8%A2%D9%85%D9%88%D8%B2%D8%B4-agentic-ai-%D9%BE%D8%A7%DB%8C%D8%AA%D9%88%D9%86-mk15783/"><sub>View course →</sub></a>
</td>
<td></td>
</tr>
</table>

## AI assistants

I use AI models to support my learning, each with a clearly separated role.

| Assistant | Role | What it does |
|---|---|---|
| DeepSeek (chat 1) | Coach (main chat) | Teaches the lessons, gives me exercises, reviews my code and corrects my mistakes |
| DeepSeek (chat 2) | Helper | Handles side tasks outside the lesson, which keeps the coaching chat focused and fast |
| Claude | Advisor and planner | Analyzes my progress, chooses the topics and decides how much time each one gets |

### Rules the coach follows

The coach chat runs on a written prompt that tells it to act as a strict engineering lead:

- **No solution code.** It provides only starter code (such as loading data and the train/test split), and I write the core code myself.
- **No flattery.** Wrong or half-complete answers are rejected, with the reason.
- **Three exercises per session** (basic, intermediate, challenging), given one at a time. All three must pass before the next session starts.
- **Short lesson first.** Each exercise comes after the concept, its logic and common pitfalls.

**Why this setup**

- **DeepSeek for daily practice:** its free tier handles the long, frequent text exchanges I need, such as sending code for review and getting lessons back.
- **Claude for planning:** I find that its models, such as Sonnet, analyze my situation in more depth and with more care.

**Where I draw the line**

The helper chat is only for things that are not part of what I'm studying and that I don't need to learn right now. For example, while training a deep learning model, I might want a custom callback-based progress bar instead of the default `verbose` output.

**The mentor prompt**

The coach chat runs on a written prompt: it acts as a strict engineering lead, gives no solution code, and requires three exercises to pass before the next session. You can read it here:

- [English](Docs/mentor-prompt.md) (translated from Persian)
- [فارسی](Docs/mentor-prompt-persian.md) (original)

---

## Notes and credits

- Notebooks under `Jadi-Course` and `Deitel-book` are my personal study notes while following those courses and books. The original content belongs to its authors.
- Datasets belong to their original sources and licenses.
- This repository is a learning log. The projects listed above are the polished work.

---

## Contact

Pooria Lari
GitHub: [@Pooria-Lari](https://github.com/Pooria-Lari)<br>
LinkedIn: [Pooria Lari](https://www.linkedin.com/in/pooria-lari/)
