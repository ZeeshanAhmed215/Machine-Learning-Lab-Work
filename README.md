# Machine Learning Lab Work (`AI-3202`)

<p align="left"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/python/python-original.svg" alt="Python" width="40" height="40" /> <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/jupyter/jupyter-original.svg" alt="Jupyter" width="40" height="40" /> <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/numpy/numpy-original.svg" alt="NumPy" width="40" height="40" /> <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/pandas/pandas-original.svg" alt="Pandas" width="40" height="40" /> <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/scikitlearn/scikitlearn-original.svg" alt="Scikit-Learn" width="40" height="40" /> <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/matplotlib/matplotlib-original.svg" alt="Matplotlib" width="40" height="40" /> <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/tensorflow/tensorflow-original.svg" alt="TensorFlow" width="40" height="40" /> <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/pytorch/pytorch-original.svg" alt="PyTorch" width="40" height="40" /> <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/opencv/opencv-original.svg" alt="OpenCV" width="40" height="40" /> <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/github/github-original.svg" alt="GitHub" width="40" height="40" /></p>


This repository contains my completed **Machine Learning Practical (`AI-3202`)** laboratory work for the **5th Semester, BS Artificial Intelligence (Batch 2023)** program at **Dawood University of Engineering & Technology (DUET), Karachi**, instructed by **Engr. Hamza Farooqui**.

All **14 labs and activities** prescribed in the course manual are completed, covering end-to-end data preprocessing, supervised and unsupervised learning, model evaluation and tuning, ML × AR integration, and the Complex Computing Activity (CCA).

---

## 📚 Course Overview

| Detail | Information |
| :--- | :--- |
| **Course Title** | Machine Learning (Practical) |
| **Course Code** | `AI-3202` |
| **Credit Hours** | 01 CH (Practical) |
| **Program** | BS Artificial Intelligence (5th Semester, Batch 2023) |
| **Instructor** | Engr. Hamza Farooqui |
| **University** | Dawood University of Engineering & Technology (DUET), Karachi |

---

## 🧪 Completed Labs (01–14)

| \# | Lab Title | Key Topics & Techniques | Status |
| :---: | :--- | :--- | :---: |
| **01** | Data Preprocessing | Cleaning, missing-value imputation/dropping, Label & One-Hot Encoding, `StandardScaler`, train/test split (Titanic dataset) | ✅ Completed |
| **02** | Simple & Multiple Linear Regression | EDA, correlation analysis, MSE/RMSE, $R^2$ score, residual plots, single vs. multivariate comparison (Diabetes dataset) | ✅ Completed |
| **03** | Logistic Regression | Binary classification, sigmoid function, `StandardScaler`, accuracy, confusion matrix, precision, recall, F1-score (Breast Cancer dataset) | ✅ Completed |
| **04** | Decision Tree Classifier | Gini index vs. entropy, `max_depth` & `min_samples_split`, overfitting vs. underfitting, classification report (Iris dataset) | ✅ Completed |
| **05** | Random Forest Classifier | Ensemble bagging, feature randomness, majority voting, comparison with a single Decision Tree, confusion matrix | ✅ Completed |
| **06** | Support Vector Machine (SVM) | Optimal hyperplane, linear/polynomial/RBF kernels, $C$ regularization, `GridSearchCV` hyperparameter tuning | ✅ Completed |
| **07** | Open-Ended Lab | **House Price & Category Prediction** — integrated multi-model ML prototype with preprocessing, EDA, and evaluation | ✅ Completed |
| **08** | K-Nearest Neighbors (KNN) | Euclidean & Manhattan distance metrics, effect of $K$ on bias/variance & accuracy, evaluation metrics | ✅ Completed |
| **09** | Naïve Bayes Classifier | Bayes' theorem, Gaussian / Multinomial / Bernoulli variants, evaluation & unseen-data inference (Iris dataset) | ✅ Completed |
| **10** | K-Means Clustering | Unsupervised partitioning, inertia, Elbow method, silhouette score, 2D/3D cluster visualization | ✅ Completed |
| **11** | Hierarchical Agglomerative Clustering | Bottom-up clustering, linkage criteria (single, complete, average, Ward), dendrograms (SciPy), cluster visualization | ✅ Completed |
| **12** | ML × AR — Object Classification Overlay | Real-time camera/passthrough feed, lightweight vision model (MobileNetV2 / ONNX / TFLite), AR overlay, latency reflection | ✅ Completed |
| **13** | ML × AR — Gesture Recognition | Hand keypoint/pose data collection, gesture classification (open hand, fist, pointing), live AR interaction triggers | ✅ Completed |
| **14** | Complex Computing Activity (CCA) | End-to-end multi-technique ML project integrating multiple lab concepts, evaluation, and full documentation | ✅ Completed |

---

## 🛠️ Tech Stack

* **Language:** Python
* **Data Handling & Analysis:** NumPy, Pandas
* **Machine Learning & Stats:** Scikit-learn, SciPy
* **Visualization:** Matplotlib, Seaborn
* **ML × AR Tools:** Unity / AR Foundation, TensorFlow Lite / ONNX (Barracuda), Wizard app (Labs 12–13)

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/ZeeshanAhmed215/Machine-Learning-Lab-Work.git
cd Machine-Learning-Lab-Work
```

### 2. Create and activate a virtual environment (optional)

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install numpy pandas scikit-learn scipy matplotlib seaborn jupyter
```

### 4. Run the notebooks or scripts

```bash
jupyter notebook
```

Navigate to the desired lab folder and run the notebook cells or execute individual `.py` files directly.

---

## 🎯 Key Learnings & Highlights

* **Data Preprocessing Pipelines:** Handling missing values, encoding categorical variables, scaling features for distance-based models, and clean train/test splitting.
* **Supervised Learning & Model Selection:** Comparing regression, linear, tree-based, ensemble, kernel, instance-based, and probabilistic classifiers using appropriate metrics (MSE, RMSE, $R^2$, accuracy, precision, recall, F1-score, confusion matrices).
* **Hyperparameter Tuning:** Controlling bias–variance trade-offs via tree depth, regularization ($C$), kernel selection, neighbor count ($K$), and `GridSearchCV`.
* **Unsupervised Learning:** Discovering structure in unlabeled data using K-Means (Elbow method) and Hierarchical Agglomerative Clustering (dendrograms & linkage criteria).
* **Applied ML × AR Systems:** Connecting real-world sensing and hand keypoints to ML inference and interactive AR overlays, while evaluating latency and misclassification trade-offs.

---

**Author:** Zeeshan Ahmed\
**GitHub:** [@ZeeshanAhmed215](https://github.com/ZeeshanAhmed215)\
**University:** Dawood University of Engineering & Technology (DUET), Karachi