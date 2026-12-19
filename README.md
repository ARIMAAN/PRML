# PRML — Pattern Recognition & Machine Learning Assignments

Coursework and experiments for **Pattern Recognition and Machine Learning (PRML)**, implemented from scratch in Python. The repository covers linear algebra for images, regression, Bayesian classification, clustering, Gaussian mixtures and classical classifiers — mostly with NumPy and Matplotlib rather than high-level model wrappers.

> These are academic assignments. If you are taking a similar course, use them as a reference for understanding, not as a submission.

---

## Assignments

| Folder | Topic | Notebooks |
| --- | --- | --- |
| [Assignment_2](Assignment_2/) | Image compression and reconstruction with **SVD / EVD** | [SVD reconstruction](Assignment_2/SVD_rec.ipynb) · [SVD vs EVD](Assignment_2/SVD_squ.ipynb) · [EVD reconstruction](Assignment_2/EVD_Squ.ipynb) |
| [Assignment_3](Assignment_3/) | **Polynomial curve fitting** and bias–variance behaviour (MSE vs. degree) | [prml3_3.ipynb](Assignment_3/prml3_3.ipynb) |
| [Assignment_4](Assignment_4/) | **Multivariate Gaussians** — sampling, covariance and decision boundaries | [assignment4.ipynb](Assignment_4/assignment4.ipynb) |
| [Assignment_5](Assignment_5/) | **Bayes classification** — MLE estimates, covariance models, ROC and confusion matrices | [assignment5.ipynb](Assignment_5/assignment5.ipynb) · [Assignment5_PRML.ipynb](Assignment_5/Assignment5_PRML.ipynb) |
| [Assignment_6](Assignment_6/) | **K-Means clustering** from scratch | [Assignmnet_6.ipynb](Assignment_6/Assignmnet_6.ipynb) |
| [Assignment_7](Assignment_7/) | **Gaussian Mixture Models** and the EM algorithm | [Assignmnet_7.ipynb](Assignment_7/Assignmnet_7.ipynb) |
| [Assignment_8](Assignment_8/) | **Classification comparison** — GMM, KNN, LDA and SVM with/without PCA on image features, MNIST, TIDIGITS and synthetic data | [image_features](Assignment_8/image_features.ipynb) · [mnist](Assignment_8/mnist.ipynb) · [tdigits](Assignment_8/tdigits.ipynb) · [synthetic_data](Assignment_8/synthetic_data.ipynb) |

### What each assignment demonstrates

- **Assignment 2** — converts images to matrices, computes eigendecompositions/SVDs by hand, and reconstructs the image from the top-*k* components to show compression.
- **Assignment 3** — fits polynomials of increasing degree to noisy data and plots training/validation error to expose overfitting.
- **Assignment 4** — generates Gaussian samples, estimates covariance, and visualises discriminant boundaries.
- **Assignment 5** — builds maximum-likelihood classifiers with shared/full covariance, evaluates them with confusion matrices and ROC curves, and compares against a supplied train/dev split.
- **Assignment 6** — implements K-Means, including distance calculations, centroid updates and convergence.
- **Assignment 7** — implements a GMM with EM, tracks log-likelihood convergence and draws covariance ellipses.
- **Assignment 8** — compares classical classifiers on four datasets, with and without PCA, including 2-D PCA visualisations and accuracy comparisons.

---

## Repository structure

```text
PRML/
├── Assignment_2/            # SVD / EVD image reconstruction
│   └── src/                 # helper modules and sample images
├── Assignment_3/            # polynomial regression
├── Assignment_4/            # multivariate Gaussians
├── Assignment_5/            # Bayes classification
├── Assignment_6/            # K-Means
├── Assignment_7/            # GMM + EM
├── Assignment_8/            # classifier comparison
│   └── data/                # image-feature CSVs and MNIST/TIDIGITS samples
├── requirements.txt
└── README.md
```

Notebooks retain their saved outputs, so figures can be reviewed directly on GitHub without running anything.

---

## Run the notebooks

```bash
# 1. Create an environment (Python 3.10+)
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start Jupyter
jupyter notebook
```

Then open the notebook for the assignment you want to review. Some notebooks reference relative files (images, CSVs, `.npz` archives); run them from their assignment folder or adjust the paths at the top of the notebook.

### Dependencies

`numpy`, `pandas`, `matplotlib`, `scikit-learn`, `pillow` and `jupyter` — see [requirements.txt](requirements.txt).

---

## Notes and limitations

- Notebooks are kept close to their submitted form; helper scripts and saved outputs are included for context.
- Assignment 8 ships small image/feature datasets. Larger datasets are not included.
- A few notebooks contain duplicate or alternate versions of the same submission; they are retained for history.
- Results depend on random seeds and library versions, so exact plots may differ slightly from the saved outputs.

## License

Academic coursework — no reuse license is granted. Contact the author before redistributing.
