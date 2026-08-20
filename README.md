# Machine Learning From Scratch

Implementations of fundamental machine learning algorithms built using only **NumPy** and **Matplotlib**, created while working through Stanford's **CS229: Machine Learning**.

The goal of this repository is not to build another high-level ML library, but to bridge the gap between mathematical formulation and practical execution. By avoiding `scikit-learn` for algorithm logic, every model directly reflects the underlying optimization, vectorization, and statistical assumptions behind `model.fit()`.

---

## What I'm Learning

* **Mathematical Foundations:** Translating vector calculus, linear algebra, and probability theory into Python code.
* **Optimization Mechanics:** Implementing optimization routines like Gradient Descent, Newton's Method, and Expectation-Maximization (EM).
* **Model Assumptions:** Understanding when and why specific algorithms hold up or fail given data properties.
* **Vectorized Implementations:** Leveraging pure NumPy matrix operations to write efficient, clean implementations without external abstractions.

---

## Algorithms Implemented

### Supervised Learning
* **Linear Regression:** Gradient Descent, Normal Equation, and Feature Scaling.
* **Locally Weighted Linear Regression:** Non-parametric regression using distance-weighted linear solves.
* **Logistic Regression:** Sigmoid activation, cross-entropy minimization, and log-likelihood maximization.
* **Perceptron:** Fundamental binary classifier using error-driven updates.
* **Gaussian Discriminant Analysis (GDA):** Generative learning model fitting class-conditional Gaussian distributions.
* **Naive Bayes:** Probabilistic classification using Bayes' theorem under strong conditional independence assumptions.
* **Support Vector Machines (SVM):** Margin maximization and dual optimization foundations.
* **Decision Trees:** Greedy recursive splitting using entropy, information gain, and tree depth constraints.
* **Neural Network *(In Progress)*:** Forward propagation, backpropagation using chain rule gradients, activation functions, and cross-entropy loss.

### Unsupervised Learning
* **K-Means Clustering:** Iterative assignment and centroid updating via Lloyd's algorithm.
* **Expectation-Maximization (EM):** Latent variable estimation and model parameter optimization.
* **Principal Component Analysis (PCA):** Dimensionality reduction using covariance matrices and eigendecomposition.
* **Independent Component Analysis (ICA):** Blind source separation maximizing non-Gaussianity.
* **Factor Analysis *(In Progress)*:** Modeling observations with hidden continuous latent variables plus Gaussian noise via EM.

---

## Repository Structure

```text
ml_from_scratch/
│
├── DecisionTree/
├── ExpectationMaximization/
├── GDA/
├── ICA/
├── K_cluster/
├── LinearRegression/
├── LocallyweightedLinear regression/
├── LogisticRegression/
├── NaiveBayes/
├── PCA/
├── Perceptron/
├── SVM/
├── FactorAnalysis/    
├── NeuralNetwork/   
│
└── README.md
