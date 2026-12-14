# CS156 - Finding Patterns in Data with Machine Learning

Code, pre-class work (PCW) and assignments for my Minerva University course *CS156 - Finding Patterns in Data with Machine Learning* (Fall 2026).

## Repository structure

- `Class_Sessions/` - one notebook per class session: concept explanations, derivations, experiments, visualizations and reflections.
- Assignment folders - one folder per pipeline assignment (see [Assignments](#assignments)).

## How to run

I exported every `.ipynb` file directly from Google Colab. Click **Open in Colab** at the top of a notebook to run it in the browser with no local setup.

- Some notebooks download public datasets or pretrained weights on first run, so they need internet access (Sessions 17, 19, 20, 22 and 24).
- The deep-learning sessions (19, 20 and 24) train much faster on a GPU runtime: in Colab, go to *Runtime > Change runtime type > GPU*.

## Sessions at a glance

| Session | Topic |
|:-:|---|
| 1 | [Introduction to Machine Learning](#session-1---introduction-to-machine-learning) |
| 2 | [Linear and Logistic Regression](#session-2---linear-and-logistic-regression) |
| 3 | [Multivariate Linear Regression](#session-3---multivariate-linear-regression) |
| 4 | [Decision Trees](#session-4---decision-trees) |
| 5 | [Naive Bayes](#session-5---naive-bayes) |
| 6 | [Logistic Regression and Maximum Likelihood Estimation](#session-6---logistic-regression-and-maximum-likelihood-estimation) |
| 7 | [Feed-Forward Neural Networks and Perceptrons](#session-7---feed-forward-neural-networks-and-perceptrons) |
| 8 | [Gradients: Multivariate Derivatives](#session-8---gradients-multivariate-derivatives) |
| 9 | [Metrics and Cross-Validation](#session-9---metrics-and-cross-validation) |
| 11 | [Data Ethics and the Bias-Variance Trade-off](#session-11---data-ethics-and-the-bias-variance-trade-off) |
| 12 | [Basis Functions 1: Functions as Parameters](#session-12---basis-functions-1-functions-as-parameters) |
| 13 | [Support Vector Classifiers and the Kernel Trick](#session-13---support-vector-classifiers-and-the-kernel-trick) |
| 14 | [Trees 2: XGBoost](#session-14---trees-2-xgboost) |
| 15 | [Basis Functions 2: Ridge and Lasso](#session-15---basis-functions-2-ridge-and-lasso) |
| 16 | [Dimensionality Reduction 1: PCA](#session-16---dimensionality-reduction-1-pca) |
| 17 | [Projections 2: Filters, Convolutions and Transforms](#session-17---projections-2-filters-convolutions-and-transforms) |
| 18 | [Dimensionality Reduction 2: Autoencoders](#session-18---dimensionality-reduction-2-autoencoders) |
| 19 | [Time Series 2: Recurrent Neural Networks](#session-19---time-series-2-recurrent-neural-networks) |
| 20 | [Transfer Learning, Fine-Tuning and Visualizing Embeddings](#session-20---transfer-learning-fine-tuning-and-visualizing-embeddings) |
| 21 | [Assignment 2 Prep](#session-21---assignment-2-prep) |
| 22 | [Hidden Markov Models](#session-22---hidden-markov-models) |
| 24 | [Transformers, Attention and Large Language Models](#session-24---transformers-attention-and-large-language-models) |

<!-- TODO: add Sessions 10 and 23 if the notebooks exist. -->

## Sessions

### Session 1 - Introduction to Machine Learning

Course expectations, class culture and logistics, plus a first look at the main ideas of machine learning.

- representation, probability, optimization and generalization
- Iris tabular data and MNIST images as vectors
- probability and Bayes' rule

### Session 2 - Linear and Logistic Regression

Represent data as tensors and use functions of them to do regression and classification.

- linear and logistic regression
- loss functions
- sensitivity (recall)
- regression models implemented from scratch

### Session 3 - Multivariate Linear Regression

Collinearity: what it means for vectors to "point" in the same direction, how to detect it with linear algebra and how it affects regression predictions. This is a code-focused lesson.

- matrix form of regression, ordinary least squares and the normal equations
- residual geometry and the sum of squared residuals (SSR)
- Titanic fare prediction
- rotations, in a deep-dive notebook

### Session 4 - Decision Trees

Decision trees as recursive, axis-aligned partitions of the feature space.

<!-- TODO: add topic bullets from the Session 4 notebook. -->

### Session 5 - Naive Bayes

The Naive Bayes model, and how it connects to earlier lessons: partitioned vector spaces (trees) link to Bayesian probability, and matrix multiplication computes joint distributions compactly.

- joint, marginal and conditional probability; conditional independence
- TF-IDF features and Multinomial Naive Bayes for text classification
- learned parameters, feature probabilities and Laplace smoothing
- linear decision boundaries and confusion matrices

### Session 6 - Logistic Regression and Maximum Likelihood Estimation

- review of Gaussian maximum likelihood estimation (MLE)
- logistic-regression parameters and the Bernoulli likelihood
- log-likelihood of a synthetic dataset, comparing candidate parameter values
- derivation of the log-likelihood gradient
- numerical MLE and probability thresholds

### Session 7 - Feed-Forward Neural Networks and Perceptrons

The first of two classes on feed-forward neural networks (FFNNs): draw network diagrams, write FFNN processing as nested functions, describe networks with matrices and run the forward pass. Backpropagation and learning appear here as concepts; Session 8 develops them.

- multilayer perceptron on MNIST: matrix dimensions, training, validation, test metrics and confusion matrix
- single-layer perceptron trained from scratch on the Sonar dataset, with stratified k-fold cross-validation
- Fashion-MNIST binary classification

### Session 8 - Gradients: Multivariate Derivatives

Gradients (vectors of partial derivatives) and the Jacobian (a matrix of partial derivatives), applied to backpropagation of errors in a neural network.

- sigmoid derivative and the chain rule
- manual scalar backpropagation through a computation graph
- gradient of the dot product $w^\top x$ and vectorized backward passes
- automatic differentiation with JAX
- gradient-descent updates on model weights

### Session 9 - Metrics and Cross-Validation

- stratified 80/20 train/test splits
- logistic regression vs. nonlinear SVMs on concentric-circle data, with classifier probability surfaces
- ROC curves, threshold trade-offs and ROC-AUC
- train/validation/test separation and grid search over SVM `gamma` and `C`
- final evaluation on an untouched test set

### Session 11 - Data Ethics and the Bias-Variance Trade-off

- bias, variance and the trade-off that gives a balanced model
- ethics in machine learning

### Session 12 - Basis Functions 1: Functions as Parameters

Transform the inputs with basis functions so that a model that stays linear in its parameters can fit non-linear data.

### Session 13 - Support Vector Classifiers and the Kernel Trick

- column space, null space and the representer theorem
- hard-margin, soft-margin and dual SVC formulations
- kernels and feature maps: linear, homogeneous quadratic and RBF
- kernel comparisons on two-moons data
- month prediction from Yosemite (NOAA) temperature data

### Session 14 - Trees 2: XGBoost

Gradient boosting: build an additive ensemble of shallow trees, where each new tree fits the gradient of the loss of the current ensemble.

- boosting vs. a single deep tree
- learning rate (shrinkage) and regularization of tree complexity
- main XGBoost hyperparameters

<!-- TODO: check these bullets against the Session 14 notebook. -->

### Session 15 - Basis Functions 2: Ridge and Lasso

- ill-posed parameter estimation, overfitting and regularization
- Ridge (L2) vs. Lasso (L1): coefficient shrinkage and feature selection
- loss-surface contour plots for the negative log-likelihood (NLL), the squared L2 norm and their weighted sum
- how the regularization strength moves the minimizer
- repeated sampling: unregularized logistic regression vs. `RidgeClassifier`, coefficient variance and the bias-variance trade-off

### Session 16 - Dimensionality Reduction 1: PCA

Principal component analysis (PCA) as a dimensionality-reduction method.

- how PCA works in vector spaces
- matrix factorization to find the new basis vectors
- converting images to arrays so that scikit-learn can factor them

### Session 17 - Projections 2: Filters, Convolutions and Transforms

- convolution vs. cross-correlation, feature maps, shared weights, ReLU and pooling
- discrete 2D kernels: stride, padding, dilation, multichannel RGB filtering and output shapes
- fixed filters for blurring, sharpening and horizontal/vertical Sobel edge detection
- combining Sobel responses into the image-gradient magnitude
- template matching on the SciPy raccoon image
- kernel gradients in backpropagation and efficient implementations (im2col, FFT, separable filters)

### Session 18 - Dimensionality Reduction 2: Autoencoders

- encoder-decoder networks, self-supervised representation learning and reconstruction objectives
- 2D bottleneck for scikit-learn 8x8 handwritten digits, with a latent-space scatterplot coloured by digit
- nonlinear dimensionality reduction vs. PCA, and limits of reconstruction-based features
- training with JAX automatic differentiation, Adam and pixelwise binary cross-entropy
- shallower vs. deeper encoder-decoder networks, and teacher forcing

### Session 19 - Time Series 2: Recurrent Neural Networks

- sequential data and recurrence: hidden states and the same weights shared across time steps
- vanilla RNN in NumPy with explicit input, state and output shapes
- LSTM gates, backpropagation through time (BPTT) and vanishing/exploding gradients
- GRU gating for longer-term memory
- character-level Shakespeare text generation with a GRU (TensorFlow)

### Session 20 - Transfer Learning, Fine-Tuning and Visualizing Embeddings

- transfer learning from ImageNet-pretrained MobileNetV2 to cat/dog classification
- data augmentation, input preprocessing and `tf.data` pipelines
- feature extraction (frozen backbone and new classification head) vs. fine-tuning of the upper layers at a smaller learning rate
- training/validation curves and evaluation on a held-out test split
- PCA of the 1,280-dimensional image embeddings to 2D, coloured by class

### Session 21 - Assignment 2 Prep

- choose and present a method that extends Unit 2
- small runnable precursor experiment for Pipeline Assignment 2
- revisit the Session 11 data-ethics extension

<!-- TODO: name the method you chose and link the notebook. -->

### Session 22 - Hidden Markov Models

- Markov property, latent states, observations, and initial/transition/emission probabilities
- likelihood (forward algorithm), decoding (Viterbi) and learning (Baum-Welch / expectation-maximization)
- filtering vs. smoothing, and marginal state probabilities vs. the most probable state sequence
- the "occasionally dishonest casino" in Dynamax/JAX: inference and parameter learning (EM vs. gradient-based optimizers), and label switching

### Session 24 - Transformers, Attention and Large Language Models

- tokenization, embeddings, positional encodings, and pretraining vs. inference
- scaled dot-product attention, query/key/value projections, multi-head attention, and causal vs. bidirectional masks
- encoder blocks, residual connections and LayerNorm
- JAX/Flax tutorial: sequence reversal and set anomaly detection on CIFAR-100
- BERT (encoder-only, masked language modelling) vs. GPT (decoder-only, next-token prediction)

## Assignments

The course has three pipeline assignments with one core task: build a machine-learning pipeline on data from my own digital archive. My topic across the three pipelines focuses on training model and comparing them on **exoplanets detection and characteristics prediction with the transit photometry method**.

## Credits

Some session notebooks build on these public tutorials:

- Session 19 - [TensorFlow: Text generation with an RNN](https://www.tensorflow.org/text/tutorials/text_generation)
- Session 20 - [TensorFlow: Transfer learning and fine-tuning](https://www.tensorflow.org/tutorials/images/transfer_learning)
- Session 22 - [Dynamax casino HMM notebooks](https://github.com/probml/dynamax) (MIT license)
- Session 24 - [UvA Deep Learning, JAX Tutorial 6: Transformers and Multi-Head Attention](https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/JAX/tutorial6/Transformers_and_MHAttention.html) by Phillip Lippe (MIT license)
