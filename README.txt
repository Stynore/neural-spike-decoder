ELEC3810 Final Project: Rat Behavioral State Classification

Author: SMIRNOV Nikita

1. Overview
This project classifies a rat's behavioral state (0 = Rest, 1 = Press) from 16-channel motor cortex spike counts
using an RBF Support Vector Machine (SVM-RBF) with a 600 ms (H = 5) multi-bin history window.

2. Required Libraries
- Python 3.8+
- numpy
- scipy
- scikit-learn
- matplotlib

Install dependencies via:
    pip install numpy scipy scikit-learn matplotlib


3. File Structure & Script Descriptions
- data_set.mat: Input dataset (trainSpike (16x13145), trainState (1x13145), and testSpike (16x3656))
- step_0.py: Loads data_set.mat, inspects dataset shapes and class balance, computes standardized single-bin PCA, and generates overview plots
- step_1.py: Implements data standardization (`StandardScaler`), multi-bin history construction, NaN label filtering, and 5-fold cross-validation across history lengths
- step_2.py: Trains and compares Logistic Regression and SVM-RBF across hyperparameters using 5-fold stratified cross-validation, outputs out-of-fold confusion matrix metrics, and plots model comparisons
- step_3.py: Fits the final SVM-RBF (C = 1.0, gamma = 0.01, H = 5) pipeline on all 1,500 labeled training bins, predicts behavioral states on testSpike, and saves the 1x3656 vector as decodedState in decoded_state.mat
- plot.py: Helper module containing plotting functions

4. How to Run
Ensure data_set.mat is in the same directory as the Python scripts, then run each step sequentially from the terminal:
    python step_0.py
    python step_1.py
    python step_2.py
    python step_3.py

Otherwise, to generate the final decodedState (1x3656) predictions:
    python step_3.py
