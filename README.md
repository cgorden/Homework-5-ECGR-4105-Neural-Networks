# Homework 5: Neural Networks - Temperature and Housing Prediction

**Course:** ECGR 4105/5105 - Deep Learning  
**Student:** [Your Name]  
**Semester:** Fall 2025

## Overview

This assignment explores neural network fundamentals through three problems: building a nonlinear temperature prediction model, implementing linear regression for housing price prediction, and comparing shallow versus deep neural network architectures.

## Problems

### Problem 1: Nonlinear Temperature Prediction Model (20 pts)

**Objective:** Modify a linear temperature prediction model to a quadratic (nonlinear) system.

**Dataset:** 
- Unnormalized Temperature (t_u): `[35.7, 55.9, 58.2, 81.9, 56.3, 48.9, 33.9, 21.8, 48.4, 60.4, 68.4]`
- Celsius Temperature (t_c): `[0.5, 14.0, 15.0, 28.0, 11.0, 8.0, 3.0, -4.0, 6.0, 13.0, 21.0]`

**Model:** `t_c = w2 * t_u² + w1 * t_u + b`

**Tasks:**
- 1.a: Modify training loop to accommodate quadratic model (3 parameters: w2, w1, b)
- 1.b: Train with 4 different learning rates (0.1, 0.01, 0.001, 0.0001) for 5000 epochs
- 1.c: Compare best nonlinear model against linear baseline

**Key Results:**
- Best learning rate: 0.01
- Nonlinear model loss: 2.0907
- Linear model loss: 6.0131
- Improvement: 65.23%

---

### Problem 2: Linear Regression for Housing Price Prediction (30 pts)

**Objective:** Build a multi-variable linear regression model to predict housing prices.

**Dataset:** Housing.csv (545 samples)

**Features:** 
- Area (square feet)
- Bedrooms
- Bathrooms
- Stories
- Parking spaces

**Model:** `U = W5*X5 + W4*X4 + W3*X3 + W2*X2 + W1*X1 + B`

**Tasks:**
- 2.a: Develop preprocessing pipeline and training loop with 80/20 train-validation split
- 2.b: Train with 4 learning rates for 5000 epochs, report loss every 500 epochs

**Key Results:**
- Best learning rate: 0.1 (or 0.01, both converged identically)
- Final validation loss: 0.4661
- Final validation R²: 0.5612
- Most important feature: Area (W1 = 0.400)

---

### Problem 3: Neural Networks for Housing Price Prediction (40 pts)

**Objective:** Build and compare shallow versus deep neural networks for housing price prediction.

#### Problem 3.a: Single Hidden Layer Network (15 pts)

**Architecture:**
- Input layer: 5 features
- Hidden layer: 8 nodes with ReLU activation
- Output layer: 1 node (price prediction)
- Total parameters: 57

**Results:**
- Training time: 0.28 seconds
- Final training loss: 0.3909
- Final validation loss: 0.4291
- Validation R²: 0.5428
- Overfitting assessment: Minimal (gap = 0.0382)

#### Problem 3.b: Three Hidden Layer Network (25 pts)

**Architecture:**
- Input layer: 5 features
- Hidden layer 1: 16 nodes with ReLU
- Hidden layer 2: 8 nodes with ReLU
- Hidden layer 3: 4 nodes with ReLU
- Output layer: 1 node (price prediction)
- Total parameters: 273

**Results:**
- Training time: 0.31 seconds
- Final training loss: 0.3184
- Final validation loss: 0.5668
- Validation R²: 0.3962
- Overfitting assessment: Severe (gap = 0.2484)

**Model Comparison:**

| Model | Parameters | Val Loss | Val R² | Overfitting |
|-------|-----------|----------|--------|-------------|
| Linear Regression | 6 | 0.4661 | 0.5612 | None |
| 1-Hidden Layer NN | 57 | 0.4291 | 0.5428 | Minimal |
| 3-Hidden Layer NN | 273 | 0.5668 | 0.3962 | Severe |

**Key Finding:** The linear baseline performed best, demonstrating that increased model complexity doesn't always improve performance, especially on small datasets where deeper networks are prone to overfitting.

---

## File Structure
```
Homework-5-ECGR-4105-Neural-Networks/
├── README.md
├── problem1_nonlinear_temperature.py
├── problem2_linear_regression_housing.py
├── problem3_neural_networks_housing.py
├── Housing.csv
└── report/
    ├── Problem1_Analysis.pdf
    ├── Problem2_Analysis.pdf
    └── Problem3_Analysis.pdf
```

---

## Requirements
```bash
torch>=2.0.0
pandas>=1.5.0
matplotlib>=3.5.0
numpy>=1.23.0
```

---

## How to Run

### Problem 1: Nonlinear Temperature Model
```bash
python problem1_nonlinear_temperature.py
```

**What it does:**
1. Loads temperature data (unnormalized and Celsius)
2. Normalizes input data to prevent numerical overflow
3. Trains quadratic model with 4 different learning rates
4. Reports loss every 500 epochs for each training run
5. Identifies best model and compares with linear baseline
6. Generates visualization plots showing:
   - Training loss curves for all learning rates
   - Model fit comparison (linear vs nonlinear)
   - Prediction error analysis

**Expected Output:**
- Console: Loss values at 500-epoch intervals for each learning rate
- Plots: 4 visualization subplots comparing model performance
- Summary: Best model selection and performance improvement

---

### Problem 2: Linear Regression for Housing
```bash
python problem2_linear_regression_housing.py
```

**Prerequisites:** 
- Mount Google Drive if using Colab
- Ensure `Housing.csv` is accessible

**What it does:**
1. Loads housing dataset from CSV
2. Extracts 5 features (area, bedrooms, bathrooms, stories, parking)
3. Applies z-score normalization to features and target
4. Splits data 80/20 for training/validation
5. Trains linear regression with manual gradient descent
6. Tests 4 learning rates (0.1, 0.01, 0.001, 0.0001)
7. Reports training/validation loss and R² every 500 epochs
8. Generates visualizations showing:
   - Loss curves for different learning rates
   - Training vs validation loss
   - Predicted vs actual prices
   - Feature importance (weight magnitudes)

**Expected Output:**
- Console: Detailed loss/R² reports for each learning rate
- Plots: 6 visualization subplots analyzing model performance
- Summary: Best model parameters and comparison table

---

### Problem 3: Neural Networks for Housing
```bash
python problem3_neural_networks_housing.py
```

**Prerequisites:** 
- Same as Problem 2
- PyTorch installed

**What it does:**
1. Loads and preprocesses housing data (same as Problem 2)
2. **Problem 3.a:** Builds 1-hidden layer network (5→8→1)
   - Trains for 200 epochs with Adam optimizer
   - Records training time, losses, and R² scores
3. **Problem 3.b:** Builds 3-hidden layer network (5→16→8→4→1)
   - Trains for 200 epochs with same configuration
   - Records same metrics as 3.a
4. Performs comprehensive comparison:
   - Linear model vs 1-hidden layer vs 3-hidden layers
   - Analyzes overfitting (training-validation gap)
   - Compares model sizes and performance
5. Generates visualizations showing:
   - Training/validation loss curves
   - R² score progression
   - Train vs validation loss for each model
   - Model performance comparison bar chart

**Expected Output:**
- Console: Training progress every 50 epochs for both networks
- Console: Overfitting analysis with gap calculations
- Console: Comprehensive comparison table
- Plots: 6 visualization subplots comparing all models
- Summary: Best model recommendation with justification

---

## Key Insights

1. **Problem 1:** Nonlinear models can significantly outperform linear models when the underlying relationship is nonlinear (65% improvement). Proper input normalization is critical to prevent gradient explosion.

2. **Problem 2:** Feature normalization and appropriate learning rate selection are crucial for convergence. Area has the strongest influence on housing prices.

3. **Problem 3:** More complex models don't always perform better. The 3-hidden layer network overfitted severely due to limited training data, while the simple linear model generalized best. This demonstrates the importance of matching model complexity to dataset size.

---

## Technologies Used

- **Python 3.8+**
- **PyTorch:** Neural network implementation and automatic differentiation
- **Pandas:** Data loading and manipulation
- **NumPy:** Numerical computations
- **Matplotlib:** Data visualization

---
