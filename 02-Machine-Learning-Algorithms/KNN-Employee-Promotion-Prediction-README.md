# KNN Classification: Employee Promotion Prediction

## Project Overview

This project implements a K-Nearest Neighbors (KNN) classification model to predict whether an employee will receive a promotion based on their training hours, attendance, and performance score.

This is a beginner-level supervised machine learning exercise developed independently as part of my AI/ML learning journey.

## Algorithm Used

**K-Nearest Neighbors (KNN)**

KNN is a supervised machine learning algorithm used for classification and regression tasks. It makes predictions by identifying the nearest data points to a new observation.

For this implementation, the number of neighbors (K) is set to 3.

## Dataset Features

The dataset contains three input features and one target variable.

| Feature | Description |
|---|---|
| Training Hours | Hours spent in training |
| Attendance | Employee attendance score |
| Performance Score | Employee performance score |
| Promotion | Target variable (0 = No, 1 = Yes) |

The dataset contains 12 manually created records for learning purposes.

## Technologies and Libraries

- Python
- Pandas
- Scikit-learn

## Model Development Workflow

1. Created a dataset using Pandas.
2. Separated input features (X) and target variable (y).
3. Split the dataset into training and testing sets using train_test_split().
4. Applied StandardScaler for feature scaling.
5. Created a KNN classifier with 3 neighbors.
6. Trained the model using fit().
7. Generated predictions using predict().
8. Evaluated the model using accuracy_score() and confusion_matrix().
9. Tested the trained model on a new employee record.

## Evaluation

The model was evaluated using:

- Accuracy Score
- Confusion Matrix

The dataset is very small and manually created, so the evaluation results should be treated as a learning demonstration rather than evidence of real-world predictive performance.

## Key Learning Outcomes

Through this implementation, I practised:

- Preparing a dataset using Pandas.
- Separating features and target variables.
- Splitting data into training and testing sets.
- Applying feature scaling with StandardScaler.
- Training a KNN classification model.
- Evaluating classification predictions.
- Making predictions for new observations.

## Project Status

Completed as an independent learning exercise.

More machine learning implementations will be added as I progress.
