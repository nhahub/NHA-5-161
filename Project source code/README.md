# E-commerce Intelligence Platform

### DEPI Graduation Project | Data Science Track

An integrated Machine Learning platform developed as a **graduation project under the Digital Egypt Pioneers Initiative (DEPI)**.

The project applies Data Science and Machine Learning techniques to E-commerce analytics, providing three independent intelligent modules for customer segmentation, customer churn prediction, and sales forecasting through an interactive Streamlit application.

---

## Project Overview

The E-commerce Intelligence Platform aims to transform transactional data into meaningful business insights and predictive analytics.

The platform consists of three independent Machine Learning modules, each with its own dataset, preprocessing workflow, trained model, and prediction pipeline.

### 1. Customer Segmentation

**Objective:** Identify customer groups based on their purchasing behavior to support targeted marketing strategies and customer relationship management.

- Dataset: Online Retail II
- Algorithm: K-Means Clustering
- Number of clusters: 4
- Features:
  - Recency
  - Frequency
  - Monetary
  - Average Order Value
  - Tenure
  - Unique Products

**Identified Customer Segments:**

| Cluster | Segment               |
| ------- | --------------------- |
| 0       | Lost / Low-Engagement |
| 1       | High-Value Loyal      |
| 2       | New Customers         |
| 3       | Regular Customers     |

The pipeline applies logarithmic transformation, feature scaling, and K-Means clustering to assign customers to meaningful segments.

### 2. Customer Churn Prediction

**Objective:** Identify customers who are likely to stop purchasing, helping businesses develop proactive customer retention strategies.

- Dataset: UCI Online Retail
- Algorithm: Random Forest Classifier
- Hyperparameter Tuning: GridSearchCV
- Imbalance Handling: Balanced Class Weights

**Input Features:**

- Recency
- Frequency
- Monetary
- Average Order Value
- Total Quantity
- Tenure

**Model Evaluation:**

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 64.99% |
| Precision | 52.86% |
| Recall    | 74.06% |
| F1-Score  | 61.69% |
| ROC-AUC   | 75.12% |

The module generates a churn probability and predicts the customer's churn status using a configurable classification threshold.

### 3. Sales Forecasting

**Objective:** Forecast future monthly product demand to support inventory planning and business decision-making.

- Dataset: Sample Superstore
- Forecasting Granularity: Monthly
- Forecast Horizon: 12 Months
- Target Variable: Monthly Quantity

**Selected Forecasting Strategies:**

| Product Category | Model                   |
| ---------------- | ----------------------- |
| Furniture        | Seasonal Naive          |
| Office Supplies  | Linear Regression       |
| Technology       | Random Forest Regressor |

**Test Set Evaluation:**

| Category        |   MAE |  RMSE |   MAPE |
| --------------- | ----: | ----: | -----: |
| Furniture       | 29.33 | 35.23 | 14.78% |
| Office Supplies | 87.30 | 98.84 | 17.88% |
| Technology      | 63.42 | 74.10 | 31.21% |

The forecasting pipeline uses historical demand, lag features, and rolling averages to generate recursive monthly predictions.

*Note: The forecasting target is quantity, not revenue. These are experimental test-set results.*

---

## Application Features

- Interactive Streamlit application.
- Customer segmentation and cluster identification.
- Customer churn probability prediction.
- Monthly demand forecasting by product category.
- Interactive forecast visualization.
- Downloadable forecasting results.
- Independent ML pipelines for each module.

---

## Technologies & Tools

| Category                | Technologies                              |
| ----------------------- | ----------------------------------------- |
| Programming Language    | Python                                    |
| Data Processing         | Pandas, NumPy                             |
| Machine Learning        | Scikit-learn                              |
| Algorithms              | K-Means, Random Forest, Linear Regression |
| Visualization           | Matplotlib, Seaborn                       |
| Application Development | Streamlit                                 |
| Model Persistence       | Joblib, Pickle                            |
| Development Environment | Jupyter Notebook, VS Code                 |

---

## Project Structure

```text
Project source code/
│
├── app/
│   ├── app.py
│
├── data/
│   ├── churn/
│   ├── forecasting/
│   └── segmentation/
│
├── models/
│   ├── churn/
│   ├── forecasting/
│   └── segmentation/
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── Customer_Segmentation.ipynb
│   └── ecommerc.ipynb
│
├── src/
│   ├── churn/
│   │   └── predictor.py
│   ├── forecasting/
│   │   └── predictor.py
│   └── segmentation/
│       └── predictor.py
│
└── README.md
```

---

## Machine Learning Workflow

Each module follows an independent development workflow:

1. Data collection and understanding.
2. Exploratory Data Analysis (EDA).
3. Data cleaning and preprocessing.
4. Feature engineering and selection.
5. Model development and training.
6. Model evaluation and hyperparameter tuning.
7. Model serialization and saving.
8. Integration into the Streamlit application.
9. Interactive prediction and visualization.

##

---

## Project Objectives

Through this graduation project, we aimed to:

- Apply practical Data Science and Machine Learning concepts to real-world E-commerce problems.
- Develop and evaluate different Machine Learning algorithms.
- Build independent predictive pipelines.
- Integrate trained models into an interactive application.
- Demonstrate how predictive analytics can support business decisions.

---

## Acknowledgment

This project was developed as part of the **Digital Egypt Pioneers Initiative (DEPI)** graduation project, providing an opportunity to apply the knowledge and practical skills gained throughout the Data Science learning journey.

---

## Project Information

**Project:** E-commerce Intelligence Platform
**Program:** Digital Egypt Pioneers Initiative (DEPI)
**Track:** Data Science
**Project Type:** Graduation Project
**Developers:** Hazem Ibrahim - Mohamed Qasim - Emad Wael - Omar Mohamed

---

*Turning E-commerce Data into Actionable Intelligence through Data Science and Machine Learning.*
