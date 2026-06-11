# Fraud Detection Graph Intelligence Platform

## Overview

This project is a hybrid fraud detection system that combines:

* Autoencoder-based anomaly detection
* Isolation Forest anomaly detection
* Graph-based fraud intelligence
* Rule-based fraud decision engine

The objective is to identify suspicious financial transactions by analyzing transaction behavior, statistical anomalies, and hidden relationships between cards, devices, merchants, and locations.

---

# Architecture

```text
Transaction Data
        |
        v
+----------------+
| Autoencoder    |
+----------------+
        |
        v
   AE Score
        |
        v
+----------------+
| Isolation      |
| Forest         |
+----------------+
        |
        v
  ISO Score
        |
        v
+----------------+
| Fraud Graph    |
+----------------+
        |
        v
 Graph Score
        |
        v
+----------------+
| Risk Engine    |
+----------------+
        |
        v
Final Fraud Score
        |
        v
ACCEPT / ESCALATE / DECLINE
```

---

# Dataset

The dataset contains transaction-level information.

## Columns

| Column            | Description                   |
| ----------------- | ----------------------------- |
| transaction_id    | Unique transaction identifier |
| card_id           | Card identifier               |
| amount            | Transaction amount            |
| currency          | Transaction currency          |
| merchant_id       | Merchant identifier           |
| merchant_category | Merchant category             |
| location          | Transaction location          |
| device_id         | Device identifier             |
| channel           | Payment channel               |
| timestamp         | Transaction timestamp         |
| risk_score        | Existing risk score           |
| is_fraud          | Ground truth fraud label      |

Dataset Statistics:

* Total Transactions: 500
* Fraud Transactions: 83
* Fraud Percentage: 16.6%

---

# Project Structure

```text
frauddetection/

│
├── data/
│   ├── transactions.csv
│   ├── with_ae_scores.csv
│   ├── with_iso_scores.csv
│   └── final_features.csv
│
├── models/
│   ├── autoencoder.py
│   ├── generate_ae_scores.py
│   └── isolation_forest.py
│
├── graph/
│   └── fraud_graph.py
│
├── models/
│   ├── autoencoder.keras
│   ├── scaler.pkl
│   └── encoders.pkl
│
├── main.py
│
├── requirements.txt
│
└── README.md
```

---

# Model Components

## 1. Autoencoder

Purpose:

Learn the normal behavior of transactions.

The Autoencoder is trained only on non-fraudulent transactions.

### Workflow

Input Features:

* amount
* currency
* merchant_category
* location
* device_id
* channel
* risk_score

Network Structure:

```text
Input
  ↓
Dense(32)
  ↓
Dense(16)
  ↓
Bottleneck(8)
  ↓
Dense(16)
  ↓
Dense(32)
  ↓
Output
```

The reconstruction error becomes the anomaly score.

Output:

```text
ae_score
```

Higher score = More suspicious transaction.

---

## 2. Isolation Forest

Purpose:

Detect statistical outliers.

The Isolation Forest isolates unusual observations using random partitioning.

Output:

```text
iso_score
```

Higher score = More anomalous transaction.

---

## 3. Fraud Graph Intelligence

Purpose:

Detect hidden fraud patterns and relationships.

Nodes:

* Card
* Device
* Merchant
* Location

Example:

```text
CARD_A
   |
DEVICE_X
   |
CARD_B
```

Multiple cards sharing a device may indicate fraudulent activity.

NetworkX is used to build the graph.

Degree Centrality is calculated to measure suspicious connectivity.

Output:

```text
graph_score
```

Higher score = More suspicious relationship.

---

## 4. Risk Engine

The final fraud score is calculated by combining all components.

Formula:

Final Score =
0.4 × AE Score
+
0.4 × ISO Score
+
0.2 × Graph Score

The final score ranges from 0 to 1.

---

# Decision Engine

The system classifies transactions into three categories.

## ACCEPT

Condition:

```python
score < 0.50
```

Action:

Allow transaction.

---

## ESCALATE

Condition:

```python
0.50 <= score < 0.75
```

Action:

Send transaction for manual review.

---

## DECLINE

Condition:

```python
score >= 0.75
```

Action:

Block transaction.

---

# Installation

Create Virtual Environment

```bash
python -m venv .venv
```

Activate Environment

Windows:

```bash
.venv\Scripts\activate
```

Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Execution Steps

## Step 1

Train Autoencoder

```bash
python models/autoencoder.py
```

Generated Files:

```text
models/autoencoder.keras
models/scaler.pkl
models/encoders.pkl
```

---

## Step 2

Generate Autoencoder Scores

```bash
python models/generate_ae_scores.py
```

Generated File:

```text
data/with_ae_scores.csv
```

---

## Step 3

Run Isolation Forest

```bash
python models/isolation_forest.py
```

Generated File:

```text
data/with_iso_scores.csv
```

---

## Step 4

Generate Graph Scores

```bash
python graph/fraud_graph.py
```

Generated File:

```text
data/final_features.csv
```

---

## Step 5

Generate Final Fraud Decisions

```bash
python main.py
```

Output:

```text
transaction_id
card_id
final_score
decision
is_fraud
```

---

# Sample Output

```text
transaction_id  final_score  decision

T-1299          0.80         DECLINE
T-1360          0.72         ESCALATE
T-1435          0.68         ESCALATE
T-1369          0.49         ACCEPT
```

---

# Technologies Used

* Python
* Pandas
* NumPy
* TensorFlow
* Scikit-Learn
* NetworkX
* Joblib

---

# Future Enhancements

* Graph Neural Networks (GNN)
* Real-time Kafka Streaming
* LLM-based Fraud Explanation
* Fraud Ring Detection
* SHAP Explainability
* Neo4j Graph Database Integration
* REST API Deployment using FastAPI

---

# Author

Developed as a Hybrid AI Fraud Detection Platform combining anomaly detection, graph intelligence, and decision orchestration for financial fraud analysis.
