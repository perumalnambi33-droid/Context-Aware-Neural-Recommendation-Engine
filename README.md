# Context-Aware Neural Recommendation Engine

## Overview

The Context-Aware Neural Recommendation Engine is a production-style recommendation system built using PySpark, TensorFlow Recommenders (TFRS), Redis, FAISS, FastAPI, Streamlit, Apache Airflow, and Locust.

The system generates personalized article/product recommendations using a Two-Tower Deep Learning architecture and Approximate Nearest Neighbor (ANN) retrieval.

---

# Project Objectives

* Build a scalable recommendation engine.
* Train a Two-Tower Neural Network using customer and item interactions.
* Generate user and item embeddings.
* Store embeddings in Redis Feature Store.
* Retrieve recommendations using FAISS ANN Search.
* Serve recommendations through FastAPI.
* Visualize recommendations using Streamlit.
* Automate retraining and embedding updates using Apache Airflow.
* Validate scalability using Locust stress testing.

---

# Technology Stack

| Component            | Technology              |
| -------------------- | ----------------------- |
| Data Processing      | PySpark                 |
| Deep Learning        | TensorFlow Recommenders |
| Feature Store        | Redis                   |
| Vector Search        | FAISS                   |
| API Layer            | FastAPI                 |
| Frontend             | Streamlit               |
| Scheduling           | Apache Airflow          |
| Stress Testing       | Locust                  |
| Programming Language | Python 3.11             |

---

# System Architecture

```text
                    ┌────────────────────┐
                    │ H&M Dataset        │
                    │ Customers          │
                    │ Articles           │
                    │ Transactions       │
                    └─────────┬──────────┘
                              │
                              ▼
                 ┌────────────────────────┐
                 │ PySpark Data Pipeline  │
                 │ Cleaning & Features    │
                 └─────────┬──────────────┘
                           │
                           ▼
              ┌─────────────────────────────┐
              │ Two-Tower Deep Learning     │
              │ TensorFlow Recommenders     │
              └───────┬───────────┬─────────┘
                      │           │
                      ▼           ▼
             User Embeddings   Item Embeddings
                      │           │
                      │           ▼
                      │   ┌───────────────┐
                      │   │ FAISS Index   │
                      │   └───────┬───────┘
                      │           │
                      ▼           │
              Redis Feature Store │
                      │           │
                      └─────┬─────┘
                            ▼
                    FastAPI Service
                            │
                            ▼
                      Streamlit UI
                            │
                            ▼
                    Recommended Items
```

---

# Project Structure

```text
Context-Aware-Neural-Recommendation-Engine
│
├── data/
│
├── models/
│   ├── ann_index.faiss
│   ├── item_embeddings.npy
│   ├── item_ids.npy
│   ├── item_vocab.npy
│   ├── user_embeddings.npy
│   └── user_ids.npy
│
├── dags/
│   ├── recsys_airflow_dag.py
│   └── windows_scheduler.py
│
├── src/
│   ├── data_ingestion.py
│   ├── data_preprocessing.py
│   ├── feature_engg.py
│   ├── data_preparation.py
│   ├── train_two_tower_model.py
│   ├── recommender_index.py
│   ├── redis_sync.py
│   ├── serve_api.py
│   ├── streamlit.py
│   ├── stress_test.py
│   └── evaluation.py
│
├── README.md
└── requirements.txt
```

---

# Data Pipeline

## Step 1: Data Ingestion

Loads:

* customers.csv
* articles.csv
* transactions_train.csv

using PySpark.

---

## Step 2: Data Preprocessing

* Null handling
* Feature selection
* Data cleaning
* Type conversion

---

## Step 3: Feature Engineering

Customer Features:

* customer_id
* age
* club_member_status
* purchase_month

Item Features:

* article_id

---

## Step 4: Data Preparation

Creates TensorFlow datasets for training.

---

# Model Architecture

## Two-Tower Network

### User Tower

Inputs:

* customer_id
* age
* purchase_month
* club_member_status

Output:

* 64-dimensional user embedding

### Item Tower

Inputs:

* article_id

Output:

* 64-dimensional item embedding

---

# Training Pipeline

Run:

```bash
python src/train_two_tower_model.py
```

Outputs:

```text
models/
├── user_embeddings.npy
├── user_ids.npy
├── item_embeddings.npy
├── item_ids.npy
├── item_vocab.npy
```

---

# Redis Feature Store

User embeddings are synchronized into Redis.

Run:

```bash
python src/redis_sync.py
```

Redis Key Format:

```text
user_embedding:<customer_id>
```

Example:

```text
user_embedding:00211fdd9b0c202c157eba0bcc7e05c175211ddbfa22533c4ff4cfb7b66a1867
```

---

# FAISS ANN Retrieval

Build FAISS index:

```bash
python src/recommender_index.py
```

Output:

```text
models/ann_index.faiss
```

Purpose:

* Fast nearest-neighbor search
* Top-K recommendation retrieval

---

# FastAPI Recommendation Service

Start API:

```bash
uvicorn src.serve_api:app --reload
```

API Endpoint:

```text
GET /recommend/{customer_id}
```

Example:

```text
http://127.0.0.1:8000/recommend/00211fdd9b0c202c157eba0bcc7e05c175211ddbfa22533c4ff4cfb7b66a1867
```

Response:

```json
{
  "customer_id": "...",
  "recommendations": [
    "0567813002",
    "0624543061",
    "0533294014"
  ]
}
```

---

# Streamlit Dashboard

Launch:

```bash
streamlit run src/streamlit.py
```

Features:

* Customer ID Input
* Context Simulation
* Recommendation Generation
* Recommendation Cards
* System Architecture Visualization

---

# Apache Airflow Automation

## Daily Embedding Update

Runs:

```bash
python src/redis_sync.py
```

Schedule:

```text
Daily
```

## Weekly Model Retraining

Runs:

```bash
python src/train_two_tower_model.py
```

Followed by:

```bash
python src/recommender_index.py
```

Schedule:

```text
Weekly
```

---

# Stress Testing

Tool:

Locust

Run:

```bash
locust -f src/stress_test.py --host=http://127.0.0.1:8000
```

Results:

* 50 Concurrent Users
* 1153+ Requests
* 0% Failures
* Average Response Time: 32 ms

---

# Performance Summary

| Metric             | Result             |
| ------------------ | ------------------ |
| Users Tested       | 50                 |
| Requests Processed | 1153+              |
| Failure Rate       | 0%                 |
| Avg Response Time  | 32 ms              |
| Redis Sync         | 1.36 Million Users |
| ANN Search         | FAISS              |

---

# Future Enhancements

* Real-Time Streaming Recommendations
* User Feedback Loop
* Online Learning
* Kubernetes Deployment
* Dockerized Architecture
* A/B Testing Framework

---

# Author

Perumal Nambi, somadharshini

B.Sc Artificial Intelligence & Machine Learning

Context-Aware Neural Recommendation Engine Internship Project
