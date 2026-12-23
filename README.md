
# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is an end-to-end AI-powered customer support and refund-risk analysis system built using synthetic Swiggy order, customer, and support-ticket data.

The project combines:

- Data auditing, cleaning, and exploratory data analysis.
- Customer segmentation using K-Means clustering.
- Refund-risk prediction using Logistic Regression, Random Forest, and XGBoost.
- Hyperparameter tuning and classification threshold optimization.
- Support-ticket classification using TF-IDF and MiniLM embeddings.
- Policy-based semantic retrieval using Sentence Transformers.
- A deterministic mock LLM for policy-grounded responses.
- A ReAct-style support agent with tools and conversation memory.
- FastAPI endpoints for prediction, ticket triage, and customer support.

All business data is synthetic. No paid LLM APIs or external paid services are used.

## Setup

### Requirements

- Python 3.11
- Git
- Windows, Linux, or macOS
- CPU-compatible PyTorch

### Installation

Clone the repository:

```bash
git clone https://github.com/AariyaPS/Swiggy-Care-Copilot.git
cd Swiggy-Care-Copilot
```

Create and activate a virtual environment:

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first execution of the NLP and embedding modules may download NLTK resources and the MiniLM pretrained model.

## How to reproduce

Run the following commands from the repository root in the specified order.

# 1. Generate synthetic raw data
python src/generate_data.py

# 2. Audit, clean, and perform EDA
python -m src.data

# 3. Engineer features
python -m src.features

# 4. Customer segmentation
python -m src.segments

# 5. Train baseline models
python -m src.train

# 6. Tune models
python -m src.tune

# 7. Optimize classification threshold
python -m src.threshold

# 8. Analyze models
python -m src.model_analysis

# 9. Generate refund-risk predictions
python -m src.predict

# 10. Classify support tickets
python -m src.text

# 11. Evaluate policy retrieval and RAG
python -m src.rag

# 12. Evaluate the support agent
python -c "from src.agent import run_evaluation; run_evaluation()"

# 13. Evaluate API endpoints
python -m src.api_evaluation

# 14. Benchmark inference performance
python -m src.benchmark

# 15. Start the API
python -m uvicorn app:app --reload

Open the interactive API documentation:

http://127.0.0.1:8000/docs

Health endpoint:

http://127.0.0.1:8000/health

## Repository layout

```text
Swiggy-Care-Copilot/
|
|-- app.py
|-- README.md
|-- requirements.txt
|
|-- data/
|   |-- raw/
|   |   |-- orders.csv
|   |   |-- tickets.csv
|   |   |-- policies.md
|   |
|   |-- processed/
|
|-- src/
|   |-- generate_data.py
|   |-- data.py
|   |-- features.py
|   |-- segments.py
|   |-- train.py
|   |-- tune.py
|   |-- threshold.py
|   |-- model_analysis.py
|   |-- predict.py
|   |-- text.py
|   |-- rag.py
|   |-- llm.py
|   |-- tools.py
|   |-- memory.py
|   |-- agent.py
|   |-- api_evaluation.py
|   |-- benchmark.py
|
|-- models/
|   |-- model_registry.md
|   |-- serialized model artifacts
|
|-- prompts/
|   |-- system_prompt.md
|
|-- docs/
|   |-- data_audit.md
|   |-- eda_findings.md
|   |-- segmentation_report.md
|   |-- modelling_report.md
|   |-- text_report.md
|   |-- rag_report.md
|   |-- agent_report.md
|   |-- api_log.md
|   |-- performance_report.md
|   |-- model_analysis_report.md
|   |-- threshold_report.md
```

## Versions used

| Component | Version |
|---|---|
| Python | 3.11.9 |
| NumPy | 1.26.4 |
| Pandas | 2.2.3 |
| Scikit-learn | 1.5.2 |
| XGBoost | 2.1.4 |
| PyTorch | 2.5.1 |
| Sentence Transformers | 3.3.1 |
| NLTK | 3.9.1 |
| FastAPI | 0.168.4 |
| Uvicorn | 0.58.0 |
| Pydantic | 2.14.4 |

## Results summary

### Part A: Data analysis

- Original orders: 4,080.
- Duplicate records identified: 80.
- Cleaned unique orders: 4,000.
- Missing numerical values handled through median imputation.
- Outliers identified and flagged rather than indiscriminately removed.
- Feature engineering produced 43 columns.

### Part B: Machine learning

- Customer segmentation: K-Means with 3 selected clusters.
- Customers segmented: 1,048.
- Models evaluated: Logistic Regression, Random Forest, and XGBoost.
- Tuned XGBoost cross-validation ROC-AUC: 0.7759.
- Tuned Random Forest cross-validation ROC-AUC: 0.7566.
- Selected classification threshold: 0.20.
- False-negative cost: INR 120.
- False-positive cost: INR 15.

### Part C: Ticket classification

- Ticket dataset: 900 records.
- Categories: 6.
- TF-IDF Logistic Regression accuracy: 98%.
- TF-IDF macro-F1: approximately 0.9833.
- MiniLM embeddings: 384 dimensions.
- MiniLM + MLP accuracy: 98%.

### Part D: Retrieval-augmented generation

- Policy sections: 12.
- Embedding dimensions: 384.
- Section-based semantic retrieval Hit@1: 100%.
- Section-based semantic retrieval Hit@3: 100%.
- In-scope policy answer tests: 12/12 correct.
- Out-of-scope refusal tests: 3/3 successful.
- Similarity rejection threshold: 0.30.

### Part E: Agent and memory

- Architecture: Perceive, Reason, Act, Observe.
- Tools: order lookup, compensation check, refund-risk prediction, policy retrieval.
- Memory: conversation buffer, key facts, and semantic recall.
- Evaluation scenarios: 8/8 passed.
- Multi-turn conversation supports order and customer context retention.

### Part F: API and performance

- FastAPI endpoints: 4.
- API evaluation: 8/8 passed.
- Individual predictions benchmarked: 100.
- Batch predictions: 4,000.
- Individual average latency: 42.342 ms/order.
- Batch average latency: 0.0307 ms/order.
- Maximum individual-versus-batch probability difference: 0.0.

Detailed experiment results are available in the `docs/` directory.

## Model card

### Model purpose

Predict whether an order may require refund-related attention and assist customer support teams with ticket classification and policy-grounded responses.

### Intended use

- Refund-risk prioritization.
- Customer support triage.
- Order-specific compensation checks.
- Policy question answering.
- Human-assisted customer service.

### Model details

- Champion model: tuned XGBoost.
- Model version: v2.
- Classification threshold: 0.20.
- Input: engineered order features.
- Output: refund probability and risk classification.

### Limitations

The dataset is synthetic and does not represent real Swiggy production traffic.

Important target leakage limitation:

The features `actual_delivery_min`, `delay_min`, and `delay_ratio` are only available after delivery or after the delay event. Therefore, the current refund-risk model is appropriate for post-delivery or delay-event prioritization, not for predicting refund risk before delivery.

The model requires independent validation on representative real-world data before operational deployment.

A high-risk prediction is a prioritization signal, not proof that a refund is warranted.

## Monitoring and retraining

The following monitoring signals should be tracked:

| Signal | Suggested trigger | Action |
|---|---|---|
| Feature drift | Population Stability Index (PSI) above 0.20 | Investigate input distribution changes |
| Prediction performance | ROC-AUC drops by more than 0.05 from validation baseline | Evaluate and retrain |
| Calibration | Predicted and observed refund rates diverge materially | Recalibrate probabilities |
| False-negative rate | Sustained increase in missed refund cases | Review threshold and training data |
| API reliability | Error rate above 2% | Investigate API failures and dependencies |

### Retraining procedure

1. Collect and validate updated representative data.
2. Repeat data cleaning and feature engineering.
3. Retrain baseline and candidate models.
4. Run cross-validation and independent holdout evaluation.
5. Check fairness, calibration, and feature leakage.
6. Compare the candidate with the existing champion.
7. Register the new model version only after validation.
8. Retain the previous model for rollback.

## Versioning

Git is used for source-code and documentation version control.

- The project uses one primary branch: `main`.
- Each assignment part has descriptive commits.
- Model artifacts are versioned using names such as `model_v1.pkl` and `model_v2.pkl`.
- `models/model_registry.md` records model metadata, configuration, and evaluation results.
- Generated datasets and model artifacts are stored separately from source code.

For larger future datasets and model artifacts, a DVC-style workflow can be introduced to track data and model versions without storing every large binary in Git.

## Responsible AI checklist

- [x] Synthetic data used for development and evaluation.
- [x] Sensitive personal information is not intentionally used as a model feature.
- [x] Data quality and missing values are audited.
- [x] Potential feature leakage is documented.
- [x] Model performance is evaluated using multiple metrics.
- [x] Group-level performance differences are examined.
- [x] Low-confidence policy retrieval is rejected instead of inventing answers.
- [x] High-risk cases are intended for human review rather than automatic refund rejection.

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | API health status |
| POST | `/predict-risk` | Refund-risk prediction |
| POST | `/triage` | Support ticket classification |
| POST | `/ask` | Conversational support agent |

### Example: Refund-risk request

```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861"
}
```

### Example: Ticket triage request

```json
{
  "text": "My order is very late and delivery is delayed"
}
```

### Example: Support-agent request

```json
{
  "session_id": "customer-session-001",
  "message": "My order ORD000266 was very late."
}
```

---

**Project status:** Parts A, B, C, D, E, and F implemented and evaluated locally.
