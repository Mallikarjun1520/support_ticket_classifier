support_ticket_classifier

XLM-RoBERTa FastAPI React

Contents

- [Overview](#overview)
- [Key Features](#features)
- [Architecture](#architecture)
- [Application Flow](#flow)
- [Dataset](#dataset)
- [Model Development](#models)
- [Evaluation](#evaluation)
- [Tech Stack](#stack)
- [Project Structure](#structure)
- [Database Schema](#database)
- [Local Setup](#setup)
- [Future Work](#future)

Applied ML · Full-Stack · NLP

# IT Support Ticket Classifier

An end-to-end intelligent classification system using fine-tuned XLM-RoBERTa to automatically route IT support tickets — with confidence-based human review, persistent history, and an analytics dashboard.

47,837Training tickets

8Categories

89.76%Accuracy

65%Auto-route threshold

## ◎Overview

IT support teams receive large volumes of tickets covering hardware issues, access problems, storage, HR support, software, and other operational requests. Manually categorizing these tickets is time-consuming and inconsistent.

This project addresses that problem using Natural Language Processing (NLP) and supervised machine learning to classify incoming support tickets into eight predefined categories. The system combines an XLM-RoBERTa transformer classifier with a TF-IDF baseline, a FastAPI backend, a React dashboard, and Supabase for persistent ticket management.

## ★Key Features

🤖

Automated Classification

Predicts the appropriate category for incoming support tickets using fine-tuned XLM-RoBERTa.

🌐

Multilingual Model

XLM-RoBERTa handles cross-lingual input without additional language-specific preprocessing.

⚖️

Baseline Comparison

TF-IDF + Logistic Regression evaluated against the transformer for a fair benchmark.

🔀

Confidence-Based Routing

High-confidence predictions auto-classify; low-confidence ones enter the human review queue.

👤

Human-in-the-Loop

Reviewers can inspect and correct predictions before resolving tickets.

📊

Analytics Dashboard

Category distribution, ticket status, confidence, and inference latency in one view.

🗄️

Persistent History

All predictions and review corrections stored in Supabase with RLS enabled.

⚡

REST API

FastAPI backend with auto-generated OpenAPI docs at `/docs`.

## ◈System Architecture

The system is composed of four loosely coupled layers: a React frontend, a FastAPI inference backend, a fine-tuned transformer model, and a Supabase persistence layer.

High-Level Architecture

```mermaid
graph TB
    subgraph Client["🖥️  Client Layer"]
        UI[React + Vite Dashboard]
    end

    subgraph API["⚙️  API Layer — FastAPI"]
        EP["/predict endpoint"]
        DB_MOD[database.py]
        ML[model_loader.py]
    end

    subgraph Model["🧠  ML Layer"]
        TOK[XLM-RoBERTa Tokenizer]
        XLMR[XLM-RoBERTa Classifier\nFacebookAI/xlm-roberta-base]
        TFIDF[TF-IDF Baseline\nLogistic Regression]
    end

    subgraph Storage["🗄️  Storage Layer — Supabase"]
        T1[tickets table]
        T2[ticket_reviews table]
    end

    UI -->|HTTP POST /classify| EP
    EP --> ML
    ML --> TOK
    TOK --> XLMR
    XLMR -->|category + confidence| EP
    EP -->|read/write| DB_MOD
    DB_MOD --> T1
    DB_MOD --> T2
    UI -->|GET /tickets| EP

    style Client fill:#1f3a5f,stroke:#2f81f7,color:#e6edf3
    style API fill:#12261d,stroke:#3fb950,color:#e6edf3
    style Model fill:#2d1f4a,stroke:#bc8cff,color:#e6edf3
    style Storage fill:#2d1f00,stroke:#d29922,color:#e6edf3
          
```

## →Application Flow

Ticket processing follows a linear pipeline. The confidence threshold (65%) determines whether a prediction is auto-accepted or escalated for human review.

Ticket Processing Pipeline

```mermaid
flowchart TD
    A([👤 User submits ticket]) --> B[React Dashboard]
    B -->|POST /classify\nJSON body| C[FastAPI Backend]
    C --> D[Tokenize input\nmax_len=128]
    D --> E[XLM-RoBERTa\nForward pass]
    E --> F[Softmax → class probabilities]
    F --> G[Extract predicted label\n+ confidence score]
    G --> H{Confidence ≥ 65%?}

    H -->|Yes| I[✅ Auto-Classified\nstatus = resolved]
    H -->|No| J[🔍 Human Review Queue\nstatus = pending]

    J --> K[Reviewer inspects prediction]
    K --> L{Accept or\nCorrect?}
    L -->|Accept| M[Mark resolved\nkeep predicted label]
    L -->|Correct| N[Override with\ncorrect category]
    N --> O[Persist correction\nto ticket_reviews]

    I --> P[(Supabase\ntickets table)]
    M --> P
    O --> P

    P --> Q[React Dashboard\nAnalytics + History]

    style A fill:#1f3a5f,stroke:#2f81f7,color:#e6edf3
    style H fill:#2d1f00,stroke:#d29922,color:#e6edf3
    style I fill:#12261d,stroke:#3fb950,color:#e6edf3
    style J fill:#3d1515,stroke:#f85149,color:#e6edf3
    style P fill:#2d1f4a,stroke:#bc8cff,color:#e6edf3
    style Q fill:#1f3a5f,stroke:#2f81f7,color:#e6edf3
          
```

ML Inference Detail

```mermaid
sequenceDiagram
    participant UI as React Frontend
    participant API as FastAPI
    participant ML as model_loader.py
    participant DB as Supabase

    UI->>API: POST /classify {text: "..."}
    API->>ML: load_model() if not cached
    ML-->>API: model + tokenizer ready
    API->>ML: tokenize(text, max_length=128)
    ML-->>API: input_ids, attention_mask
    API->>ML: model(input_ids)
    ML-->>API: logits tensor
    API->>API: softmax(logits) → probs
    API->>API: argmax(probs) → label, score
    API->>DB: INSERT into tickets
    DB-->>API: ticket_id
    API-->>UI: {category, confidence, ticket_id, latency_ms}
    UI->>UI: route based on confidence threshold
          
```

## ◉Dataset

The 47K dataset contains **47,837 support tickets** distributed across eight categories. A group-aware splitting strategy was used to keep identified template clusters together across partitions.

| Category | Tickets | Share |
| --- | --- | --- |
| Hardware | 13,573 | 28.4% |
| HR Support | 10,915 | 22.8% |
| Access | 7,125 | 14.9% |
| Miscellaneous | 7,053 | 14.7% |
| Storage | 2,828 | 5.9% |
| Purchase | 2,464 | 5.2% |
| Internal Project | 2,119 | 4.4% |
| Administrative rights | 1,760 | 3.7% |
| Total | 47,837 |  |

### Dataset Split

| Partition | Records | Share |
| --- | --- | --- |
| Training | 33,369 | 69.8% |
| Validation | 6,674 | 13.9% |
| Testing | 7,794 | 16.3% |
| Total | 47,837 |  |

⚠️

**Evaluation caveat:** The Purchase PO template cluster was entirely assigned to the test partition, while the HR timecard reminder cluster was assigned to validation. This affects the test distribution and should be considered when interpreting model performance. The dataset is not included in this repository.

## ◆Model Development

Two classification approaches were implemented and evaluated against the same held-out test partition.

Model Comparison Overview

```mermaid
flowchart LR
    RAW[Raw Ticket Text] --> PRE[Preprocessing]

    subgraph Baseline["Approach 1 · TF-IDF Baseline"]
        PRE --> TFIDF[TF-IDF Vectorizer\nmax_features=50k]
        TFIDF --> LR[Logistic Regression]
        LR --> P1[Prediction + Confidence]
    end

    subgraph Transformer["Approach 2 · XLM-RoBERTa"]
        PRE --> TOK[Tokenizer\nmax_len=128]
        TOK --> XLM[FacebookAI/xlm-roberta-base\n3 epochs · lr=2e-5 · batch=8]
        XLM --> SOFT[Softmax probabilities]
        SOFT --> P2[Prediction + Confidence]
    end

    P1 --> EVAL[Evaluation\nAccuracy · F1]
    P2 --> EVAL

    style Baseline fill:#2d1f00,stroke:#d29922,color:#e6edf3
    style Transformer fill:#2d1f4a,stroke:#bc8cff,color:#e6edf3
          
```

### XLM-RoBERTa Hyperparameters

| Parameter | Value |
| --- | --- |
| Base model | FacebookAI/xlm-roberta-base |
| Epochs | 3 |
| Learning rate | 2e-5 |
| Batch size | 8 |
| Max sequence length | 128 |
| Weight decay | 0.01 |
| Random seed | 42 |

## ◎Evaluation

Both models were evaluated on the same held-out test partition. XLM-RoBERTa outperformed the TF-IDF baseline across all three metrics.

Accuracy

89.76%

+1.86pp

Macro F1

88.44%

+1.41pp

Weighted F1

89.73%

+1.81pp

| Metric | TF-IDF + LR | XLM-RoBERTa | Δ |
| --- | --- | --- | --- |
| Accuracy | 87.90% | 89.76% | +1.86pp |
| Macro F1 | 87.03% | 88.44% | +1.41pp |
| Weighted F1 | 87.92% | 89.73% | +1.81pp |

ℹ️

These results represent one fixed evaluation split and should not be interpreted as proof of statistical significance or universal generalization.

## ⬡Tech Stack

Language

Python 3.10+

NLP Model

XLM-RoBERTa

Deep Learning

PyTorch

ML Baseline

Scikit-learn

Backend

FastAPI

Frontend

React + Vite

Database

Supabase

API protocol

REST / JSON

Version Control

Git + GitHub

## ◫Project Structure

support-ticket-classifier/

├── api/ — original 7-class backend (legacy)

├── api_47k/ — production 8-class backend

├── main.py FastAPI app + endpoints

├── database.py Supabase client + queries

└── model_loader.py model/tokenizer loading

├── frontend_47k/ — React dashboard

├── src/

├── public/

└── package.json

├── models/ — model weights (not committed)

├── baseline_47k/

├── xlm_roberta_47k/ ← required for inference

└── xlm_roberta/

├── data/processed/

├── experiments/baseline_47k/

├── results/

├── src/

├── .env.example

└── README.md

ℹ️

Model weights, datasets, and environment-specific files are excluded from version control.

## ⬢Database Schema

Supabase powers persistence with Row Level Security (RLS) enabled. The backend uses a server-side secret key for all database access — never exposed to the frontend.

tickets

id

uuidPK

texttext

predicted_categorytext

confidencefloat

statustext

latency_msfloat

created_attimestamptz

ticket_reviews

id

uuidPK

ticket_iduuid · FK

original_predictiontext

corrected_categorytext

reviewertext

reviewed_attimestamptz

## ▷Local Setup

📋

**Prerequisites:** Python 3.10+, Node.js + npm, Git, a Supabase project, and trained model files in `models/xlm_roberta_47k/`.

1. 1

   Clone the repository

   ```
   git clone https://github.com/Mallikarjun1520/support_ticket_classifier.git
   cd support_ticket_classifier
   ```
2. 2

   Configure environment variables

   Copy `.env.example` to `.env` and fill in your Supabase credentials.

   ```
   SUPABASE_URL=your_supabase_project_url
   SUPABASE_KEY=your_supabase_secret_key
   ```

   ⚠️

   Never expose the Supabase secret key in frontend code or commit it to GitHub.
3. 3

   Set up the Python environment

   ```
   # Create and activate a virtual environment
   python -m venv .venv

   # Windows
   .venv\Scripts\Activate.ps1

   # macOS / Linux
   source .venv/bin/activate

   # Install dependencies
   pip install -r requirements.txt
   ```
4. 4

   Place model weights

   Ensure trained model files are available at:

   ```
   models/xlm_roberta_47k/
     ├── config.json
     ├── pytorch_model.bin
     └── tokenizer files
   ```
5. 5

   Start the FastAPI backend

   ```
   uvicorn api_47k.main:app --reload
   ```

   Backend: `http://127.0.0.1:8000` · API docs: `http://127.0.0.1:8000/docs`
6. 6

   Start the React frontend

   ```
   cd frontend_47k
   npm install
   npm run dev
   ```

   Frontend: `http://localhost:5173`

## ◇Future Improvements

Probability calibration & threshold optimization Expanded multilingual dataset evaluation Improved generalization across ticket templates Model quantization & inference optimization Automated model monitoring Production deployment & authentication

🚦

**Project status:** Implemented and tested locally — classification, database persistence, confidence-based routing, human review, and ticket resolution history are all functional. The 65% confidence threshold is a provisional setting, not a statistically calibrated value. **Public deployment not currently available.**

Mallikarjun

[github.com/Mallikarjun1520](https://github.com/Mallikarjun1520)

Applied ML · Full-Stack Software Engineering