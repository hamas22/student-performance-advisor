# Student Performance Advisor

A comprehensive student performance prediction and advisory system leveraging Machine Learning, Graph Databases, RAG, and LangGraph agents.

## Project Overview

This system predicts student academic performance and provides personalized recommendations using an ensemble of AI technologies:

- **Machine Learning**: Predictive models for final grade prediction
- **Neo4j Graph Database**: Student relationships and pattern analysis
- **ChromaDB RAG**: Document retrieval for academic guidance
- **LangGraph Agent**: Conversational AI for personalized advising
- **Streamlit Frontend**: Interactive web interface

## Repository Structure

```
student-performance-advisor/
├── data/                 # Dataset & EDA
│   ├── dataset.csv       # Main dataset (5000 students)
│   ├── processed_data.csv # Preprocessed data
│   ├── eda.ipynb         # Exploratory Data Analysis notebook
│   └── documents/        # Academic documents
│
├── Ml/                   # Machine Learning
│   ├── train.py          # Model training script
│   ├── predict.py        # Prediction module
│   └── model.pkl         # Trained model
│
├── neo4j/                # Graph Database
│   └── queries.py        # Neo4j database operations
│
├── rag/                  # ChromaDB
│   ├── retrieval.py      # Document retrieval
│   └── documents/        # Academic resources
│
├── agent/                # LangGraph Agent
│   ├── tools.py          # Agent tools
│   └── graph.py          # Agent workflow
│
├── frontend/             # Streamlit Interface
│   └── app.py            # Frontend application
│
├── app.py                # Backend API
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variables template
├── .gitignore            # Git ignore file
└── README.md             # This file
```

## Dataset

The project uses the [Student Demographics Online Education DAOLAD dataset](https://www.kaggle.com/datasets/anlgrbz/student-demographics-online-education-dataoulad) containing 5000 student records with features:

- Demographics: gender, region, age, marital status
- Academic history: GPA, department, grade adaptation
- Financial status: debt, fee approval
- Course preferences: time, international student status

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Environment Configuration

```bash
cp .env.example .env
# Edit .env with your configuration
```

### 3. Train the Model

```bash
python -m Ml.train
```

### 4. Start the Backend API

```bash
python app.py
```

### 5. Launch the Frontend

```bash
streamlit run frontend/app.py
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/predict` | POST | Predict student final grade |
| `/api/analyze` | POST | Run full student analysis |
| `/api/risk` | POST | Assess academic risk |
| `/api/recommendations` | POST | Get recommendations |
| `/api/graph/search` | GET | Search Neo4j database |
| `/api/health` | GET | Health check |

## Team Members

- **Member 1**: Dataset & EDA
- **Member 2**: Machine Learning
- **Member 3**: Neo4j Graph Database
- **Member 4**: ChromaDB RAG
- **Member 5**: LangGraph Agent
- **Member 6**: Streamlit Frontend

## License

MIT License

## Citation

If you use this dataset or code, please cite:
> Anlgrbz, A. (2023). Student Demographics and Online Education Dataset. Kaggle.
