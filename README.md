
# Diabetes AI Assistant
### An Agentic AI System for Diabetes Risk Assessment and Medical Knowledge Retrieval

## 1. Overview

Diabetes AI Assistant is an educational AI-powered system that combines
Machine Learning, Retrieval-Augmented Generation (RAG), Knowledge Graphs,
and Agentic AI to provide interactive diabetes-related assistance.

Instead of relying on a single model, the system uses three independent
tools coordinated by a LangGraph agent.

The agent dynamically selects the appropriate tool based on the user's
question and combines the retrieved information into a natural-language
response.

**Important:** This project is designed for educational and informational
purposes. It does not provide medical diagnoses or replace professional
medical advice.

---

## 2. Main Features

- Diabetes risk prediction using a trained Random Forest classifier.
- Medical knowledge retrieval using ChromaDB and semantic search.
- Diabetes knowledge exploration using a Neo4j knowledge graph.
- Dynamic tool selection through a LangGraph agent.
- Conversational interaction with persistent conversation history.
- Local language model integration using Ollama.
- Structured tool outputs and error handling.
- Agent execution logging.
- Automated workflow tests.

---

## 3. System Architecture

The system consists of four main components.

### 3.1 Machine Learning Tool

The ML component uses the Pima Indians Diabetes dataset to train a
Random Forest classifier.

It accepts eight input features:

- Pregnancies
- Glucose
- BloodPressure
- SkinThickness
- Insulin
- BMI
- DiabetesPedigreeFunction
- Age

The model returns a diabetes risk prediction and probability.

The trained model is stored as:

`artifacts/diabetes_random_forest.joblib`

### 3.2 Vector Database Tool

The vector retrieval component uses:

- ChromaDB for persistent vector storage.
- Sentence Transformers for text embeddings.
- all-MiniLM-L6-v2 as the embedding model.

The knowledge base contains educational documents covering:

- Diabetes overview
- Diabetes prevention
- Diabetes risk factors
- Diabetes screening
- Diabetes symptoms
- Type 1 diabetes
- Type 2 diabetes

Documents are split into smaller chunks and converted into embeddings.

The resulting vectors are stored in:

`artifacts/chroma_db/`

The agent uses semantic search to retrieve relevant information.

### 3.3 Knowledge Graph Tool

The knowledge graph is implemented using Neo4j.

It represents diabetes-related medical concepts through nodes and
relationships.

Node categories:

- Condition
- Symptom
- RiskFactor
- ScreeningTest
- Complication

Relationship types:

- HAS_SYMPTOM
- ASSOCIATED_WITH_RISK_FACTOR
- SCREENED_BY
- MAY_INCREASE_RISK_OF
- IS_TYPE_OF

The graph currently contains 23 nodes and 24 relationships.

### 3.4 Agentic AI

The agent is implemented using LangGraph and a local Ollama language model.

The language model is:

`llama3.2`

The agent can:

1. Receive a user question.
2. Analyze the user's intent.
3. Select one or more appropriate tools.
4. Execute the selected tools.
5. Observe their results.
6. Decide whether additional tool calls are needed.
7. Generate a final response.

The agent supports conversation history, structured tool responses,
error handling, and a maximum of five decision iterations.

---

## 4. Project Structure

```text
Project/
│
├── agent/
│   ├── __init__.py
│   ├── state.py
│   ├── agent_tools.py
│   ├── graph.py
│   └── logger.py
│
├── tools/
│   ├── __init__.py
│   ├── ml_tool.py
│   ├── vector_tool.py
│   └── graph_tool.py
│
├── data/
│   └── documents/
│   └── diabetes.csv
│
├── artifacts/
│   ├── diabetes_random_forest.joblib
│   └── chroma_db/
│
├── notebooks/
│   ├── ml.ipynb
│   ├── vector_db.ipynb
│   └── 03_Knowledge_Graph_Tool.ipynb
│
├── scripts/
│   ├── train_model.py
│   ├── build_vector_db.py
│   └── setup_neo4j.cypher
│
├── tests/
│   ├── __init__.py
│   └── test_agent.py
│
├── logs/
│   └── agent_logs.jsonl
│
├── main.py
├── app.py
├── .env
├── .gitignore
└── README.md
```

---

## 5. Technologies Used

| Component | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Model Serialization | Joblib |
| Vector Database | ChromaDB |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Knowledge Graph | Neo4j |
| Graph Query Language | Cypher |
| Agent Framework | LangGraph |
| LLM Integration | LangChain |
| Local LLM | Ollama - Llama 3.2 |
| Testing | Unittest |
| GUI | Streamlit |

---

## 6. Installation and Setup

### 6.1 Prerequisites

Install the following:

- Python 3.10
- Neo4j Desktop
- Ollama
- Git 

### 6.2 Install Python Dependencies

Open a terminal in the project directory.

Install the required packages:

```bash
python -m pip install pandas numpy scikit-learn joblib
python -m pip install chromadb sentence-transformers
python -m pip install neo4j python-dotenv
python -m pip install langgraph langchain-core langchain-ollama
```

Use the same Python interpreter for installation and execution.

### 6.3 Install and Run Ollama

Download Ollama from:

https://ollama.com/

Pull the required language model:

```bash
ollama pull llama3.2
```

Start Ollama and verify that the model is available:

```bash
ollama list
```

The project uses the local Ollama endpoint:

`http://127.0.0.1:11434`

### 6.4 Configure Neo4j

1. Open Neo4j Desktop.
2. Start the `DiabetesKnowledgeGraph` DBMS.
3. Confirm that the database is named `neo4j`.
4. Configure your connection credentials.

Create a `.env` file in the project root:

```env
NEO4J_URI=bolt://127.0.0.1:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=YOUR_DATABASE_PASSWORD
NEO4J_DATABASE=neo4j
```

Replace the password with your own Neo4j database password.

Never upload your real `.env` file or database credentials to GitHub.

---

## 7. Building the Project Artifacts

The project uses three main saved artifacts.

### 7.1 Train the Machine Learning Model

Run:

```bash
python scripts/train_model.py
```

This script loads the dataset, prepares the features, trains the Random Forest
pipeline, evaluates the model, and saves the resulting artifact.

Expected output:

`artifacts/diabetes_random_forest.joblib`

### 7.2 Build the Vector Database

Place the seven educational `.txt` documents inside:

`data/diabetes_documents/`

Then execute:

```bash
python scripts/build_vector_db.py
```

The script loads the documents, creates chunks, generates embeddings,
and stores them in ChromaDB.

Expected output:

`artifacts/chroma_db/`

### 7.3 Set Up the Knowledge Graph

Open Neo4j Browser and execute the commands in:

`scripts/setup_neo4j.cypher`

The commands create the diabetes-related nodes and relationships.

The project also includes a graph tool that connects to Neo4j and retrieves
information from the knowledge graph.

---

## 8. Running the Application

Make sure:

- Ollama is running and `llama3.2` is available.
- Neo4j is running.
- The trained ML model exists.
- The ChromaDB collection exists.
- The `.env` file is configured correctly.

Run the application:

```bash
python main.py
```

The application starts an interactive conversation.

Example questions:

```text
What are the symptoms of diabetes?

What are the risk factors for Type 2 diabetes?

Explain the difference between Type 1 and Type 2 diabetes.

What screening tests are used for diabetes?

Can you estimate my diabetes risk?
```

For a risk prediction, the agent may request the required patient features
before calling the ML tool.

---

## 9. Agent Tools

The agent has access to three tools.

| Tool | Responsibility |
|---|---|
| diabetes_risk_prediction | Predicts diabetes risk using the ML model |
| search_diabetes_documents | Retrieves relevant educational information from ChromaDB |
| query_diabetes_knowledge_graph | Retrieves structured relationships from Neo4j |

The agent decides which tool or combination of tools is appropriate
for each user question.

---

## 10. Testing

The project uses Python's built-in `unittest` framework.

Run the agent workflow tests:

```bash
python -m unittest tests.test_agent -v
```

The current test suite covers:

1. Dynamic tool selection.
2. Early stopping.
3. Greeting handling without an LLM call.
4. Maximum iteration handling.
5. Tool error handling.

The current workflow test result:

```text
Ran 5 tests

OK
```

These tests validate the agent workflow using mocks. They do not, by
themselves, verify the medical correctness of predictions or the
integration accuracy of every external component.

---

## 11. Logging and Monitoring

Agent events are recorded in:

`logs/agent_logs.jsonl`

The log file helps track:

- Agent decisions.
- Selected tools.
- Tool inputs.
- Tool execution results.
- Errors.
- Final responses.
- Maximum iteration handling.

Each log entry is stored as a JSON record.

---

## 12. Limitations

- ML predictions depend on the quality and limitations of the training dataset.
- The Pima Indians Diabetes dataset has a specific population and should
  not be considered representative of every population.
- Vector retrieval depends on the content and quality of the educational documents.
- Knowledge graph responses depend on the available nodes and relationships.
- The local language model may generate inaccurate or incomplete responses.
- The system is an educational assistant and is not a substitute for
  professional medical assessment.

---

## 13. Future Improvements

- Expand the diabetes knowledge graph.
- Add more verified medical documents.
- Improve retrieval ranking and contextual responses.
- Add more ML models and compare their performance.
- Add a graphical user interface.
- Add more comprehensive integration tests.
- Improve conversation memory and patient feature collection.
- Add additional validation and evaluation datasets.

---

## 14. Team and Project Information

**Project:** Diabetes AI Assistant

**Core Technologies:** Machine Learning, RAG, Knowledge Graphs,
Agentic AI, LangGraph, Neo4j, ChromaDB, and Ollama.

---

## 15. Disclaimer

This application is developed for academic and educational purposes.

Its predictions and generated responses must not be used as a medical
diagnosis or as the basis for treatment decisions.
