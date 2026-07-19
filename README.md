# Tamil Herbal Knowledge Assistant

A full-stack AI-powered conversational assistant for Tamil herbal medicine that integrates **Speech Recognition**, **Natural Language Processing**, **Knowledge Graphs**, and **Graph Databases** to answer user queries in Tamil.

The system converts a structured herbal knowledge base into RDF, stores it in GraphDB, dynamically generates SPARQL queries from natural language questions, and presents responses through an interactive chatbot interface with optional voice input.

## Features

- Interactive Tamil chatbot interface
- Tamil speech-to-text using Indic Conformer ASR
- Natural language understanding using mT5
- RDF Knowledge Graph generation
- GraphDB integration
- Automatic SPARQL query generation
- CSV to RDF conversion
- Voice-enabled interaction
- Knowledge retrieval from Graph Database
- Tamil language support

## Technology Stack

### Backend
- Python
- Flask

### Natural Language Processing
- Google mT5
- Hugging Face Transformers

### Speech Recognition
- Indic Conformer ASR
- Torchaudio

### Knowledge Graph
- RDFLib
- SPARQL
- GraphDB

### Data Processing
- Pandas
- Regular Expressions

### Frontend
- HTML
- CSS
- JavaScript

## Project Workflow

1. Load the herbal knowledge dataset.
2. Convert CSV records into RDF triples.
3. Upload RDF triples into GraphDB.
4. Accept Tamil text or voice queries.
5. Convert speech into text using Indic Conformer.
6. Identify the query pattern.
7. Generate the corresponding SPARQL query.
8. Retrieve information from GraphDB.
9. Generate a natural language response using predefined templates and mT5.
10. Display the response through the chatbot interface.

---

## Repository Structure

```
Tamil_Traditional_Bot/

│── extrabot5.py
│── bot13.py
│── tamil_data.ttl
│── README.md

## Running the Project

Clone the repository

```bash
git clone https://github.com/your-username/Tamil_Traditional_Bot.git
```

Move into the project directory

```bash
cd Tamil_Traditional_Bot
```

Run the application

```bash
python combined.py
```

Open your browser

```
http://127.0.0.1:5000
```

---

## Key Technologies

- Flask
- GraphDB
- RDFLib
- SPARQLWrapper
- Hugging Face Transformers
- mT5
- Indic Conformer ASR
- Torchaudio
- Pandas

---

## Applications

- Digital Healthcare
- Ayurvedic Knowledge Systems
- Tamil Conversational AI
- Knowledge Graph Question Answering
- Semantic Search
- Voice-enabled Information Retrieval

---

## Dataset

The dataset used during development is not included in this repository.

The application expects structured herbal knowledge data that can be converted into RDF triples and uploaded to GraphDB.

---

## Future Improvements

- Retrieval-Augmented Generation (RAG)
- Large Language Model integration
- Multilingual support
- Mobile application
- Cloud deployment
- Real-time voice conversation
- Knowledge Graph visualization

---

## About

This project demonstrates the integration of:

- Full-Stack Web Development
- Natural Language Processing
- Speech Recognition
- Knowledge Graphs
- Semantic Web Technologies
- Graph Databases
- Conversational AI

to build an intelligent Tamil herbal knowledge assistant.

Research Interests

- Machine Learning
- Natural Language Processing
- Knowledge Graphs
- Graph Databases
- Conversational AI
- Speech Processing

---

## License

This repository is intended for academic, research, and educational purposes.
