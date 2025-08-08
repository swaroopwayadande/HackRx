

import os
import json
import pandas as pd
import numpy as np
import spacy
from sentence_transformers import SentenceTransformer
import faiss
import PyPDF2
from docx import Document

# Load spaCy model for NER
nlp = spacy.load("en_core_web_sm")

# Load SentenceTransformer model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Function to load documents from various formats
def load_documents(directory):
    documents = []
    for filename in os.listdir(directory):
        if filename.endswith('.pdf'):
            with open(os.path.join(directory, filename), 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                text = ''.join(page.extract_text() for page in reader.pages)
                documents.append((filename, text))
        elif filename.endswith('.docx'):
            doc = Document(os.path.join(directory, filename))
            text = '\n'.join(paragraph.text for paragraph in doc.paragraphs)
            documents.append((filename, text))
        elif filename.endswith('.txt'):
            with open(os.path.join(directory, filename), 'r') as f:
                text = f.read()
                documents.append((filename, text))
    return documents

# Function to extract entities from the user query
def extract_entities(query):
    doc = nlp(query)
    entities = {ent.label_: ent.text for ent in doc.ents}
    return entities

# Function to create embeddings for documents
def create_embeddings(documents):
    texts = [text for _, text in documents]
    embeddings = model.encode(texts)
    return embeddings

# Function to perform semantic search
def semantic_search(query_embedding, document_embeddings, documents):
    index = faiss.IndexFlatL2(document_embeddings.shape[1])
    index.add(document_embeddings)
    D, I = index.search(np.array([query_embedding]), k=5)  # Retrieve top 5 results
    return [(documents[i][0], documents[i][1], D[0][j]) for j, i in enumerate(I[0])]

# Function to evaluate decision based on retrieved clauses
def evaluate_decision(retrieved_clauses, query):
    # Simple logic for demonstration; can be expanded
    if "approve" in query.lower():
        return "approve", None, "Clause supports approval."
    else:
        return "reject", None, "Clause does not support approval."

# Main function to process the query
def process_query(query, documents):
    entities = extract_entities(query)
    query_embedding = model.encode([query])[0]
    document_embeddings = create_embeddings(documents)
    retrieved_clauses = semantic_search(query_embedding, document_embeddings, documents)
    
    # Evaluate decision based on retrieved clauses
    decision, amount, justification = evaluate_decision(retrieved_clauses, query)
    
    # Prepare structured JSON output
    output = {
        "decision": decision,
        "amount": amount,
        "justification": justification,
        "retrieved_clauses": retrieved_clauses
    }
    return output

# Example usage
if __name__ == "__main__":
    # Load documents from a specified directory
    documents_directory = 'path/to/your/documents'  # Update this path
    documents = load_documents(documents_directory)

    # Sample query
    sample_query = "Can I claim for my surgery in New York?"
    result = process_query(sample_query, documents)

    # Output the result in JSON format
    print(json.dumps(result, indent=2))
