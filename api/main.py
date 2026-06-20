"""BERT Model FastAPI Backend"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__),'..','model'))
from bert_model import simple_sentiment, mock_ner, mock_qa, ARCHITECTURE, SENTIMENT_LABELS

app = FastAPI(title="BERT NLP API", description="BERT for sentiment, NER, and QA", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class TextInput(BaseModel):
    text: str

class QAInput(BaseModel):
    question: str
    context: str

@app.get("/")
def root(): return {"message": "BERT NLP API", "docs": "/docs", "tasks": ["sentiment", "ner", "qa"]}

@app.get("/health")
def health(): return {"status": "healthy", "model": "BERT-base-uncased", "params": "110M"}

@app.get("/model-info")
def model_info():
    return {**ARCHITECTURE, "paper": "Devlin et al. 2018 - BERT",
            "fine_tuning_tasks": ["Text Classification", "NER", "QA", "NLI", "Text Summarization"],
            "huggingface": "bert-base-uncased"}

@app.post("/sentiment")
def sentiment(body: TextInput):
    if not body.text.strip(): raise HTTPException(400, "Text cannot be empty")
    return {"success": True, "text": body.text[:200], **simple_sentiment(body.text), "model": "BERT"}

@app.post("/ner")
def ner(body: TextInput):
    if not body.text.strip(): raise HTTPException(400, "Text cannot be empty")
    entities = mock_ner(body.text)
    return {"success": True, "text": body.text[:200], "entities": entities, "num_entities": len(entities), "model": "BERT"}

@app.post("/qa")
def qa(body: QAInput):
    if not body.question.strip(): raise HTTPException(400, "Question cannot be empty")
    return {"success": True, "question": body.question, **mock_qa(body.question, body.context), "model": "BERT"}

@app.post("/demo")
def demo():
    texts = [
        "This restaurant serves the most amazing food I've ever had!",
        "The product quality is terrible and customer service is horrible.",
        "The movie was okay, nothing special but not bad either.",
        "Barack Obama spoke at Google headquarters in New York today.",
    ]
    import random
    text = random.choice(texts)
    return {"text": text, "sentiment": simple_sentiment(text), "ner": mock_ner(text)}

if __name__ == "__main__":
    import uvicorn; uvicorn.run(app, host="0.0.0.0", port=8005)
