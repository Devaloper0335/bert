# BERT - Bidirectional Encoder Representations from Transformers

## Overview
BERT (Google, 2018) revolutionized NLP with bidirectional pre-training on massive text corpora.

## Architecture (BERT-base)
- 12 Transformer encoder layers
- 768 hidden dimensions
- 12 attention heads
- 110M parameters
- Max sequence length: 512 tokens

## Supported Tasks
- Sentiment Analysis
- Named Entity Recognition (NER)
- Question Answering
- Text Classification

## API (port 8005)
```bash
uvicorn api.main:app --port 8005
```

## Endpoints
- POST /sentiment - Sentiment analysis
- POST /ner - Named entity recognition  
- POST /qa - Question answering
- GET /model-info - Architecture details
- POST /demo - Random demo

## HuggingFace
```python
from transformers import pipeline
classifier = pipeline("sentiment-analysis", model="bert-base-uncased")
```

## Paper
Devlin, J., et al. (2018). BERT: Pre-training of deep bidirectional transformers.
