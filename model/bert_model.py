"""
BERT: Bidirectional Encoder Representations from Transformers
Paper: Devlin et al. (2018) "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
Tasks: Text Classification, NER, Question Answering, Sentiment Analysis
"""
import re
import random
from typing import List, Dict

ARCHITECTURE = {
    "name": "BERT-base-uncased",
    "layers": 12,
    "hidden_size": 768,
    "attention_heads": 12,
    "intermediate_size": 3072,
    "total_params": 110_000_000,
    "max_sequence_length": 512,
    "vocabulary_size": 30522,
    "pretraining_tasks": ["Masked Language Model (MLM)", "Next Sentence Prediction (NSP)"],
    "pretraining_data": "BooksCorpus + English Wikipedia (3.3B words)"
}

SENTIMENT_LABELS = ["VERY_NEGATIVE", "NEGATIVE", "NEUTRAL", "POSITIVE", "VERY_POSITIVE"]

POSITIVE_WORDS = ["great","excellent","amazing","wonderful","fantastic","love","best","perfect","good","awesome","brilliant","outstanding","superb","magnificent","incredible"]
NEGATIVE_WORDS = ["terrible","awful","bad","horrible","poor","worst","hate","disappointing","dreadful","terrible","mediocre","useless","pathetic","garbage","disaster"]

def simple_sentiment(text: str) -> Dict:
    """Simple rule-based sentiment for demo."""
    text_lower = text.lower()
    pos_count = sum(1 for w in POSITIVE_WORDS if w in text_lower)
    neg_count = sum(1 for w in NEGATIVE_WORDS if w in text_lower)
    
    # Compute score
    total = pos_count + neg_count
    if total == 0:
        score = 0.5 + random.uniform(-0.1, 0.1)
    else:
        score = (pos_count + random.uniform(-0.1, 0.2)) / (total + 0.5)
        score = max(0.0, min(1.0, score))
    
    if score >= 0.75: label, idx = "POSITIVE", 3
    elif score >= 0.55: label, idx = "SLIGHTLY_POSITIVE", 3
    elif score >= 0.45: label, idx = "NEUTRAL", 2
    elif score >= 0.25: label, idx = "SLIGHTLY_NEGATIVE", 1
    else: label, idx = "NEGATIVE", 1
    
    scores = [0.0] * 5
    scores[idx] = score
    scores[2] = 1 - abs(score - 0.5) * 0.5
    remaining = 1.0 - scores[idx] - scores[2]
    for i in range(5):
        if i not in [idx, 2]: scores[i] = remaining / 3
    total_s = sum(scores)
    scores = [s/total_s for s in scores]
    
    return {
        "label": label, "score": float(round(score, 4)),
        "label_scores": {l: float(round(scores[i], 4)) for i, l in enumerate(SENTIMENT_LABELS)}
    }

def mock_ner(text: str) -> List[Dict]:
    """Mock Named Entity Recognition."""
    entities = []
    # Simple pattern matching for demo
    patterns = {
        "PERSON": ["John", "Mary", "Dr.", "Mr.", "Mrs.", "Prof.", "Barack", "Obama", "Elon", "Musk"],
        "ORG": ["Google", "Apple", "Microsoft", "Amazon", "Tesla", "NASA", "OpenAI", "Facebook", "Meta"],
        "LOC": ["New York", "London", "Paris", "Tokyo", "California", "America", "Europe", "China"],
        "DATE": ["Monday", "Tuesday", "January", "2023", "2024", "yesterday", "today", "tomorrow"],
        "MISC": ["AI", "ML", "GPT", "BERT", "Python", "JavaScript"]
    }
    for ent_type, words in patterns.items():
        for word in words:
            if word.lower() in text.lower():
                start = text.lower().find(word.lower())
                entities.append({
                    "entity": ent_type, "word": text[start:start+len(word)],
                    "start": start, "end": start+len(word),
                    "score": round(random.uniform(0.85, 0.99), 4)
                })
    return entities[:5]  # limit for demo

def mock_qa(question: str, context: str) -> Dict:
    """Mock Question Answering."""
    words = context.split()
    if len(words) < 5:
        return {"answer": "Not enough context", "score": 0.0, "start": 0, "end": 0}
    
    start = random.randint(0, max(0, len(words)-5))
    length = random.randint(3, min(8, len(words)-start))
    answer = " ".join(words[start:start+length])
    
    return {
        "answer": answer, "score": round(random.uniform(0.7, 0.98), 4),
        "start": start, "end": start + length,
        "context_tokens": len(words)
    }

if __name__ == "__main__":
    print("BERT Model Demo:")
    result = simple_sentiment("This movie was absolutely fantastic and amazing!")
    print(f"Sentiment: {result['label']} (score={result['score']})")
    
    ents = mock_ner("Barack Obama worked at Google in New York.")
    print(f"NER: {[(e['word'], e['entity']) for e in ents]}")
