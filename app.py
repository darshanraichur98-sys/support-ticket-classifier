from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import  re

app = FastAPI(title="Support Ticket Classifier API")

model = joblib.load("models/ticket_classifier.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

class TicketRequest(BaseModel):
    text: str

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

@app.post("/predict")
def predict_ticket(ticket: TicketRequest):
    cleaned = clean_text(ticket.text)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]
    confidence = model.predict_proba(vector).max()

    return {
        "ticket_text": ticket.text,
        "predicted_department": prediction,
        "confidence": round(float(confidence), 3)
    }