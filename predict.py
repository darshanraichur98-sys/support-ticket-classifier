from build_model import vectorizer, model
from load_data import clean_text

new_tickets = [
    "My credit card was charged three times for the same subscription",
    "The mobile app crashes immediately after login",
    "I want to apply for maternity leave next month",
    "Please share your customer support phone number",
    "Unable to reset my password because the reset link shows server error"
]

cleaned = [clean_text(t) for t in new_tickets]
X_new = vectorizer.transform(cleaned)

predictions = model.predict(X_new)

probs = model.predict_proba(X_new)

for ticket, pred, probs in zip(new_tickets, predictions, probs):
    confidence = max(probs)
    print(f"Ticket: {ticket}")
    print(f"Predicted Department: {pred}\n")
    print(f"{pred} ({confidence:.2f})")


if confidence < 0.60:
    route_to = "Manual Review Queue"
else:
    route_to = pred