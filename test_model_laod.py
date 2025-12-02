from transformers import AutoModelForSequenceClassification

model_name = "microsoft/deberta-v3-large"

print("Loading", model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
print("Loaded OK")
