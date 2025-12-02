from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np

# 1. Load the tweet_eval dataset in emotion mode
TASK = "emotion"
raw_datasets = load_dataset("cardiffnlp/tweet_eval", TASK)

label_list = raw_datasets["train"].features["label"].names
num_labels = len(label_list)
print("Labels:", label_list)

# 2. Load the tokenizer and model
model_name = "microsoft/deberta-v3-base"

print("Model name:", model_name)

tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
print("Tokenizer loaded OK")

label2id = {label: i for i, label in enumerate(label_list)}
id2label = {i: label for label, i in label2id.items()}

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id,
)
print("Model loaded OK")

# 3. Let's put the model on MPS/GPU if available
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)
model.to(device)

# 4. Tokenize a sample sentence and run inference
sample_sentence = "I love programming in Python!"
inputs = tokenizer(sample_sentence, return_tensors="pt")
inputs = {k: v.to(device) for k, v in inputs.items()}
with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits
    predicted_class_id = logits.argmax().item()
print("Sample sentence:", sample_sentence)
print("Predicted class ID:", predicted_class_id)
print("Predicted label:", id2label[predicted_class_id])
print("Tokenizer class:", type(tokenizer))
print("Vocab size:", tokenizer.vocab_size)
print("Example inference completed successfully.")