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