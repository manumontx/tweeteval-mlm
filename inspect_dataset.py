print(">>> Script started")

from datasets import load_dataset

TASK = "emotion"
raw_datasets = load_dataset("cardiffnlp/tweet_eval", TASK)

print(">>> Dataset loaded")
print(raw_datasets)
print(">>> First train example:")
print(raw_datasets["train"][0])

label_list = raw_datasets["train"].features["label"].names
print(">>> Labels:", label_list)

print(">>> Script finished")