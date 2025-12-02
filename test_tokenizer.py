from transformers import AutoTokenizer

model_name = "microsoft/deberta-v3-large"
print("Model name:", model_name)

tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    use_fast=False,   # force the slow SentencePiece tokenizer
)

print("Tokenizer class:", type(tokenizer))
print("Vocab size:", tokenizer.vocab_size)