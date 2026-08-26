import pandas as pd
import re
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize

print("All libraries are working successfully!")

# Download tokenizer
nltk.download("punkt")

# Read the text file
with open("Dataset/Dataset.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Print original text
print("\nOriginal Text:\n")
print(text)

# Convert to lowercase
text = text.lower()

# Remove numbers
text = re.sub(r"\d+", "", text)

# Remove punctuation
text = re.sub(r"[^\w\s]", "", text)

# Remove extra spaces
text = re.sub(r"\s+", " ", text).strip()

# Print cleaned text
print("\nCleaned Text:\n")
print(text)

# Sentence tokenization
sentences = sent_tokenize(text)

print("\nSentence Tokens:")
for sentence in sentences:
    print(sentence)

# Word tokenization
words = word_tokenize(text)

print("\nWord Tokens:")
print(words)

# Save cleaned text
pd.DataFrame({
    "Clean_Text": [text]
}).to_csv("Dataset/clean_text.csv", index=False)

# Save word tokens
pd.DataFrame({
    "Token": words
}).to_csv("Dataset/tokens.csv", index=False)

print("\nFiles saved successfully!")