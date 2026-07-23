from transformers import pipeline

print("Loading toxicity model...")

classifier = pipeline(
    "text-classification",
    model="unitary/toxic-bert"
)

text = "You are useless"

result = classifier(text)

print("\nResult:")
print(result)