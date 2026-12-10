from datasets import load_dataset

# Stream only what we need instead of downloading the 7+ GB dataset
ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)

max_chars = 25_000_000  # ~800 KB: ideal for fast CPU training
stories = []
total_chars = 0

for row in ds:
    story = row["text"].strip()
    if story:
        stories.append(story)
        total_chars += len(story) + 2
    if total_chars >= max_chars:
        break

with open("dataset/input.txt", "w", encoding="utf-8") as f:
    f.write("\n\n".join(stories))

print("Saved characters:", total_chars)