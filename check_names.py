import os
from collections import Counter

SOURCE_FOLDER = r"D:\nail\Fingernails"

files = [
    f for f in os.listdir(SOURCE_FOLDER)
    if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp"))
]

print("Total images:", len(files))
print("\nFirst 100 filenames:\n")

for filename in files[:100]:
    print(filename)

print("\n==============================")
print("Filename starting patterns")
print("==============================")

patterns = Counter()

for filename in files:

    name = filename.lower()

    # Take first part before "-"
    pattern = name.split("-")[0]

    patterns[pattern] += 1

for pattern, count in patterns.most_common():
    print(f"{pattern:30} : {count}")