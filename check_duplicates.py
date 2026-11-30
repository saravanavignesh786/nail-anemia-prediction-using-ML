import os
import hashlib
from collections import defaultdict

DATASET_FOLDER = r"D:\nail\dataset"

hashes = defaultdict(list)

for class_name in ["anemia", "non_anemia"]:

    folder = os.path.join(DATASET_FOLDER, class_name)

    for filename in os.listdir(folder):

        path = os.path.join(folder, filename)

        if not os.path.isfile(path):
            continue

        with open(path, "rb") as f:
            file_hash = hashlib.md5(f.read()).hexdigest()

        hashes[file_hash].append(
            os.path.join(class_name, filename)
        )

duplicates = {
    h: files
    for h, files in hashes.items()
    if len(files) > 1
}

print("==============================")
print("DUPLICATE IMAGE CHECK")
print("==============================")

print("Total unique files:", len(hashes))

print(
    "Duplicate groups:",
    len(duplicates)
)

if duplicates:

    print("\nDuplicate images:\n")

    for files in duplicates.values():

        print("--------------------")

        for file in files:
            print(file)

else:

    print("\nNo exact duplicate images found.")