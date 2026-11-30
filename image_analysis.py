import os
from PIL import Image
from collections import Counter

DATASET_FOLDER = r"D:\nail\dataset_split"

sizes = Counter()

total = 0
corrupted = 0

for split in ["train", "validation", "test"]:

    for class_name in ["anemia", "non_anemia"]:

        folder = os.path.join(
            DATASET_FOLDER,
            split,
            class_name
        )

        for filename in os.listdir(folder):

            if not filename.lower().endswith(
                (".png", ".jpg", ".jpeg", ".bmp", ".webp")
            ):
                continue

            path = os.path.join(
                folder,
                filename
            )

            try:

                image = Image.open(path)

                sizes[image.size] += 1

                total += 1

            except Exception:

                corrupted += 1

print("\n================================")
print("IMAGE ANALYSIS")
print("================================")

print("Total images:", total)

print("Corrupted images:", corrupted)

print("\nMost common image sizes:")

for size, count in sizes.most_common(20):

    print(
        f"{size[0]} x {size[1]} : {count}"
    )