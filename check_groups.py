
import os
import re
from collections import defaultdict, Counter

DATASET_FOLDER = r"D:\nail\dataset"

# Matches both:
# FN-123
# Fin-123
pattern = re.compile(
    r"(?:FN|Fin)-(\d+)",
    re.IGNORECASE
)

groups = defaultdict(list)

for class_name in ["anemia", "non_anemia"]:

    folder = os.path.join(
        DATASET_FOLDER,
        class_name
    )

    for filename in os.listdir(folder):

        if not filename.lower().endswith(
            (".png", ".jpg", ".jpeg", ".bmp", ".webp")
        ):
            continue

        match = pattern.search(filename)

        if match:

            group_id = match.group(1)

            # Keep class separate
            key = (class_name, group_id)

            groups[key].append(filename)

        else:

            print(
                "NO GROUP ID:",
                class_name,
                filename
            )


print("\n==============================")
print("GROUP SUMMARY")
print("==============================")

for class_name in ["anemia", "non_anemia"]:

    class_groups = {
        key: files
        for key, files in groups.items()
        if key[0] == class_name
    }

    total_images = sum(
        len(files)
        for files in class_groups.values()
    )

    print("\nClass:", class_name)

    print(
        "Unique groups:",
        len(class_groups)
    )

    print(
        "Images with group IDs:",
        total_images
    )

    counts = Counter(
        len(files)
        for files in class_groups.values()
    )

    print(
        "Largest group:",
        max(counts.keys())
    )

    print(
        "Groups containing multiple images:",
        sum(
            1 for count in counts.values()
            if count > 1
        )
    )


print("\n==============================")
print("LARGEST GROUPS")
print("==============================")

largest = sorted(
    groups.items(),
    key=lambda x: len(x[1]),
    reverse=True
)

for (class_name, group_id), files in largest[:20]:

    print(
        f"{class_name:12} "
        f"Group {group_id:>4} "
        f"Images: {len(files)}"
    )

