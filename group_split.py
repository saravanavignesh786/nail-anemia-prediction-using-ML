
import os
import re
import shutil
import random
from collections import defaultdict

# ==========================================
# SETTINGS
# ==========================================

SOURCE_FOLDER = r"D:\nail\dataset"
OUTPUT_FOLDER = r"D:\nail\dataset_split"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42

random.seed(SEED)

IMAGE_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp"
)

# Matches both:
# FN-123
# Fin-123
GROUP_PATTERN = re.compile(
    r"(?:FN|Fin)-(\d+)",
    re.IGNORECASE
)


# ==========================================
# CREATE OUTPUT FOLDERS
# ==========================================

for split in ["train", "validation", "test"]:

    for class_name in ["anemia", "non_anemia"]:

        folder = os.path.join(
            OUTPUT_FOLDER,
            split,
            class_name
        )

        os.makedirs(
            folder,
            exist_ok=True
        )


# ==========================================
# COLLECT IMAGES BY GROUP
# ==========================================

groups = defaultdict(list)

for class_name in ["anemia", "non_anemia"]:

    class_folder = os.path.join(
        SOURCE_FOLDER,
        class_name
    )

    for filename in os.listdir(class_folder):

        if not filename.lower().endswith(
            IMAGE_EXTENSIONS
        ):
            continue

        match = GROUP_PATTERN.search(filename)

        if match:

            group_id = match.group(1)

            # Include class in key
            # so anemia/non-anemia IDs
            # cannot accidentally mix.
            group_key = (
                class_name,
                group_id
            )

            groups[group_key].append(
                filename
            )

        else:

            print(
                "WARNING - No group ID:",
                class_name,
                filename
            )


# ==========================================
# SPLIT GROUPS
# ==========================================

assignments = {}

for class_name in ["anemia", "non_anemia"]:

    class_groups = [
        key
        for key in groups
        if key[0] == class_name
    ]

    random.shuffle(class_groups)

    total_groups = len(class_groups)

    train_end = int(
        total_groups * TRAIN_RATIO
    )

    val_end = train_end + int(
        total_groups * VAL_RATIO
    )

    train_groups = class_groups[
        :train_end
    ]

    val_groups = class_groups[
        train_end:val_end
    ]

    test_groups = class_groups[
        val_end:
    ]

    for group in train_groups:
        assignments[group] = "train"

    for group in val_groups:
        assignments[group] = "validation"

    for group in test_groups:
        assignments[group] = "test"


# ==========================================
# COPY IMAGES
# ==========================================

image_counts = {
    "train": {
        "anemia": 0,
        "non_anemia": 0
    },
    "validation": {
        "anemia": 0,
        "non_anemia": 0
    },
    "test": {
        "anemia": 0,
        "non_anemia": 0
    }
}

group_counts = {
    "train": {
        "anemia": 0,
        "non_anemia": 0
    },
    "validation": {
        "anemia": 0,
        "non_anemia": 0
    },
    "test": {
        "anemia": 0,
        "non_anemia": 0
    }
}


for group_key, filenames in groups.items():

    class_name, group_id = group_key

    split = assignments[group_key]

    source_class_folder = os.path.join(
        SOURCE_FOLDER,
        class_name
    )

    destination_class_folder = os.path.join(
        OUTPUT_FOLDER,
        split,
        class_name
    )

    group_counts[
        split
    ][
        class_name
    ] += 1

    for filename in filenames:

        source_path = os.path.join(
            source_class_folder,
            filename
        )

        destination_path = os.path.join(
            destination_class_folder,
            filename
        )

        shutil.copy2(
            source_path,
            destination_path
        )

        image_counts[
            split
        ][
            class_name
        ] += 1


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n======================================")
print("GROUP-LEVEL DATASET SPLIT COMPLETED")
print("======================================")

for split in [
    "train",
    "validation",
    "test"
]:

    print(f"\n{split.upper()}")

    print(
        "Anemia:",
        image_counts[split]["anemia"],
        "images",
        "| Groups:",
        group_counts[split]["anemia"]
    )

    print(
        "Non-Anemia:",
        image_counts[split]["non_anemia"],
        "images",
        "| Groups:",
        group_counts[split]["non_anemia"]
    )

    total = (
        image_counts[split]["anemia"]
        +
        image_counts[split]["non_anemia"]
    )

    print(
        "Total:",
        total
    )


total_images = sum(
    image_counts[split][class_name]
    for split in image_counts
    for class_name in image_counts[split]
)

print("\n======================================")
print("TOTAL IMAGES:", total_images)
print("======================================")

print(
    "\nDataset created at:",
    OUTPUT_FOLDER
)

