
import os
import re
from collections import defaultdict

DATASET_FOLDER = r"D:\nail\dataset_split"

pattern = re.compile(
    r"(?:FN|Fin)-(\d+)",
    re.IGNORECASE
)

groups = defaultdict(set)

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

            match = pattern.search(filename)

            if match:

                group_id = match.group(1)

                # Include class so that group 007
                # in different classes is not confused.
                key = (
                    class_name,
                    group_id
                )

                groups[key].add(split)


print("\n================================")
print("DATA LEAKAGE CHECK")
print("================================")

leakage_found = False

for group, splits in groups.items():

    if len(splits) > 1:

        leakage_found = True

        print(
            "LEAKAGE:",
            group,
            "appears in:",
            splits
        )


if leakage_found:

    print("\n❌ DATA LEAKAGE FOUND!")

else:

    print(
        "\n✅ NO GROUP-LEVEL DATA LEAKAGE FOUND."
    )

