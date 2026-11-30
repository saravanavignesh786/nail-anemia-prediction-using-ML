import os
import re

DATASET_FOLDER = r"D:\nail\dataset"

for class_name in ["anemia", "non_anemia"]:

    folder = os.path.join(DATASET_FOLDER, class_name)

    print("\n==============================")
    print(class_name.upper())
    print("==============================")

    count = 0

    for filename in os.listdir(folder):

        # Check whether filename contains FN- followed by numbers
        if not re.search(r"FN-(\d+)", filename, re.IGNORECASE):

            print(filename)
            count += 1

    print("\nCount without FN ID:", count)