import os
import shutil

SOURCE_FOLDER = r"D:\nail\Fingernails"

ANEMIA_FOLDER = r"D:\nail\dataset\anemia"
NON_ANEMIA_FOLDER = r"D:\nail\dataset\non_anemia"

# Create folders
os.makedirs(ANEMIA_FOLDER, exist_ok=True)
os.makedirs(NON_ANEMIA_FOLDER, exist_ok=True)

image_extensions = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".webp"
)

anemia_count = 0
non_anemia_count = 0
unknown_count = 0

for filename in os.listdir(SOURCE_FOLDER):

    if not filename.lower().endswith(image_extensions):
        continue

    name = filename.lower()

    source_path = os.path.join(
        SOURCE_FOLDER,
        filename
    )

    # =========================
    # ANEMIA
    # =========================

    if name.startswith("anemic") or name.startswith("anmeic"):

        destination_path = os.path.join(
            ANEMIA_FOLDER,
            filename
        )

        shutil.copy2(
            source_path,
            destination_path
        )

        anemia_count += 1

    # =========================
    # NON-ANEMIA
    # =========================

    elif name.startswith("non"):

        destination_path = os.path.join(
            NON_ANEMIA_FOLDER,
            filename
        )

        shutil.copy2(
            source_path,
            destination_path
        )

        non_anemia_count += 1

    else:

        unknown_count += 1

        print(
            "Unknown:",
            filename
        )


print("\n==============================")
print("DATASET SPLITTING COMPLETED")
print("==============================")

print(
    "Anemia images     :",
    anemia_count
)

print(
    "Non-anemia images :",
    non_anemia_count
)

print(
    "Unknown images    :",
    unknown_count
)

print(
    "Total classified  :",
    anemia_count + non_anemia_count
)