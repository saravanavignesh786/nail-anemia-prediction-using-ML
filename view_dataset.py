import os
import random
import matplotlib.pyplot as plt
from PIL import Image

DATASET_FOLDER = r"D:\nail\dataset_split"

random.seed(42)

classes = ["anemia", "non_anemia"]

fig, axes = plt.subplots(
    2,
    5,
    figsize=(15, 7)
)

for row, class_name in enumerate(classes):

    folder = os.path.join(
        DATASET_FOLDER,
        "train",
        class_name
    )

    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith(
            (".png", ".jpg", ".jpeg")
        )
    ]

    selected = random.sample(
        files,
        min(5, len(files))
    )

    for col, filename in enumerate(selected):

        path = os.path.join(
            folder,
            filename
        )

        image = Image.open(path).convert("RGB")

        axes[row, col].imshow(image)

        axes[row, col].set_title(
            class_name
        )

        axes[row, col].axis("off")

plt.tight_layout()
plt.show()