from src.data_loader import load_datasets

train_ds, val_ds, test_ds = load_datasets()

print("\nDataset loaded successfully!")

print(
    "Train batches:",
    len(train_ds)
)

print(
    "Validation batches:",
    len(val_ds)
)

print(
    "Test batches:",
    len(test_ds)
)