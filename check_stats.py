
import numpy as np

file = "models/standardization.npz"

data = np.load(file)

print("Available keys:", data.files)

for key in data.files:
    arr = data[key]
    print("\nName:", key)
    print("Shape:", arr.shape)
    print("Data type:", arr.dtype)
    print("All values finite:", np.isfinite(arr).all())
    print("Minimum:", np.min(arr))
    print("Maximum:", np.max(arr))
    print("Mean:", np.mean(arr))
    print("Standard deviation:", np.std(arr))
