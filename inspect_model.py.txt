import torch
import numpy as np
from pathlib import Path

model_dir = Path("models")

files = [
    "head_noise_cons_nap.pt",
    "head_base.pt"
]

for filename in files:
    path = model_dir / filename

    print("\n" + "=" * 55)
    print("MODEL:", filename)
    print("=" * 55)

    if not path.exists():
        print("File not found!")
        continue

    ck = torch.load(path, map_location="cpu", weights_only=False)

    print("Checkpoint keys:", list(ck.keys()))
    print("Head type:", ck.get("head"))
    print("Training layers:", ck.get("layers"))

    # Check label information
    for key, value in ck.items():
        if any(word in key.lower() for word in ["label", "lang", "class"]):
            print(f"{key}:", value)

    state = ck["state"]

    print("Classifier weight shape:", state["cls.weight"].shape)
    print("Classifier bias shape:", state["cls.bias"].shape)

    if ck.get("U") is not None:
        print("Speaker projection shape:", ck["U"].shape)
    else:
        print("Speaker projection: Not available")

# Check standardisation statistics
print("\n" + "=" * 55)
print("STANDARDISATION CHECK")
print("=" * 55)

z = np.load(model_dir / "standardization.npz")

mean = z["mean"]
std = z["std"]

print("Mean shape:", mean.shape)
print("Std shape:", std.shape)
print("Mean finite:", np.isfinite(mean).all())
print("Std finite:", np.isfinite(std).all())
print("Minimum std:", std.min())
print("Maximum std:", std.max())
print("Zero or negative std values:", np.sum(std <= 0))

print("\nInspection completed.")