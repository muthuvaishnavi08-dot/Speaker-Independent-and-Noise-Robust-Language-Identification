
import torch

files = [
    "models/head_base.pt",
    "models/head_noise_cons_nap.pt"
]

for file in files:
    print("\nMODEL:", file)

    ck = torch.load(file, map_location="cpu", weights_only=False)

    print("Available keys:", ck.keys())
    print("Layers:", ck.get("layers"))
    print("Head type:", ck.get("head"))

    if "classes" in ck:
        print("Classes:", ck["classes"])

    if "label_names" in ck:
        print("Labels:", ck["label_names"])

    print("Classifier shape:", ck["state"]["cls.weight"].shape)
