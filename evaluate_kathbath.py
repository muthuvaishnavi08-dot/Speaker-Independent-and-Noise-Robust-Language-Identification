
import csv
from pathlib import Path

import numpy as np
import soundfile as sf

import lid_core as core


# -------------------------------------------------
# FOLDERS
# -------------------------------------------------
DATA_DIR = Path("kathbath_test_audio")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("kathbath_evaluation_results")

OUTPUT_DIR.mkdir(exist_ok=True)

LANGS = core.LANGS


# -------------------------------------------------
# LOAD TRAINED MODELS
# -------------------------------------------------
print("\nLoading trained models...")

base_head = core.Head(
    MODEL_DIR / "head_base.pt",
    MODEL_DIR / "standardization.npz"
)

final_head = core.Head(
    MODEL_DIR / "head_noise_cons_nap.pt",
    MODEL_DIR / "standardization.npz"
)

if base_head.layers != final_head.layers:
    raise ValueError("The two models use different hidden layers.")

if base_head.layers != [9, 12, 15, 18]:
    raise ValueError("Unexpected model layers. Please check the checkpoints.")

systems = {
    "Baseline": base_head,
    "Final": final_head
}

print("Both trained models loaded successfully.")
print("Model layers:", final_head.layers)


# -------------------------------------------------
# LOAD XLS-R ENCODER
# -------------------------------------------------
print("\nLoading XLS-R 300M encoder...")
print("This may take some time on the first run.")

encoder = core.Encoder(final_head.layers)

print("Encoder loaded successfully.")


# -------------------------------------------------
# EVALUATE AUDIO FILES
# -------------------------------------------------
results = []

confusion = {
    name: np.zeros((len(LANGS), len(LANGS)), dtype=int)
    for name in systems
}

total = 0
correct = {name: 0 for name in systems}
language_total = {lang: 0 for lang in LANGS}
language_correct = {
    name: {lang: 0 for lang in LANGS}
    for name in systems
}

print("\nStarting Kathbath evaluation...\n")

for true_language in LANGS:

    language_folder = DATA_DIR / true_language

    if not language_folder.exists():
        print("Folder not found:", language_folder)
        continue

    audio_files = sorted(language_folder.glob("*.wav"))

    print("\nEvaluating:", true_language)

    for audio_path in audio_files:

        try:
            audio, sample_rate = sf.read(
                audio_path,
                dtype="float32"
            )

            x16 = core.to_16k_mono(audio, sample_rate)

            analysis = core.analyse(
                x16,
                systems,
                encoder
            )

            row = {
                "filename": audio_path.name,
                "actual_language": true_language,
                "duration_seconds": round(len(x16) / core.SR, 2),
                "windows": len(analysis["windows"])
            }

            true_index = LANGS.index(true_language)
            total += 1
            language_total[true_language] += 1

            for system_name in systems:

                probabilities = analysis["mean"][system_name]

                predicted_index = int(np.argmax(probabilities))
                predicted_language = LANGS[predicted_index]
                confidence = float(probabilities[predicted_index])

                is_correct = predicted_language == true_language

                row[system_name + "_prediction"] = predicted_language
                row[system_name + "_confidence"] = round(confidence, 4)
                row[system_name + "_correct"] = is_correct

                confusion[system_name][true_index, predicted_index] += 1

                if is_correct:
                    correct[system_name] += 1
                    language_correct[system_name][true_language] += 1

            results.append(row)

            print(
                f"{audio_path.name} | "
                f"Actual: {true_language} | "
                f"Baseline: {row['Baseline_prediction']} | "
                f"Final: {row['Final_prediction']}"
            )

        except Exception as error:
            print("ERROR:", audio_path.name, "-", error)


# -------------------------------------------------
# SAVE INDIVIDUAL PREDICTIONS
# -------------------------------------------------
if results:

    csv_path = OUTPUT_DIR / "individual_predictions.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nIndividual predictions saved:", csv_path)


# -------------------------------------------------
# ACCURACY SUMMARY
# -------------------------------------------------
summary_path = OUTPUT_DIR / "accuracy_summary.txt"

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("KATHBATH LANGUAGE IDENTIFICATION EVALUATION\n")
    file.write("=" * 55 + "\n\n")
    file.write("Total evaluated recordings: " + str(total) + "\n\n")

    print("\n" + "=" * 65)
    print("OVERALL ACCURACY")
    print("=" * 65)

    for name in systems:

        accuracy = (
            correct[name] / total * 100
            if total else 0
        )

        line = (
            f"{name}: {correct[name]}/{total} "
            f"correct | Accuracy: {accuracy:.2f}%"
        )

        print(line)
        file.write(line + "\n")

    print("\n" + "=" * 65)
    print("LANGUAGE-WISE ACCURACY")
    print("=" * 65)

    file.write("\nLANGUAGE-WISE ACCURACY\n")

    for lang in LANGS:

        print("\n" + lang.upper())
        file.write("\n" + lang.upper() + "\n")

        for name in systems:

            count = language_total[lang]

            accuracy = (
                language_correct[name][lang] / count * 100
                if count else 0
            )

            line = (
                f"{name}: {language_correct[name][lang]}/"
                f"{count} | Accuracy: {accuracy:.2f}%"
            )

            print(line)
            file.write(line + "\n")


    # -------------------------------------------------
    # CONFUSION MATRICES
    # -------------------------------------------------
    for name in systems:

        print("\n" + "=" * 65)
        print(name.upper() + " CONFUSION MATRIX")
        print("Rows = Actual | Columns = Predicted")
        print("=" * 65)

        file.write("\n\n" + name.upper() + " CONFUSION MATRIX\n")
        file.write("Rows = Actual | Columns = Predicted\n")

        header = "Actual/Predicted".ljust(18)
        for lang in LANGS:
            header += lang[:8].ljust(12)

        print(header)
        file.write(header + "\n")

        for i, lang in enumerate(LANGS):

            line = lang.ljust(18)

            for j in range(len(LANGS)):
                line += str(confusion[name][i, j]).ljust(12)

            print(line)
            file.write(line + "\n")


print("\n" + "=" * 65)
print("EVALUATION COMPLETED")
print("=" * 65)
print("Total recordings evaluated:", total)
print("Results folder:", OUTPUT_DIR.resolve())
print("Files created:")
print("- individual_predictions.csv")
print("- accuracy_summary.txt")
