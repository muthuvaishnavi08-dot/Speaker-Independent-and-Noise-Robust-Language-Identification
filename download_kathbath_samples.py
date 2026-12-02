

from datasets import load_dataset, Audio
import soundfile as sf
from pathlib import Path
import csv
import io

LANGUAGES = [
    "hindi",
    "kannada",
    "malayalam",
    "tamil",
    "telugu"
]

OUTPUT_DIR = Path("kathbath_test_audio")
SAMPLES_PER_LANGUAGE = 5

OUTPUT_DIR.mkdir(exist_ok=True)
metadata = []

for language in LANGUAGES:

    print(f"\nDownloading samples: {language}")

    lang_dir = OUTPUT_DIR / language
    lang_dir.mkdir(exist_ok=True)

    dataset = load_dataset(
        "ai4bharat/Kathbath",
        language,
        split="valid",
        streaming=True
    )

    # Disable automatic audio decoding
    dataset = dataset.cast_column(
        "audio_filepath",
        Audio(decode=False)
    )

    count = 0

    for sample in dataset:

        audio = sample["audio_filepath"]

        try:
            if audio.get("bytes") is not None:
                audio_data = io.BytesIO(audio["bytes"])
            elif audio.get("path") is not None:
                audio_data = audio["path"]
            else:
                continue

            audio_array, sample_rate = sf.read(
                audio_data,
                dtype="float32"
            )

            duration = len(audio_array) / sample_rate

            if duration < 3 or duration > 10:
                continue

            filename = f"{language}_{count + 1}.wav"
            output_path = lang_dir / filename

            sf.write(
                output_path,
                audio_array,
                sample_rate
            )

            metadata.append({
                "language": language,
                "filename": filename,
                "duration": round(duration, 2),
                "sample_rate": sample_rate
            })

            count += 1

            print(f"Saved: {output_path}")

            if count >= SAMPLES_PER_LANGUAGE:
                break

        except Exception as error:
            print("Skipping one audio file:", error)

    print(f"Total saved for {language}: {count}")

with open(
    OUTPUT_DIR / "metadata.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "language",
            "filename",
            "duration",
            "sample_rate"
        ]
    )

    writer.writeheader()
    writer.writerows(metadata)

print("\nDownload process completed!")
print("Total audio files:", len(metadata))
print("Output folder:", OUTPUT_DIR.resolve())
