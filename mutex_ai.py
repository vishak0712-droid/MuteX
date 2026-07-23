import sounddevice as sd
from scipy.io.wavfile import write
import whisper
from transformers import pipeline
from datetime import datetime

# Load AI models once
print("Loading Whisper...")
speech_model = whisper.load_model("base")

print("Loading Toxicity Model...")
toxic_model = pipeline(
    "text-classification",
    model="unitary/toxic-bert"
)

while True:

    input("\nPress ENTER to start recording...")

    # Record audio
    fs = 44100
    seconds = 5

    print("Speak now...")

    recording = sd.rec(
        int(seconds * fs),
        samplerate=fs,
        channels=1
    )

    sd.wait()

    write("output.wav", fs, recording)

    print("Recording saved!")

    # Speech to Text
    print("\nConverting speech to text...")

    result = speech_model.transcribe("output.wav")
    text = result["text"].strip()

    print("\nDetected Text:")
    print(text)

    # Toxicity Detection
    toxicity = toxic_model(text)

    label = toxicity[0]["label"].lower()
    score = toxicity[0]["score"]

    print("\nModel Label:", label)  
    print("Toxicity Score:", round(score * 100, 2), "%")

    if label == "toxic" and score > 0.7:
        status = "TOXIC 🚨"
    else:
        status = "SAFE ✅"

    print("Status:", status)

    # Save log
    with open("toxicity_log.txt", "a", encoding="utf-8") as file:
        file.write(
            f"{datetime.now()} | "
            f"Text: {text} | "
            f"Score: {round(score * 100, 2)}% | "
            f"Status: {status}\n"
        )

    print("Log saved to toxicity_log.txt")