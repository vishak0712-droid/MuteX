import whisper

print("Loading Whisper model...")

model = whisper.load_model("base")

result = model.transcribe("output.wav")

print("\nDetected Text:")
print(result["text"])