import tkinter as tk
import sounddevice as sd
from scipy.io.wavfile import write
import whisper
from transformers import pipeline
import os

# =========================
# Load AI Models
# =========================

print("Loading Whisper...")
speech_model = whisper.load_model("base")

print("Loading Toxicity Model...")
toxic_model = pipeline(
    "text-classification",
    model="unitary/toxic-bert"
)

# =========================
# Load Saved Statistics
# =========================

if os.path.exists("stats.txt"):

    with open("stats.txt", "r") as file:

        lines = file.readlines()

        total_messages = int(lines[0].strip())
        safe_messages = int(lines[1].strip())
        toxic_messages = int(lines[2].strip())

else:

    total_messages = 0
    safe_messages = 0
    toxic_messages = 0

# =========================
# Toxic History Storage
# =========================

toxic_history = []

# =========================
# Recording Function
# =========================

def start_recording():

    global total_messages
    global safe_messages
    global toxic_messages

    status_label.config(
        text="Status: Recording...",
        fg="black"
    )

    window.update()

    fs = 44100
    seconds = 5

    recording = sd.rec(
        int(seconds * fs),
        samplerate=fs,
        channels=1
    )

    sd.wait()

    write("output.wav", fs, recording)

    status_label.config(
        text="Status: Converting Speech...",
        fg="black"
    )

    window.update()

    result = speech_model.transcribe("output.wav")

    text = result["text"].strip()

    if text == "":
        text = "No speech detected."

    # =========================
    # Display Detected Text
    # =========================

    text_output.delete("1.0", tk.END)
    text_output.insert(tk.END, text)

    # =========================
    # Toxicity Analysis
    # =========================

    toxicity = toxic_model(text)

    label = toxicity[0]["label"].lower()
    score = toxicity[0]["score"]

    score_percent = round(score * 100, 2)

    score_label.config(
        text=f"Toxicity Score: {score_percent}%"
    )
    # =========================
    # Risk Level Logic
    # =========================

    if score_percent < 30:

        risk_label.config(
            text="Risk Level: LOW 🟢",
            fg="green"
        )

    elif score_percent < 70:

        risk_label.config(
            text="Risk Level: MEDIUM 🟡",
            fg="orange"
        )

    else:

        risk_label.config(
            text="Risk Level: HIGH 🔴",
            fg="red"
        )

    total_messages += 1

    if label == "toxic" and score > 0.7:

        toxic_messages += 1

        status_label.config(
            text="Status: TOXIC 🚨",
            fg="red"
        )

        toxic_history.append(text)

        history_box.delete("1.0", tk.END)

        for msg in toxic_history[-10:]:

            history_box.insert(
                tk.END,
                f"• {msg}\n\n"
            )

    else:

        safe_messages += 1

        status_label.config(
            text="Status: SAFE ✅",
            fg="green"
        )

    # =========================
    # Dashboard Statistics
    # =========================

    toxicity_rate = round(
        (toxic_messages / total_messages) * 100,
        2
    )

    dashboard_label.config(
        text=
        f"Total Messages: {total_messages}\n"
        f"Safe Messages: {safe_messages}\n"
        f"Toxic Messages: {toxic_messages}\n"
        f"Toxicity Rate: {toxicity_rate}%"
    )

    # =========================
    # Save Statistics
    # =========================

    with open("stats.txt", "w") as file:

        file.write(f"{total_messages}\n")
        file.write(f"{safe_messages}\n")
        file.write(f"{toxic_messages}\n")

# =========================
# GUI Window
# =========================

window = tk.Tk()

window.title("MuteX AI - AI Voice Moderation System")
window.geometry("850x800")

# =========================
# Title
# =========================

title_label = tk.Label(
    window,
    text="MuteX AI",
    font=("Arial", 24, "bold")
)

title_label.pack(pady=15)

# =========================
# Record Button
# =========================

record_button = tk.Button(
    window,
    text="Start Recording",
    font=("Arial", 14),
    command=start_recording
)

record_button.pack(pady=10)

# =========================
# Detected Text
# =========================

text_label = tk.Label(
    window,
    text="Detected Text:",
    font=("Arial", 14, "bold")
)

text_label.pack(pady=10)

text_output = tk.Text(
    window,
    height=8,
    width=80,
    font=("Arial", 11)
)

text_output.pack(pady=10)

# =========================
# Toxicity Score
# =========================

score_label = tk.Label(
    window,
    text="Toxicity Score: Waiting...",
    font=("Arial", 13)
)

score_label.pack(pady=5)

# =========================
# Status
# =========================

status_label = tk.Label(
    window,
    text="Status: Waiting...",
    font=("Arial", 14, "bold")
)

status_label.pack(pady=10)

# =========================
# Risk Level
# =========================

risk_label = tk.Label(
    window,
    text="Risk Level: Waiting...",
    font=("Arial", 13, "bold")
)

risk_label.pack(pady=5)

# =========================
# Dashboard
# =========================

dashboard_label = tk.Label(
    window,
    text=
    f"Total Messages: {total_messages}\n"
    f"Safe Messages: {safe_messages}\n"
    f"Toxic Messages: {toxic_messages}\n"
    f"Toxicity Rate: 0%",
    font=("Arial", 12, "bold"),
    justify="left"
)

dashboard_label.pack(pady=20)

# =========================
# Toxic History
# =========================

history_title = tk.Label(
    window,
    text="Recent Toxic Messages",
    font=("Arial", 14, "bold")
)

history_title.pack(pady=10)

history_box = tk.Text(
    window,
    height=8,
    width=80,
    font=("Arial", 10)
)

history_box.pack(pady=10)

# =========================
# Run App
# =========================

window.mainloop()