import os
import sys
import ctypes
import time
import threading
from collections import deque

# Fix Windows COM thread conflict
try:
    ctypes.windll.ole32.CoInitialize(None)
except:
    pass

import numpy as np
import soundcard as sc
import keyboard  
import pyperclip
from faster_whisper import WhisperModel
from PyQt6.QtWidgets import (QApplication, QMainWindow, QTextEdit, QVBoxLayout, 
                             QWidget, QLabel)
from PyQt6.QtCore import pyqtSignal, QObject, Qt

# --- Configuration ---
MODEL_PATH = "small.en"   
DEVICE = "cuda"           
COMPUTE_TYPE = "float16" 
SAMPLE_RATE = 16000

class TranscribeSignal(QObject):
    new_text = pyqtSignal(str)
    status = pyqtSignal(str)

class TranscriberEngine:
    def __init__(self, signals):
        self.signals = signals
        self.model = WhisperModel(MODEL_PATH, device=DEVICE, compute_type=COMPUTE_TYPE)
        self.history = deque()
        self.is_running = False
        self.last_sentence = ""

    def start(self):
        self.is_running = True
        threading.Thread(target=self._capture_loop, daemon=True).start()
        
        try:
            # 1. Copy recent text (Ctrl+Alt+C)
            keyboard.add_hotkey('ctrl+alt+c', self.copy_recent_15s)
            
            # 2. Auto-Paste Prompt + Enter (Ctrl+Alt+W)
            keyboard.add_hotkey('ctrl+alt+w', self.run_direct_paste, suppress=False)
            
            self.signals.status.emit("Status: 🟢 Listening (Ctrl+Alt+W to Paste)")
        except Exception as e:
            self.signals.status.emit(f"Hotkey Error: {e}")

    def _capture_loop(self):
        try:
            speaker = sc.default_speaker()
            mic = sc.get_microphone(id=speaker.id, include_loopback=True)
            
            audio_buffer = []
            CHUNK_SIZE = int(SAMPLE_RATE * 0.2)
            silence_chunks = 0
            
            with mic.recorder(samplerate=SAMPLE_RATE) as recorder:
                while self.is_running:
                    data = recorder.record(numframes=CHUNK_SIZE)
                    chunk = np.mean(data, axis=1).astype(np.float32) if len(data.shape) > 1 else data.astype(np.float32)
                    audio_buffer.append(chunk)
                    
                    if np.max(np.abs(chunk)) < 0.01:
                        silence_chunks += 1
                    else:
                        silence_chunks = 0 
                    
                    total_duration = len(audio_buffer) * 0.2
                    
                    # Logic: >1.5s silence OR >12s duration -> Transcribe
                    if (total_duration > 1.5 and silence_chunks >= 3) or (total_duration > 12.0):
                        full_audio = np.concatenate(audio_buffer)
                        if np.max(np.abs(full_audio)) > 0.01:
                            self._transcribe_audio(full_audio)
                        audio_buffer = []
                        silence_chunks = 0
        except Exception as e:
            self.signals.status.emit(f"Audio Error: {str(e)}")

    def _transcribe_audio(self, audio_data):
        try:
            segments, _ = self.model.transcribe(
                audio_data, language="en", beam_size=5, condition_on_previous_text=True
            )
            for segment in segments:
                text = segment.text.strip()
                if len(text) > 1 and text != self.last_sentence:
                    now = time.time()
                    self.history.append((now, text))
                    self.signals.new_text.emit(text)
                    self.last_sentence = text
            now = time.time()
            # Keep history for 60 seconds
            while self.history and self.history[0][0] < now - 60:
                self.history.popleft()     
        except Exception as e:
            print(f"Transcribe Error: {e}")

    def get_recent_text_str(self, seconds=20):
        now = time.time()
        recent_texts = []
        for ts, text in self.history:
            if ts > now - seconds:
                if not recent_texts or text != recent_texts[-1]:
                    recent_texts.append(text)
        return " ".join(recent_texts).strip()

    def copy_recent_15s(self):
        text = self.get_recent_text_str(15)
        if text:
            pyperclip.copy(text)
            self.signals.status.emit(f"✅ Copied recent text")
            threading.Timer(0.8, lambda: self.signals.status.emit("Status: 🟢 Listening")).start()

    def run_direct_paste(self):
        threading.Thread(target=self.direct_paste_and_enter).start()

    # ========================================================
    # 🚀 Automation Logic (Paste Prompt + Enter)
    # ========================================================
    def direct_paste_and_enter(self):
        try:
            text = self.get_recent_text_str(35) 
            if not text:
                self.signals.status.emit("⚠️ No text detected")
                return

            # --- Custom Prompt ---
            prompt = (
                f"Act as an AI assistant simulating a human candidate in an interview of computer science.\n"
                f"Follow these rules when answering questions:\n"
                f"1. Speak like a real person: natural, conversational, and clear.\n"
                f"2. Only answer what is asked. Keep it concise (around 100 words).\n"
                f"3. Use a confident but friendly tone.\n\n"
                f"Question: \"{text}\""
            )
            
            pyperclip.copy(prompt)
            self.signals.status.emit("🚀 Pasting Prompt...")

            # Force release keys to avoid conflict (Ctrl+V becoming Ctrl+Alt+V)
            keyboard.release('ctrl')
            keyboard.release('alt')
            time.sleep(0.2)
            
            # Simulate key presses
            keyboard.send('ctrl+v')
            time.sleep(0.1)
            keyboard.send('enter')
            
            self.signals.status.emit("✅ Sent")
            threading.Timer(0.8, lambda: self.signals.status.emit("Status: 🟢 Listening")).start()
            
        except Exception as e:
            print(f"Automation Error: {e}")
            self.signals.status.emit("❌ Paste Failed")

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Task Manager")
        self.setFixedSize(500, 250)
        # Always on top
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)

        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)

        # Info Label
        self.info_label = QLabel("Click Input Box -> Press Ctrl+Alt+W")
        self.info_label.setStyleSheet("color: #00ff00; font-weight: bold; background-color: #333; padding: 8px; border-radius: 5px;")
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.info_label)

        # Status Label
        self.status_label = QLabel("Initializing RTX 3050...")
        self.status_label.setStyleSheet("color: #888; margin-top: 5px;")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.status_label)

        # Text Display Area
        self.text_display = QTextEdit()
        self.text_display.setReadOnly(True)
        self.text_display.setPlaceholderText("Waiting for audio input...")
        self.text_display.setStyleSheet("""
            QTextEdit { 
                background-color: #1e1e1e; 
                color: #ffffff; 
                font-size: 14px; 
                font-family: 'Segoe UI', sans-serif;
                border: 1px solid #444;
            }
        """)
        layout.addWidget(self.text_display)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        self.signals = TranscribeSignal()
        self.signals.new_text.connect(self.update_text)
        self.signals.status.connect(self.update_status)

        self.engine = TranscriberEngine(self.signals)
        threading.Thread(target=self.engine.start, daemon=True).start()

    def update_text(self, text):
        self.text_display.append(text)
        self.text_display.verticalScrollBar().setValue(self.text_display.verticalScrollBar().maximum())

    def update_status(self, status):
        self.status_label.setText(status)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.setStyleSheet("QMainWindow {background-color: #252526;}")
    window.show()
    sys.exit(app.exec())