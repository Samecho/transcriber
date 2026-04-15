import os
import sys
import ctypes
import time
import threading
from collections import deque

# 修复 Windows COM 线程冲突
try:
    ctypes.windll.ole32.CoInitialize(None)
except:
    pass

import numpy as np
import soundcard as sc
import keyboard  # 核心库：负责监听 + 模拟按键
import pyperclip
from faster_whisper import WhisperModel
from PyQt6.QtWidgets import (QApplication, QMainWindow, QTextEdit, QVBoxLayout, 
                             QWidget, QLabel)
from PyQt6.QtCore import pyqtSignal, QObject, Qt

# --- 配置 ---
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
        
        # --- 注册快捷键 ---
        try:
            # 1. 复制文本 (Ctrl+Alt+C)
            keyboard.add_hotkey('ctrl+alt+c', self.copy_recent_15s)
            
            # 2. 自动粘贴+回车 (Ctrl+Alt+W)
            # 使用 suppress=False 确保不会拦截按键，减少冲突风险
            keyboard.add_hotkey('ctrl+alt+w', self.run_direct_paste, suppress=False)
            
            self.signals.status.emit("状态: 🟢 监听中 (Ctrl+Alt+W 粘贴)")
        except Exception as e:
            self.signals.status.emit(f"快捷键注册失败: {e}")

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
                    
                    if (total_duration > 1.5 and silence_chunks >= 3) or (total_duration > 12.0):
                        full_audio = np.concatenate(audio_buffer)
                        if np.max(np.abs(full_audio)) > 0.01:
                            self._transcribe_audio(full_audio)
                        audio_buffer = []
                        silence_chunks = 0
        except Exception as e:
            self.signals.status.emit(f"录音异常: {str(e)}")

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
            while self.history and self.history[0][0] < now - 60:
                self.history.popleft()     
        except Exception as e:
            print(f"转写错误: {e}")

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
            self.signals.status.emit(f"✅ 已复制")
            threading.Timer(0.8, lambda: self.signals.status.emit("状态: 🟢 监听中")).start()

    def run_direct_paste(self):
        # 移除任何逻辑锁，按了就触发
        threading.Thread(target=self.direct_paste_and_enter).start()

    # ========================================================
    # 🚀 修复版自动化逻辑 (去除 pyautogui，改用 keyboard)
    # ========================================================
    def direct_paste_and_enter(self):
        try:
            text = self.get_recent_text_str(35) 
            if not text:
                self.signals.status.emit("⚠️ 没听到问题")
                return

            # 1. 复制 Prompt
            prompt = (
                f"I am in an interview. The interviewer just asked:\n"
                f"\"{text}\"\n\n"
                f"Please give me a concise, confident answer (bullet points preferred) that I can say immediately."
            )
            pyperclip.copy(prompt)
            self.signals.status.emit("🚀 正在粘贴...")

            # 2. 强制清理按键状态 (解决第二次不触发的核心)
            # 有时候 Ctrl 或 Alt 会被系统认为还按着，导致 Ctrl+V 变成 Ctrl+Alt+V
            keyboard.release('ctrl')
            keyboard.release('alt')
            
            # 给一点点缓冲让物理按键信号过去
            time.sleep(0.2)
            
            # 3. 模拟按键 (使用 keyboard 库，比 pyautogui 更稳)
            keyboard.send('ctrl+v')
            time.sleep(0.1)
            keyboard.send('enter')
            
            self.signals.status.emit("✅ 已发送")
            threading.Timer(0.8, lambda: self.signals.status.emit("状态: 🟢 监听中")).start()
            
        except Exception as e:
            print(f"自动化错误: {e}")
            self.signals.status.emit("❌ 粘贴出错")

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI 面试助手 (RTX本地版)")
        self.setFixedSize(500, 250)
        # 保持置顶
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)

        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)

        self.info_label = QLabel("光标点入输入框 -> 按 Ctrl+Alt+W")
        self.info_label.setStyleSheet("color: #00ff00; font-weight: bold; background-color: #333; padding: 8px; border-radius: 5px;")
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.info_label)

        self.status_label = QLabel("正在初始化 RTX 3050...")
        self.status_label.setStyleSheet("color: #888; margin-top: 5px;")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.status_label)

        self.text_display = QTextEdit()
        self.text_display.setReadOnly(True)
        self.text_display.setPlaceholderText("等待语音输入...")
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
        self.transcribe_box = self.text_display 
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