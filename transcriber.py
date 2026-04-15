import os
import sys
import ctypes
import time
import threading
import datetime
from collections import deque

# 修复 Windows COM 线程冲突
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
                             QWidget, QLabel, QPushButton, QMessageBox, QDialog, QHBoxLayout)
from PyQt6.QtCore import pyqtSignal, QObject, Qt

# --- Configuration ---
MODEL_PATH = "base.en"   # 推荐用于 CPU 和 GPU 兼容的甜点级模型
SAMPLE_RATE = 16000

# 默认 Prompt 模板
DEFAULT_PROMPT = (
    "Act as an AI assistant simulating a human candidate in an interview of computer science.\n"
    "Follow these rules when answering questions:\n"
    "1. Speak like a real person: natural, conversational, and clear.\n"
    "2. Only answer what is asked. Keep it concise (around 100 words).\n"
    "3. Use a confident but friendly tone.\n\n"
    "Question: \"{content}\""
)

class TranscribeSignal(QObject):
    new_text = pyqtSignal(str)
    status = pyqtSignal(str)

class TranscriberEngine:
    def __init__(self, signals):
        self.signals = signals
        self.history = deque()
        self.is_running = False
        self.last_sentence = ""
        self.current_prompt_template = DEFAULT_PROMPT 

        # ==========================================
        # 🚀 智能硬件检测与动态回退逻辑
        # ==========================================
        self.signals.status.emit("Status: ⏳ Initializing Engine...")
        
        try:
            # 策略一：先尝试使用 GPU (CUDA + float16)
            self.model = WhisperModel(MODEL_PATH, device="cuda", compute_type="float16")
            self.signals.status.emit("Status: 🟢 Ready (GPU Accelerated)")
            print("Successfully loaded model on GPU.")
            
        except Exception as gpu_error:
            # 如果显卡不支持或驱动太老，捕获错误并无缝切换到 CPU
            print(f"GPU initialization failed: {gpu_error}. Falling back to CPU...")
            self.signals.status.emit("Status: ⏳ GPU failed, switching to CPU...")
            
            try:
                # 获取电脑的逻辑核心数，并留出一个核心给系统，确保榨干 CPU 性能
                cpu_cores = os.cpu_count()
                optimal_threads = max(4, cpu_cores - 1) if cpu_cores else 4
                
                # 策略二：退网使用 CPU (int8 + 多线程拉满)
                self.model = WhisperModel(MODEL_PATH, device="cpu", compute_type="int8", cpu_threads=optimal_threads)
                self.signals.status.emit(f"Status: 🟢 Ready (CPU Mode, {optimal_threads} Threads)")
                print(f"Successfully loaded model on CPU with {optimal_threads} threads.")
                
            except Exception as cpu_error:
                self.signals.status.emit(f"Status: ❌ Fatal Error: {cpu_error}")
                self.model = None
                print(f"Fatal Error: {cpu_error}")

    def set_prompt_template(self, template):
        """更新 Prompt 模板"""
        self.current_prompt_template = template

    def start(self):
        if not self.model:
            return
        self.is_running = True
        threading.Thread(target=self._capture_loop, daemon=True).start()
        
        try:
            # 1. 复制最近文本 (Ctrl+Alt+C)
            keyboard.add_hotkey('ctrl+alt+c', self.copy_recent_15s)
            
            # 2. 自动粘贴 Prompt + Enter (Ctrl+Alt+Q)
            keyboard.add_hotkey('ctrl+alt+q', self.run_direct_paste, suppress=False)
            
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
                    # 简单降噪/静音检测逻辑
                    chunk = np.mean(data, axis=1).astype(np.float32) if len(data.shape) > 1 else data.astype(np.float32)
                    audio_buffer.append(chunk)
                    
                    if np.max(np.abs(chunk)) < 0.01:
                        silence_chunks += 1
                    else:
                        silence_chunks = 0 
                    
                    total_duration = len(audio_buffer) * 0.2
                    
                    # 逻辑: >1.5s 静音 OR >12s 时长 -> 开始转录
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
            # 保留最近 60 秒的历史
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

            # --- 使用自定义 Prompt ---
            template = self.current_prompt_template
            
            # 简单的替换逻辑：如果模板里包含 {content} 就替换，否则直接追加在后面
            if "{content}" in template:
                final_prompt = template.replace("{content}", text)
            else:
                final_prompt = f"{template}\n\n{text}"
            
            pyperclip.copy(final_prompt)
            self.signals.status.emit("🚀 Pasting Prompt...")

            # 强制释放按键避免组合键冲突
            keyboard.release('ctrl')
            keyboard.release('alt')
            time.sleep(0.2)
            
            # 模拟按键
            keyboard.send('ctrl+v')
            time.sleep(0.1)
            keyboard.send('enter')
            
            self.signals.status.emit("✅ Sent")
            threading.Timer(0.8, lambda: self.signals.status.emit("Status: 🟢 Listening")).start()
            
        except Exception as e:
            print(f"Automation Error: {e}")
            self.signals.status.emit("❌ Paste Failed")


# --- Prompt 编辑窗口 ---
class PromptEditor(QDialog):
    def __init__(self, current_prompt, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Edit System Prompt")
        self.setFixedSize(400, 300)
        self.setStyleSheet("background-color: #252526; color: white;")
        
        layout = QVBoxLayout()
        
        label = QLabel("Use <b>{content}</b> as placeholder for transcribed text.")
        label.setStyleSheet("color: #aaa; font-size: 12px;")
        layout.addWidget(label)
        
        self.text_edit = QTextEdit()
        self.text_edit.setPlainText(current_prompt)
        self.text_edit.setStyleSheet("background-color: #1e1e1e; border: 1px solid #444;")
        layout.addWidget(self.text_edit)
        
        btn_layout = QHBoxLayout()
        save_btn = QPushButton("Save")
        save_btn.setStyleSheet("background-color: #0e639c; padding: 5px;")
        save_btn.clicked.connect(self.accept)
        
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setStyleSheet("background-color: #333; padding: 5px;")
        cancel_btn.clicked.connect(self.reject)
        
        btn_layout.addWidget(save_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)
        
        self.setLayout(layout)
    
    def get_text(self):
        return self.text_edit.toPlainText()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Task Manager") # 伪装标题
        self.setFixedSize(500, 300) 
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)

        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)

        # Info Label
        self.info_label = QLabel("Click Input Box -> Press Ctrl+Alt+Q")
        self.info_label.setStyleSheet("color: #00ff00; font-weight: bold; background-color: #333; padding: 8px; border-radius: 5px;")
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.info_label)

        # Status Label
        self.status_label = QLabel("Initializing Engine...")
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

        # Settings Button
        self.settings_btn = QPushButton("⚙️ Edit Prompt")
        self.settings_btn.setStyleSheet("""
            QPushButton {
                background-color: #333; color: #ccc; border: none; padding: 5px;
            }
            QPushButton:hover { background-color: #444; }
        """)
        self.settings_btn.clicked.connect(self.open_prompt_editor)
        layout.addWidget(self.settings_btn)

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
    
    def open_prompt_editor(self):
        """打开 Prompt 编辑对话框"""
        editor = PromptEditor(self.engine.current_prompt_template, self)
        if editor.exec():
            new_prompt = editor.get_text()
            self.engine.set_prompt_template(new_prompt)
            self.status_label.setText("✅ Prompt Updated")

    def closeEvent(self, event):
        """重写关闭事件：询问是否保存记录"""
        reply = QMessageBox.question(
            self, 'Export Log', 
            "Do you want to export the transcription log to a text file?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, 
            QMessageBox.StandardButton.Yes
        )

        if reply == QMessageBox.StandardButton.Yes:
            try:
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                filename = f"transcript_{timestamp}.txt"
                
                content = self.text_display.toPlainText()
                
                with open(filename, "w", encoding="utf-8") as f:
                    f.write(content)
                
                event.accept()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save file: {e}")
                event.accept() 
        else:
            event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.setStyleSheet("QMainWindow {background-color: #252526;}")
    window.show()
    sys.exit(app.exec())