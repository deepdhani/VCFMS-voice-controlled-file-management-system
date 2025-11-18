# ============================
# BLOCK 1 – Imports & NLP
# ============================
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # silence HF warnings

import sys
import time
import random
import shutil
import tempfile
import threading
import subprocess
import tkinter as tk
from tkinter import ttk, filedialog, simpledialog, messagebox

# Audio / Voice
import pyttsx3
import sounddevice as sd
import soundfile as sf
import speech_recognition as sr

# NLP / Matching
from rapidfuzz import fuzz, process

# Transformers (for bilingual intent)
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel


# --------------------------------
# Bilingual (English + Hindi) Intent Engine
# --------------------------------
class BilingualIntentEngine:
    """
    Uses a multilingual transformer (English + Hindi)
    + cosine similarity between sentence & intent phrases.
    Loaded asynchronously so UI does not freeze.
    """
    def __init__(self):
        self.model_name = "distilbert-base-multilingual-cased"
        self.tokenizer = None
        self.model = None
        self.embeddings = None
        self.labels = None
        self.sentences = None
        self.loaded = False

        # Intent training dataset (English + Hinglish/Hindi)
        self.intent_phrases = {
            "open": [
                "open file", "open folder", "open this", "show this",
                "open downloads", "open desktop", "open documents",
                "file kholo", "folder kholo", "downloads kholo",
                "ye file khol do", "ye folder open karo"
            ],
            "delete": [
                "delete file", "delete this", "remove this", "erase file",
                "delete folder", "delete kar do", "isko hata do",
                "ye delete karo", "ye hata do"
            ],
            "rename": [
                "rename this", "change name", "update name",
                "naam badal do", "iska naam change karo"
            ],
            "copy": [
                "copy this", "make a copy", "duplicate this",
                "copy kar do", "iska copy banao"
            ],
            "move": [
                "move this", "move file", "shift this", "relocate file",
                "idhar se udhar le jao", "isko move karo"
            ],
            "preview": [
                "preview this", "show preview", "open preview",
                "andar kya hai dikhao", "content dikhao"
            ],
            "back": [
                "go back", "back one step", "previous folder",
                "back", "piche jao", "wapas jao"
            ],
            "create_file": [
                "create new file", "make a file", "new document",
                "nayi file banao", "file create karo"
            ],
            "create_folder": [
                "create new folder", "make folder", "new directory",
                "naya folder banao", "folder create karo"
            ],
        }

        # Build sentence-label lists
        self.sentences = []
        self.labels = []
        for intent, phrases in self.intent_phrases.items():
            for p in phrases:
                self.sentences.append(p)
                self.labels.append(intent)

        # Load model asynchronously
        threading.Thread(target=self._load_model, daemon=True).start()

    def _load_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.embeddings = self._encode(self.sentences)
        self.loaded = True
        print("[BERT] Multilingual model loaded ✔")

    def _encode(self, texts):
        tokens = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            output = self.model(**tokens)
        cls = output.last_hidden_state[:, 0, :]
        return F.normalize(cls, p=2, dim=1)

    def predict_intent(self, sentence: str) -> str:
        if not self.loaded:
            return "loading"
        sentence = (sentence or "").strip()
        if not sentence:
            return "unknown"
        emb = self._encode([sentence])
        sims = torch.mm(emb, self.embeddings.T)[0]
        idx = torch.argmax(sims).item()
        score = sims[idx].item()
        # print("DEBUG BERT:", self.labels[idx], score)
        return self.labels[idx] if score > 0.25 else "unknown"


# --------------------------------
# Entity Recognizer (file/folder names)
# --------------------------------
class EntityRecognizer:
    """
    Fuzzy matches spoken text to filenames/folders in current dir.
    Handles things like: 'dot pdf', 'underscore', etc.
    """
    def __init__(self):
        self.replacements = {
            "dot pdf": ".pdf",
            "dot txt": ".txt",
            "dot py": ".py",
            "dot jpg": ".jpg",
            "dot png": ".png",
            "dot exe": ".exe",
            "underscore": "_",
            "dash": "-",
            "space": " ",
        }

    def normalize(self, text: str) -> str:
        text = text.lower()
        for k, v in self.replacements.items():
            text = text.replace(k, v)
        return text

    def find_best(self, text: str, directory: str):
        if not os.path.exists(directory):
            return None
        text = self.normalize(text)
        files = os.listdir(directory)
        if not files:
            return None

        result = process.extractOne(text, files, scorer=fuzz.partial_ratio)
        if result is None:
            return None

        match, score, *_ = result
        return match if score >= 60 else None# ============================
# BLOCK 2 – UI & INIT
# ============================
class VoiceControlledFileExplorer:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Voice File Explorer (EN + HI)")
        self.root.geometry("1280x750")

        # State
        self.current_dir = tk.StringVar(value=os.path.expanduser("~"))
        self.previous_dirs = []
        self.clipboard = {}

        # Engines
        self.intent_engine = BilingualIntentEngine()
        self.entity_recognizer = EntityRecognizer()
        self.recognizer = sr.Recognizer()

        # Audio
        self.SRATE = 16000
        self.CHANNELS = 1
        self.background_stop = None

        # Animation
        self.wave_running = False
        self.dot_glow = False

        self.setup_styles()
        self.setup_ui()

    # ---------- Styles ----------
    def setup_styles(self):
        s = ttk.Style()
        s.theme_use("clam")

        self.bg = "#f5f5f7"
        self.sidebar_bg = "#ececf0"
        self.card_bg = "#ffffff"

        s.configure("Background.TFrame", background=self.bg)
        s.configure("Sidebar.TFrame", background=self.sidebar_bg)
        s.configure("Card.TFrame", background=self.card_bg)

    # ---------- UI Layout ----------
    def setup_ui(self):
        # TOP BAR
        top = ttk.Frame(self.root, style="Background.TFrame")
        top.pack(fill=tk.X, padx=16, pady=(12, 4))

        ttk.Label(
            top,
            text="🗂 Voice File Explorer",
            font=("Helvetica", 16, "bold"),
            background=self.bg
        ).pack(side=tk.LEFT)

        # AI status label
        self.ai_status = tk.StringVar(value="AI loading…")
        ttk.Label(
            top,
            textvariable=self.ai_status,
            background=self.bg,
            foreground="red"
        ).pack(side=tk.LEFT, padx=16)

        # Right side: glow dot + last speech
        right = ttk.Frame(top, style="Background.TFrame")
        right.pack(side=tk.RIGHT)

        # Glow dot
        self.dot_canvas = tk.Canvas(right, width=14, height=14, bg=self.bg, highlightthickness=0)
        self.dot_canvas.pack(side=tk.RIGHT, padx=10)
        self.dot_id = self.dot_canvas.create_oval(2, 2, 12, 12, fill="#bbbbbb")

        # Last speech
        self.last_spoken = tk.StringVar(value="Speech: (none)")
        ttk.Label(right, textvariable=self.last_spoken, background=self.bg).pack(side=tk.RIGHT, padx=10)

        # Waveform
        wf_frame = ttk.Frame(self.root, style="Background.TFrame")
        wf_frame.pack(fill=tk.X, padx=16)
        self.wave_canvas = tk.Canvas(wf_frame, height=26, bg=self.bg, highlightthickness=0)
        self.wave_canvas.pack(fill=tk.X)

        # PATH BAR
        pathbar = ttk.Frame(self.root, style="Background.TFrame")
        pathbar.pack(fill=tk.X, padx=16, pady=6)

        ttk.Label(pathbar, text="Path:", background=self.bg).pack(side=tk.LEFT)
        ttk.Label(pathbar, textvariable=self.current_dir, background=self.bg).pack(side=tk.LEFT, padx=8)

        ttk.Button(pathbar, text="Change", command=self.change_directory).pack(side=tk.RIGHT)

        # MAIN AREA
        main = ttk.Frame(self.root, style="Background.TFrame")
        main.pack(fill=tk.BOTH, expand=True, padx=16, pady=8)

        paned = ttk.Panedwindow(main, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)

        # Sidebar
        side = ttk.Frame(paned, style="Sidebar.TFrame", width=220)
        paned.add(side, weight=1)

        ttk.Label(
            side,
            text=" QUICK ACCESS ",
            background=self.sidebar_bg,
            font=("Helvetica", 11, "bold")
        ).pack(padx=12, pady=(12, 6))

        self.add_sidebar_button(side, "Home", os.path.expanduser("~"))
        self.add_sidebar_button(side, "Desktop", os.path.join(os.path.expanduser("~"), "Desktop"))
        self.add_sidebar_button(side, "Documents", os.path.join(os.path.expanduser("~"), "Documents"))
        self.add_sidebar_button(side, "Downloads", os.path.join(os.path.expanduser("~"), "Downloads"))

        # Content card
        content = ttk.Frame(paned, style="Card.TFrame")
        paned.add(content, weight=5)

        tv_frame = ttk.Frame(content, style="Card.TFrame")
        tv_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        scrollbar = ttk.Scrollbar(tv_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.tree = ttk.Treeview(
            tv_frame,
            columns=("Name", "Type", "Size", "Modified"),
            show="headings",
            yscrollcommand=scrollbar.set
        )
        self.tree.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.tree.yview)

        for col, width in [("Name", 450), ("Type", 120), ("Size", 90), ("Modified", 160)]:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=width)

        self.tree.bind("<Double-1>", self.on_double_click)

        self.populate_tree(self.current_dir.get())

        # BOTTOM BAR
        bottom = ttk.Frame(self.root, style="Background.TFrame")
        bottom.pack(fill=tk.X, padx=16, pady=(8, 12))

        ttk.Button(bottom, text="🎤 Start/Stop Listening", command=self.toggle_listening).pack(side=tk.LEFT, padx=5)
        ttk.Button(bottom, text="🗣 Single Command", command=self.single_command).pack(side=tk.LEFT, padx=5)

        # File ops
        ops = ttk.Frame(bottom, style="Background.TFrame")
        ops.pack(side=tk.RIGHT)

        for label, func in [
            ("Open", self.open_selected),
            ("Back", self.go_back),
            ("Rename", self.rename_selected),
            ("Copy", self.copy_selected),
            ("Move", self.move_selected),
            ("Delete", self.delete_selected),
            ("Preview", self.preview_selected),
            ("Paste", self.paste_clipboard),
            ("New Folder", self.create_folder),
            ("New File", self.create_file),
        ]:
            ttk.Button(ops, text=label, command=func).pack(side=tk.LEFT, padx=3)

        # Start AI status polling
        self.check_ai_loaded()

    def add_sidebar_button(self, parent, label, path):
        def handler():
            if os.path.exists(path):
                self.previous_dirs.append(self.current_dir.get())
                self.current_dir.set(path)
                self.populate_tree(path)
                self.speak("Folder opened")
            else:
                self.speak(f"{label} folder not found")

        ttk.Button(parent, text=label, command=handler).pack(anchor="w", padx=12, pady=3)

    def check_ai_loaded(self):
        if self.intent_engine.loaded:
            self.ai_status.set("AI ready ✔ (EN + HI)")
        else:
            self.ai_status.set("AI loading…")
            self.root.after(500, self.check_ai_loaded)# ============================
# BLOCK 3 – File Operations
# ============================
    def populate_tree(self, directory):
        self.tree.delete(*self.tree.get_children())
        try:
            for item in os.listdir(directory):
                full = os.path.join(directory, item)
                isdir = os.path.isdir(full)
                size = "" if isdir else f"{os.path.getsize(full)/1024:.1f} KB"
                modified = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(full)))
                self.tree.insert("", "end", values=(item, "Folder" if isdir else "File", size, modified))
        except Exception as e:
            print("Error populating tree:", e)

    # ---- Helpers ----
    def get_selected_path(self):
        selected = self.tree.focus()
        if not selected:
            return None
        name = self.tree.item(selected, "values")[0]
        return os.path.join(self.current_dir.get(), name)

    # ---- Open ----
    def open_selected(self):
        path = self.get_selected_path()
        if not path:
            self.speak("No item selected")
            return
        self._open_path(path)

    def _open_path(self, path):
        if os.path.isdir(path):
            self.previous_dirs.append(self.current_dir.get())
            self.current_dir.set(path)
            self.populate_tree(path)
            self.speak("Folder opened")
        else:
            try:
                if sys.platform.startswith("win"):
                    os.startfile(path)
                elif sys.platform == "darwin":
                    subprocess.call(["open", path])
                else:
                    subprocess.call(["xdg-open", path])
                self.speak("File opened")
            except:
                self.speak("Could not open")

    def on_double_click(self, event):
        path = self.get_selected_path()
        if path:
            self._open_path(path)

    # ---- Back ----
    def go_back(self):
        if not self.previous_dirs:
            self.speak("No previous folder")
            return
        prev = self.previous_dirs.pop()
        self.current_dir.set(prev)
        self.populate_tree(prev)
        self.speak("Back")

    # ---- Rename ----
    def rename_selected(self):
        path = self.get_selected_path()
        if not path:
            self.speak("No item selected")
            return
        old_name = os.path.basename(path)
        new_name = simpledialog.askstring("Rename", f"Enter new name for {old_name}:")
        if not new_name:
            self.speak("Rename cancelled")
            return
        try:
            new_path = os.path.join(self.current_dir.get(), new_name)
            os.rename(path, new_path)
            self.populate_tree(self.current_dir.get())
            self.speak("Item renamed")
        except:
            self.speak("Rename failed")

    # ---- Delete ----
    def delete_selected(self):
        path = self.get_selected_path()
        if not path:
            self.speak("No item selected")
            return
        name = os.path.basename(path)
        if not messagebox.askyesno("Delete", f"Delete {name}?"):
            return
        self._delete_path(path)

    def _delete_path(self, path):
        try:
            if os.path.isdir(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
            self.populate_tree(self.current_dir.get())
            self.speak("Item deleted")
        except:
            self.speak("Delete failed")

    # ---- Copy / Move / Paste ----
    def copy_selected(self):
        path = self.get_selected_path()
        if not path:
            self.speak("No item selected")
            return
        self.clipboard = {"path": path, "mode": "copy"}
        self.speak("Copied")

    def move_selected(self):
        path = self.get_selected_path()
        if not path:
            self.speak("No item selected")
            return
        self.clipboard = {"path": path, "mode": "move"}
        self.speak("Ready to move")

    def paste_clipboard(self):
        if not self.clipboard:
            self.speak("Clipboard is empty")
            return
        src = self.clipboard["path"]
        mode = self.clipboard["mode"]
        dst = os.path.join(self.current_dir.get(), os.path.basename(src))
        try:
            if mode == "copy":
                if os.path.isdir(src):
                    shutil.copytree(src, dst)
                else:
                    shutil.copy2(src, dst)
            else:
                shutil.move(src, dst)
                self.clipboard = {}
            self.populate_tree(self.current_dir.get())
            self.speak("Paste complete")
        except:
            self.speak("Paste failed")

    # ---- Preview ----
    def preview_selected(self):
        path = self.get_selected_path()
        if not path:
            self.speak("No item selected")
            return
        self._open_path(path)

    # ---- New Folder / File ----
    def create_folder(self):
        name = simpledialog.askstring("New Folder", "Enter folder name:")
        if not name:
            self.speak("Cancelled")
            return
        try:
            os.makedirs(os.path.join(self.current_dir.get(), name), exist_ok=True)
            self.populate_tree(self.current_dir.get())
            self.speak("Folder created")
        except:
            self.speak("Could not create folder")

    def create_file(self):
        name = simpledialog.askstring("New File", "Enter file name:")
        if not name:
            self.speak("Cancelled")
            return
        try:
            with open(os.path.join(self.current_dir.get(), name), "w"):
                pass
            self.populate_tree(self.current_dir.get())
            self.speak("File created")
        except:
            self.speak("Could not create file")

    # ---- Change Directory ----
    def change_directory(self):
        new_dir = filedialog.askdirectory(initialdir=self.current_dir.get())
        if new_dir:
            self.previous_dirs.append(self.current_dir.get())
            self.current_dir.set(new_dir)
            self.populate_tree(new_dir)
            self.speak("Directory changed")# ============================
# BLOCK 4 – Audio + Animation + TTS
# ============================
    # ---- Glow Dot ----
    def glow_on(self):
        self.dot_glow = True
        self._pulse_dot()

    def glow_off(self):
        self.dot_glow = False
        self.dot_canvas.itemconfig(self.dot_id, fill="#bbbbbb")

    def _pulse_dot(self):
        if not self.dot_glow:
            return
        cur = self.dot_canvas.itemcget(self.dot_id, "fill")
        nxt = "#ff4444" if cur == "#ff9999" else "#ff9999"
        self.dot_canvas.itemconfig(self.dot_id, fill=nxt)
        self.root.after(350, self._pulse_dot)

    # ---- Waveform ----
    def wave_start(self):
        self.wave_running = True
        self._wave_tick()

    def wave_stop(self):
        self.wave_running = False
        self.wave_canvas.delete("all")

    def _wave_tick(self):
        if not self.wave_running:
            return
        w = self.wave_canvas.winfo_width()
        h = self.wave_canvas.winfo_height()
        self.wave_canvas.delete("all")

        x = 0
        bar_w = 6
        gap = 3
        while x < w:
            bh = random.randint(5, h - 5)
            y0 = (h - bh) // 2
            y1 = y0 + bh
            self.wave_canvas.create_rectangle(
                x, y0, x + bar_w, y1, fill="#ff5555", outline=""
            )
            x += bar_w + gap

        self.root.after(70, self._wave_tick)

    # ---- Recording ----
    def record_audio(self, duration=3):
        data = sd.rec(int(self.SRATE * duration), samplerate=self.SRATE, channels=self.CHANNELS)
        sd.wait()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        sf.write(tmp.name, data, self.SRATE)
        return tmp.name

    # ---- STT ----
    def transcribe(self, path):
        try:
            with sr.AudioFile(path) as source:
                self.recognizer.adjust_for_ambient_noise(source)
                audio = self.recognizer.record(source)
            text = self.recognizer.recognize_google(audio)
            return text.lower()
        except Exception as e:
            print("STT error:", e)
            return ""

    # ---- TTS ----
    def speak(self, text):
        print("TTS:", text)
        try:
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print("TTS error:", e)# ============================
# BLOCK 5 – Voice Control Logic
# ============================
    # ---- Real-time continuous listening ----
    def toggle_listening(self):
        if self.background_stop:
            # Stop listening
            self.background_stop(wait_for_stop=False)
            self.background_stop = None
            self.glow_off()
            self.wave_stop()
            self.speak("Stopped listening")
            return

        # Start listening
        try:
            mic = sr.Microphone()
        except:
            messagebox.showerror("Error", "Microphone not found")
            return

        self.glow_on()
        self.wave_start()
        self.speak("Listening")

        def callback(recog, audio):
            try:
                text = recog.recognize_google(audio).lower()
                self.last_spoken.set(f"Speech: {text}")
                self.root.after(0, lambda: self.process_voice(text))
            except:
                pass

        self.background_stop = self.recognizer.listen_in_background(
            mic, callback, phrase_time_limit=5
        )

    # ---- Single command ----
    def single_command(self):
        path = self.record_audio()
        self.glow_on()
        self.wave_start()
        text = self.transcribe(path)
        self.glow_off()
        self.wave_stop()
        self.last_spoken.set(f"Speech: {text}")
        self.process_voice(text)

    # ---- Main voice processor ----
    def process_voice(self, text: str):
        text = (text or "").lower().strip()
        if not text:
            self.speak("I did not hear clearly")
            return

        # HARD overrides (no AI)
        if "stop listening" in text:
            if self.background_stop:
                self.toggle_listening()
            return
        if "start listening" in text:
            if not self.background_stop:
                self.toggle_listening()
            return

        # KEYWORD bias
        forced_intent = None
        if any(w in text for w in ["copy", "duplicate", "copy kar", "copy karo"]):
            forced_intent = "copy"
        elif any(w in text for w in ["delete", "remove", "erase", "delete kar", "hata do"]):
            forced_intent = "delete"
        elif any(w in text for w in ["rename", "name change", "naam badal"]):
            forced_intent = "rename"
        elif any(w in text for w in ["move", "shift", "relocate", "idhar se udhar"]):
            forced_intent = "move"
        elif any(w in text for w in ["preview", "show preview", "andar kya hai"]):
            forced_intent = "preview"
        elif any(w in text for w in ["go back", "back", "piche jao", "wapas jao"]):
            forced_intent = "back"
        elif any(w in text for w in ["new file", "create file", "nayi file"]):
            forced_intent = "create_file"
        elif any(w in text for w in ["new folder", "create folder", "naya folder"]):
            forced_intent = "create_folder"
        elif any(w in text for w in ["open", "khol", "khol do", "open karo", "show"]):
            forced_intent = "open"

        # BERT intent as backup
        if not forced_intent:
            intent = self.intent_engine.predict_intent(text)
        else:
            intent = forced_intent

        directory = self.current_dir.get()
        entity = self.entity_recognizer.find_best(text, directory)

        print("\n[VOICE]", text)
        print("[Intent]", intent)
        print("[Entity]", entity)

        # ------- actions -------
        if intent == "open":
            if entity:
                path = os.path.join(directory, entity)
                self._open_path(path)
            else:
                # fallback: open selected
                path = self.get_selected_path()
                if path:
                    self._open_path(path)
                else:
                    self.speak("Could not detect what to open")
            return

        if intent == "delete":
            if entity:
                path = os.path.join(directory, entity)
                if messagebox.askyesno("Delete", f"Delete {entity}?"):
                    self._delete_path(path)
            else:
                self.delete_selected()
            return

        if intent == "rename":
            self.rename_selected()
            return

        if intent == "copy":
            if entity:
                self.clipboard = {"path": os.path.join(directory, entity), "mode": "copy"}
                self.speak("Copied")
            else:
                self.copy_selected()
            return

        if intent == "move":
            if entity:
                self.clipboard = {"path": os.path.join(directory, entity), "mode": "move"}
                self.speak("Ready to move")
            else:
                self.move_selected()
            return

        if intent == "preview":
            if entity:
                # select & open
                path = os.path.join(directory, entity)
                self._open_path(path)
            else:
                self.preview_selected()
            return

        if intent == "back":
            self.go_back()
            return

        if intent == "create_file":
            self.create_file()
            return

        if intent == "create_folder":
            self.create_folder()
            return

        if intent == "loading":
            self.speak(" is still loading, please wait")
            return

        self.speak("I did not understand the command")# ============================
# BLOCK 6 – MAIN
# ============================
if __name__ == "__main__":
    root = tk.Tk()
    app = VoiceControlledFileExplorer(root)
    root.mainloop()