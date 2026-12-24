# desktop window using tkinter, same style like original project screens
# brown window, upload button, detect emotion button, song dropdown, play button
# if trained model is not found, yellow demo mode banner will show on top

import threading
import time
import tkinter as tk
from collections import Counter, deque
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .config import DEFAULT_SONGS_CSV, DEFAULT_SONGS_DIR, EMOTIONS, find_model_file
from .emotion_model import DemoEmotionClassifier, KerasEmotionClassifier
from .face_detection import HaarFaceDetector, load_grayscale_image
from .player import play_song
from .preprocessing import largest_face, preprocess_face
from .recommender import recommend_for_emotion


class EmotionMusicApp:
    def __init__(self, root, model_path=None, force_demo=False):
        self.root = root
        self.filename = None
        self.gray_image = None
        self.faces = []
        self.current_songs = []
        self.detected_emotion = None

        # live mood (webcam) things
        self.live_running = False
        self.live_thread = None
        self.live_stop = threading.Event()
        self.live_emotion = None        # stable mood, songs change only when this changes
        self.recent_predictions = deque(maxlen=5)

        # try to load trained model, if anything fails go to demo mode
        found_model = None if force_demo else (model_path or find_model_file())
        self.classifier = None
        self.demo = DemoEmotionClassifier()
        self.is_demo = True
        if found_model is not None:
            try:
                self.classifier = KerasEmotionClassifier(found_model)
                self.is_demo = False
            except Exception as exc:
                messagebox.showwarning("Model could not be loaded",
                                       f"{exc}\n\nStarting in DEMO MODE instead.")

        root.title("EMOTION BASED MUSIC RECOMMENDATION SYSTEM")
        root.geometry("1000x640")
        root.config(bg="brown")

        title_font = ("times", 20, "bold")
        font1 = ("times", 14, "bold")

        title = tk.Label(root, text="EMOTION BASED MUSIC RECOMMENDATION SYSTEM",
                         bg="brown", fg="white", font=title_font)
        title.place(x=5, y=5)

        if self.is_demo:
            banner = tk.Label(root,
                              text="DEMO MODE: no trained model found in models/ - "
                                   "pick the emotion manually below",
                              bg="yellow", fg="black", font=("times", 12, "bold"))
            banner.place(x=5, y=55)

        self.upload_button = tk.Button(root, text="Upload Image With Face",
                                       command=self.upload_image, font=font1)
        self.upload_button.place(x=50, y=100)

        self.path_label = tk.Label(root, bg="brown", fg="white", font=font1)
        self.path_label.place(x=320, y=100)

        self.preprocess_button = tk.Button(
            root, text="Preprocess & Detect Face in Image",
            command=self.preprocess_and_detect_face, font=font1)
        self.preprocess_button.place(x=50, y=150)

        self.emotion_button = tk.Button(root, text="Detect Emotion",
                                        command=self.detect_emotion, font=font1)
        self.emotion_button.place(x=50, y=200)

        # in demo mode user selects emotion from this dropdown
        if self.is_demo:
            tk.Label(root, text="Demo emotion:", bg="brown", fg="white",
                     font=font1).place(x=250, y=200)
            self.demo_emotion = ttk.Combobox(root, values=list(EMOTIONS),
                                             state="readonly", font=font1, width=12)
            self.demo_emotion.place(x=410, y=200)
            self.demo_emotion.current(3)   # happy by default

        tk.Label(root, text="Predicted Song", bg="brown", fg="white",
                 font=font1).place(x=560, y=200)
        self.song_list = ttk.Combobox(root, values=["Song List"], font=font1, width=38)
        self.song_list.place(x=720, y=200)
        self.song_list.current(0)

        self.play_button = tk.Button(root, text="Play Song",
                                     command=self.play_selected_song, font=font1)
        self.play_button.place(x=50, y=250)

        self.live_button = tk.Button(root, text="Start Live Mood",
                                     command=self.toggle_live_mood, font=font1)
        self.live_button.place(x=250, y=250)

        self.mood_label = tk.Label(root, text="Live mood: -", bg="brown",
                                   fg="white", font=font1)
        self.mood_label.place(x=470, y=255)

        # if user closes window while live mood is on, stop camera properly
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        # text box at bottom to show messages
        self.text = tk.Text(root, height=12, width=120, font=("times", 12, "bold"))
        self.text.place(x=10, y=310)
        self.log("Steps: 1) Upload Image With Face  2) Preprocess & Detect Face  "
                 "3) Detect Emotion  4) Pick a song  5) Play Song")
        if self.is_demo:
            self.log("DEMO MODE: train a model (python train.py ...) and place it "
                     "in models/ for real emotion prediction.")

    def log(self, message):
        self.text.insert(tk.END, message + "\n")
        self.text.see(tk.END)

    def upload_image(self):
        filename = filedialog.askopenfilename(
            initialdir=str(Path.cwd() / "images"),
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")])
        if not filename:
            return
        self.filename = filename
        self.path_label.config(text=filename)
        self.gray_image = None
        self.faces = []
        self.log(f"Uploaded image: {filename}")

    def preprocess_and_detect_face(self):
        if not self.filename:
            messagebox.showinfo("No image", "Please upload an image first.")
            return
        try:
            self.gray_image = load_grayscale_image(self.filename)
            detector = HaarFaceDetector()
            self.faces = detector.detect(self.gray_image)
        except Exception as exc:
            messagebox.showerror("Face detection failed", str(exc))
            return

        self.text.delete("1.0", tk.END)
        self.log(f"Total number of faces detected : {len(self.faces)}")
        if not self.faces:
            self.log("No face found. Try a clear, front-facing photo.")

    def detect_emotion(self):
        if self.is_demo:
            prediction = self.demo.predict_manual(self.demo_emotion.get())
            self.show_prediction(prediction.label, None, demo=True)
            return

        if self.gray_image is None or not self.faces:
            messagebox.showinfo(
                "Emotion Prediction Screen",
                "No face detected in uploaded image. Upload an image and "
                "click 'Preprocess & Detect Face in Image' first.")
            return

        # crop biggest face, make 48x48, predict
        face = largest_face(self.faces)
        batch = preprocess_face(self.gray_image, face)
        prediction = self.classifier.predict(batch)
        self.show_prediction(prediction.label, prediction.confidence, demo=False)

    def show_prediction(self, label, confidence, demo):
        self.detected_emotion = label
        if demo:
            message = f"Demo emotion selected: {label} (not a model prediction)"
        else:
            message = f"Emotion Detected As : {label} ({confidence:.1%} confidence)"
        messagebox.showinfo("Emotion Prediction Screen", message)
        self.log(message)
        self.update_songs(label)

    def update_songs(self, label):
        # get songs for this emotion and fill dropdown
        self.detected_emotion = label
        self.current_songs = recommend_for_emotion(
            label, songs_csv=DEFAULT_SONGS_CSV, songs_dir=DEFAULT_SONGS_DIR)
        display = []
        for song in self.current_songs:
            if song.artist != "Local file":
                display.append(f"{song.title} - {song.artist}")
            else:
                display.append(song.title)
        self.song_list.configure(values=display or ["No songs found for this emotion"])
        self.song_list.current(0)
        self.log(f"{len(self.current_songs)} song(s) recommended for '{label}'. "
                 "Pick one and press Play Song.")

    # ---------- live mood detection using webcam ----------

    def toggle_live_mood(self):
        if self.live_running:
            self.stop_live_mood()
        else:
            self.start_live_mood()

    def start_live_mood(self):
        if self.live_thread is not None and self.live_thread.is_alive():
            return   # camera is still closing, wait a second and try again
        if self.is_demo or self.classifier is None:
            messagebox.showinfo(
                "Live Mood",
                "Live mood needs the trained model. Right now app is in "
                "DEMO MODE, so first train the model and keep it in models/ "
                "folder, then try again.")
            return
        try:
            import cv2
        except ImportError:
            messagebox.showerror(
                "Live Mood",
                "OpenCV is not installed, so webcam cannot open. "
                "Install requirements.txt first.")
            return
        try:
            detector = HaarFaceDetector()
        except Exception as exc:
            messagebox.showerror("Live Mood", str(exc))
            return

        self.live_stop.clear()
        self.live_emotion = None
        self.recent_predictions.clear()
        self.live_running = True
        self.live_button.config(text="Stop Live Mood")
        self.mood_label.config(text="Live mood: starting camera...")
        self.log("Live mood started. Look at camera, songs will change when "
                 "your mood changes. Press q on camera window or Stop Live "
                 "Mood button to stop. Music will not play automatically, "
                 "press Play Song yourself.")

        # camera work in separate thread, otherwise main window will freeze
        self.live_thread = threading.Thread(
            target=self.live_mood_loop, args=(cv2, detector), daemon=True)
        self.live_thread.start()

    def stop_live_mood(self):
        self.live_stop.set()
        self.live_running = False
        self.live_button.config(text="Start Live Mood")
        self.mood_label.config(text="Live mood: -")

    def live_mood_loop(self, cv2, detector):
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            self.root.after(0, self.live_failed,
                            "Could not open webcam. Check camera is connected "
                            "and not used by another app, then try again.")
            camera.release()
            return

        last_predict_time = 0
        mood_text = "Looking for face..."
        try:
            while not self.live_stop.is_set():
                ok, frame = camera.read()
                if not ok:
                    break

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = detector.detect(gray)
                face = largest_face(faces) if faces else None

                if face is not None:
                    x, y, w, h = face
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)

                    # predict only 2 times per second, every frame is heavy for CPU
                    now = time.time()
                    if now - last_predict_time >= 0.5:
                        last_predict_time = now
                        batch = preprocess_face(gray, face)
                        prediction = self.classifier.predict(batch)
                        self.recent_predictions.append(
                            (prediction.label, prediction.confidence))

                        # smooth result: take most common mood from last 5 predictions
                        labels = [item[0] for item in self.recent_predictions]
                        stable_label = Counter(labels).most_common(1)[0][0]
                        confs = [c for lab, c in self.recent_predictions
                                 if lab == stable_label]
                        confidence = sum(confs) / len(confs)
                        mood_text = f"Mood: {stable_label} ({confidence:.0%})"

                        # update songs only when stable mood actually changes
                        if stable_label != self.live_emotion:
                            self.live_emotion = stable_label
                            self.root.after(0, self.live_mood_changed,
                                            stable_label, confidence)
                        else:
                            self.root.after(0, self.mood_label.config,
                                            {"text": f"Live mood: {stable_label} "
                                                     f"({confidence:.0%})"})
                else:
                    mood_text = "No face found"

                cv2.putText(frame, mood_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 0), 2)
                cv2.putText(frame, "Press q to stop", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow("Live Mood Detection", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                # if user closed camera window with X button, stop also
                try:
                    if cv2.getWindowProperty("Live Mood Detection",
                                             cv2.WND_PROP_VISIBLE) < 1:
                        break
                except Exception:
                    break
        except Exception as exc:
            self.root.after(0, self.live_failed, f"Live mood stopped: {exc}")
        finally:
            camera.release()
            try:
                cv2.destroyWindow("Live Mood Detection")
            except Exception:
                pass
            self.live_running = False
            try:
                self.root.after(0, self.live_stopped)
            except Exception:
                pass   # main window already closed

    def live_mood_changed(self, label, confidence):
        self.mood_label.config(text=f"Live mood: {label} ({confidence:.0%})")
        self.log(f"Live mood detected: {label} ({confidence:.1%} confidence)")
        self.update_songs(label)

    def live_failed(self, message):
        self.stop_live_mood()
        messagebox.showerror("Live Mood", message)
        self.log(message)

    def live_stopped(self):
        self.live_running = False
        self.live_button.config(text="Start Live Mood")
        self.mood_label.config(text="Live mood: -")
        self.log("Live mood stopped.")

    def on_close(self):
        # stop camera first, then close window
        self.live_stop.set()
        if self.live_thread is not None and self.live_thread.is_alive():
            self.live_thread.join(timeout=2)
        self.root.destroy()


    def play_selected_song(self):
        index = self.song_list.current()
        if index < 0 or index >= len(self.current_songs):
            messagebox.showinfo("No song", "Detect an emotion and select a song first.")
            return
        song = self.current_songs[index]

        def play():
            try:
                status = play_song(song)
                self.root.after(0, self.log, status)
            except Exception as exc:
                self.root.after(0, lambda: messagebox.showerror("Playback failed", str(exc)))

        # play in separate thread, otherwise window will freeze till song ends
        threading.Thread(target=play, daemon=True).start()


def main(model_path=None, force_demo=False, auto_live=False):
    root = tk.Tk()
    app = EmotionMusicApp(root, model_path=model_path, force_demo=force_demo)
    if auto_live:
        # small delay so window opens first, then camera starts
        root.after(500, app.start_live_mood)
    root.mainloop()
