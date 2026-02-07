"""
Auto Face Capture Application (Combined)

Combines functionality from:
- auto_face_capture.py (Entry point)
- ui.py (User Interface)
- face_det.py (Face Detection Logic)
With Dark Mode enabled by default.
"""

import tkinter as tk
from tkinter import ttk
import cv2  # type: ignore
import numpy as np
from PIL import Image, ImageTk
import datetime
import time
from pathlib import Path
import threading
from typing import Tuple, List, Optional

# --- FACE DETECTION LOGIC (from face_det.py) ---

# Constants for colors (BGR format)
GREEN: Tuple[int, int, int] = (0, 255, 0)
BLUE: Tuple[int, int, int] = (255, 0, 0)

# Face detection parameters
SCALE_FACTOR: float = 1.1
MIN_NEIGHBORS: int = 5
MIN_SIZE: Tuple[int, int] = (30, 30)

class FaceDetector:
    """
    A class to handle face detection using OpenCV Haar Cascades.
    """

    def __init__(self) -> None:
        """
        Initialize the FaceDetector by loading the Haar Cascade classifier.
        """
        self.classifier = self._setup_classifier()

    def _setup_classifier(self) -> cv2.CascadeClassifier:
        """
        Initializes and returns the Haar Cascade classifier.
        """
        # Type ignored because cv2.data is dynamically populated
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        
        # Fallback if pathlib doesn't work with the cv2 path (though usually it handles strings fine)
        classifier = cv2.CascadeClassifier(str(cascade_path))
        
        if classifier.empty():
             # Fallback: try direct string concat if Path object failed somehow
            classifier = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            if classifier.empty():
                raise RuntimeError(f"Failed to load Haar Cascade from {cascade_path}")
            
        return classifier

    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detects faces in the given frame.

        Args:
            frame: The input image frame (BGR).

        Returns:
            A list of tuples (x, y, w, h) representing the bounding boxes of detected faces.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.classifier.detectMultiScale(
            gray,
            scaleFactor=SCALE_FACTOR,
            minNeighbors=MIN_NEIGHBORS,
            minSize=MIN_SIZE
        )
        # detectMultiScale returns a tuple if empty, or ndarray. Standardize to list.
        if len(faces) == 0:
            return []
        return faces

    def draw_detections(self, frame: np.ndarray, faces: List[Tuple[int, int, int, int]]) -> np.ndarray:
        """
        Draws bounding boxes and face count on the frame.

        Args:
            frame: The input image frame.
            faces: List of detected face bounding boxes.

        Returns:
            The frame with annotations.
        """
        # Draw bounding boxes
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), BLUE, 2)

        # Display the number of faces in the top right corner
        num_faces = len(faces)
        height, width, _ = frame.shape
        text = f"Faces: {num_faces}"
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1
        thickness = 2
        (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)
        
        text_x = width - text_width - 10
        text_y = text_height + 10

        cv2.putText(
            frame,
            text,
            (text_x, text_y),
            font,
            font_scale,
            GREEN,
            thickness,
            cv2.LINE_AA
        )
        return frame


# --- USER INTERFACE LOGIC ---

# Constants
WINDOW_TITLE = "Auto Face Capture Application"
AUTO_CAPTURE_FOLDER = "auto_captured_images"
MANUAL_CAPTURE_FOLDER = "captured_images"
AUTO_CAPTURE_DURATION = 5  # seconds
AUTO_CAPTURE_COOLDOWN = 5  # seconds

# Theme Colors
COLORS = {
    "light": {
        "bg": "#f0f0f0",
        "fg": "#000000",
        "frame_bg": "#ffffff",
        "btn_bg": "#e1e1e1",
        "btn_fg": "#000000",
        "status_bg": "#dcdcdc"
    },
    "dark": {
        "bg": "#1e1e1e",
        "fg": "#ffffff",
        "frame_bg": "#2d2d2d",
        "btn_bg": "#444444",
        "btn_fg": "#ffffff",
        "status_bg": "#2b2b2b"
    }
}


class FaceCaptureApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(WINDOW_TITLE)
        
        # Set window size to half the screen
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        self.root.geometry(f"{screen_width // 2}x{screen_height // 2}")

        # ensure folders exist
        Path(AUTO_CAPTURE_FOLDER).mkdir(exist_ok=True)
        Path(MANUAL_CAPTURE_FOLDER).mkdir(exist_ok=True)

        # State variables
        self.is_streaming = False
        self.auto_capture_enabled = False
        self.dark_mode = True  # Start in Dark Mode by default
        self.face_detection_start_time: Optional[float] = None
        self.last_capture_time: float = 0.0
        self.cap: Optional[cv2.VideoCapture] = None
        
        self.detector = FaceDetector()
        self.style = ttk.Style()

        # UI Setup
        self._setup_ui()
        self._apply_theme()

        # Start video loop
        self.start_stream()

    def _setup_ui(self):
        # layout configuration
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=0)

        # Video Frame
        self.video_frame = tk.Frame(self.root) # Use tk.Frame for easier background scaling
        self.video_frame.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        
        self.video_label = tk.Label(self.video_frame)
        self.video_label.pack(expand=True, fill="both")

        # Controls Frame
        self.controls_frame = tk.Frame(self.root)
        self.controls_frame.grid(row=1, column=0, sticky="ew", padx=10, pady=10)
        
        # Determine button width for uniform look
        btn_width = 18

        # We'll use tk.Button for better theme control on all platforms
        
        # Start/Pause Button (Stream control)
        self.btn_stream = tk.Button(
            self.controls_frame, 
            text="Pause Stream", 
            command=self.toggle_stream,
            width=btn_width
        )
        self.btn_stream.pack(side="left", padx=5)

        # Capture Button
        self.btn_capture = tk.Button(
            self.controls_frame, 
            text="Capture Image", 
            command=self.manual_capture,
            width=btn_width
        )
        self.btn_capture.pack(side="left", padx=5)

        # Auto Capture Toggle
        self.btn_auto = tk.Button(
            self.controls_frame, 
            text="Enable Auto Capture", 
            command=self.toggle_auto_capture,
            width=btn_width
        )
        self.btn_auto.pack(side="left", padx=5)

        # Theme Toggle
        self.btn_theme = tk.Button(
            self.controls_frame, 
            text="Light Mode", 
            command=self.toggle_theme,
            width=btn_width
        )
        self.btn_theme.pack(side="left", padx=5)
        
        # Status Bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready")
        self.status_bar = tk.Label(self.root, textvariable=self.status_var, relief="sunken", anchor="w")
        self.status_bar.grid(row=2, column=0, sticky="ew")

    def toggle_theme(self):
        self.dark_mode = not self.dark_mode
        self.btn_theme.config(text="Dark Mode" if self.dark_mode else "Light Mode")
        self._apply_theme()

    def _apply_theme(self):
        theme_key = "dark" if self.dark_mode else "light"
        colors = COLORS[theme_key]
        
        # Configure root
        self.root.configure(bg=colors["bg"])
        
        # Configure Frames
        self.video_frame.configure(bg=colors["bg"])
        self.controls_frame.configure(bg=colors["bg"])
        
        # Configure Video Label
        self.video_label.configure(bg=colors["frame_bg"])

        # Configure Buttons
        for btn in [self.btn_stream, self.btn_capture, self.btn_auto, self.btn_theme]:
            btn.configure(
                bg=colors["btn_bg"], 
                fg=colors["fg"], 
                activebackground=colors["frame_bg"],
                activeforeground=colors["fg"],
                relief="flat",
                bd=0,
                padx=10,
                pady=5
            )

        # Configure Status Bar
        self.status_bar.configure(bg=colors["status_bg"], fg=colors["fg"])

    def toggle_stream(self):
        if self.is_streaming:
            self.is_streaming = False
            self.btn_stream.config(text="Start Stream")
            self.btn_capture.config(state="disabled")
            self.status_var.set("Stream Paused")
        else:
            self.is_streaming = True
            self.btn_stream.config(text="Pause Stream")
            self.btn_capture.config(state="normal")
            self.status_var.set("Stream Started")
            self._update_video_loop()

    def start_stream(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self.status_var.set("Error: Could not open camera")
                self.btn_capture.config(state="disabled")
                self.btn_auto.config(state="disabled")
                return
        
        self.is_streaming = True
        self.btn_capture.config(state="normal")
        self._update_video_loop()

    def stop_stream(self):
        self.is_streaming = False
        if self.cap:
            self.cap.release()
            self.cap = None

    def toggle_auto_capture(self):
        self.auto_capture_enabled = not self.auto_capture_enabled
        if self.auto_capture_enabled:
            self.btn_auto.config(text="Disable Auto Capture")
            self.status_var.set("Auto Capture Enabled")
            self.face_detection_start_time = None
        else:
            self.btn_auto.config(text="Enable Auto Capture")
            self.status_var.set("Auto Capture Disabled")
            self.face_detection_start_time = None

    def manual_capture(self):
        if not self.is_streaming or self.cap is None:
            return
            
        ret, frame = self.cap.read()
        if ret:
            self._save_image(frame, is_auto=False)

    def _save_image(self, frame, is_auto: bool):
        timestamp = datetime.datetime.now().strftime("%H%M%S_%d%m%Y")
        filename = f"img_{timestamp}.png"
        folder = AUTO_CAPTURE_FOLDER if is_auto else MANUAL_CAPTURE_FOLDER
        Path(folder).mkdir(exist_ok=True)
        path = Path(folder) / filename
        
        # Save frame
        cv2.imwrite(str(path), frame)
        msg = f"Saved to {folder}/{filename}"
        self.status_var.set(msg)
        print(msg)

    def _update_video_loop(self):
        if not self.is_streaming or self.cap is None:
            return

        ret, frame = self.cap.read()
        if ret:
            # Face Detection
            faces = self.detector.detect_faces(frame)
            processed_frame = self.detector.draw_detections(frame.copy(), faces)

            # Auto Capture Logic
            if self.auto_capture_enabled:
                self._handle_auto_capture(frame, faces)

            # Display in UI
            self._display_frame(processed_frame)

        # Schedule next update
        self.root.after(10, self._update_video_loop)

    def _handle_auto_capture(self, raw_frame, faces):
        now = time.time()
        
        # Check cooldown
        if now - self.last_capture_time < AUTO_CAPTURE_COOLDOWN:
            self.face_detection_start_time = None
            return

        if len(faces) > 0:
            if self.face_detection_start_time is None:
                self.face_detection_start_time = now
            elif now - self.face_detection_start_time >= AUTO_CAPTURE_DURATION:
                self._save_image(raw_frame, is_auto=True)
                self.last_capture_time = now
                self.face_detection_start_time = None
        else:
            self.face_detection_start_time = None

    def _display_frame(self, frame):
        # Convert BGR (OpenCV) to RGB (PIL)
        cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(cv2image)
        
        # Simple resize to fit the label's current size
        label_width = self.video_label.winfo_width()
        label_height = self.video_label.winfo_height()
        
        if label_width > 1 and label_height > 1:
            img = self._resize_image_keep_aspect(img, label_width, label_height)

        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk # type: ignore
        self.video_label.configure(image=imgtk)

    def _resize_image_keep_aspect(self, image, max_width, max_height):
        # Calculate aspect ratio
        width, height = image.size
        aspect_ratio = width / height
        
        new_width = max_width
        new_height = int(new_width / aspect_ratio)
        
        if new_height > max_height:
            new_height = max_height
            new_width = int(new_height * aspect_ratio)
            
        return image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
    def on_closing(self):
        self.stop_stream()
        self.root.destroy()


# --- APP STARTUP ---

def main():
    root = tk.Tk()
    app = FaceCaptureApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()
