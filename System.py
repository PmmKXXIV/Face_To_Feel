import cv2
import os
import numpy as np
import random
from PIL import Image, ImageDraw, ImageFont
from tensorflow.keras.models import load_model

MODEL_PATH = "model.h5"           
FONT_PATH = "font.ttf"          
MUSIC_DIR = "Music_Library"       
SECONDARY_MONITOR_X = 1920

class Music_Library:
    def __init__(self, library_path="Music_Library"):
        self.library_path = library_path
        self.current_emotion = None
    
    def get_random_filename(self, emotion):
        emotion_folder = os.path.join(self.library_path, emotion)
        if not os.path.exists(emotion_folder):
            return None

        song_list = [f for f in os.listdir(emotion_folder) if not f.startswith('.')]
        
        if len(song_list) > 0:
            return random.choice(song_list)
        else:
            return None
    
    def update_mood(self, emotion):
        if emotion != self.current_emotion:
            self.current_emotion = emotion
            filename = self.get_random_filename(emotion)
            
            if filename:
                base_name = os.path.splitext(filename)[0] 
                parts = base_name.split(',')
                if len(parts) >= 2:
                    title = parts[0].strip()  
                    artist = parts[1].strip() 
                else:
                    title = base_name
                    artist = "Unknown Artist"
                self.current_track_info = {"title": title, "artist": artist}
                print(f"Displaying: {title} - {artist} ({emotion})")
            else:
                self.current_track_info = {"title": "No Songs", "artist": "In Folder"}

class Emotion_Detector:
    def __init__(self, model_path="model.h5", haarcascade_path="haarcascade_frontalface_default.xml"):
        self.model = load_model(model_path)
        self.face_cascade = cv2.CascadeClassifier(haarcascade_path)
        self.emotion_labels = ['Angry','Happy','Sad','Neutral']
    
    def detect_emotion(self, frame):
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            roi_gray = gray_frame[y:y+h, x:x+w]
            roi_gray = cv2.resize(roi_gray, (48, 48))
            roi_gray = roi_gray.astype("float") / 255.0
            roi_gray = np.expand_dims(roi_gray, axis=0)
            roi_gray = np.expand_dims(roi_gray, axis=-1)
            predictions = self.model.predict(roi_gray)
            max_index = int(np.argmax(predictions))
            emotion = self.emotion_labels[max_index]
            return emotion
        
        return None
    
def draw_ui(frame, track_info, emotion):
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    width, height = img_pil.size

    overlay = Image.new('RGBA', img_pil.size, (0,0,0,0))
    draw_overlay = ImageDraw.Draw(overlay)
    draw_overlay.rectangle([(0, height - 180), (width, height)], fill=(0, 0, 0, 200))
    img_pil = Image.alpha_composite(img_pil.convert('RGBA'), overlay)
    draw = ImageDraw.Draw(img_pil)

    try:
        title_font = ImageFont.truetype(FONT_PATH, 80)
        artist_font = ImageFont.truetype(FONT_PATH, 40)
        mood_font = ImageFont.truetype(FONT_PATH, 30)
    except:
        title_font = ImageFont.load_default()
        artist_font = ImageFont.load_default()
        mood_font = ImageFont.load_default()

    title = track_info['title']
    artist = track_info['artist']
    mood_text = f"Feeling: {emotion.upper()}" if emotion else "Feeling: ..."

    draw.text((50, height - 150), title, font=title_font, fill=(255, 255, 255, 255)) # สีขาว
    draw.text((50, height - 60), artist, font=artist_font, fill=(255, 215, 0, 255))  # สีทอง
    draw.text((width - 300, height - 50), mood_text, font=mood_font, fill=(200, 200, 200, 255)) # สีเทา

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

class System:
    def __init__(self):
        self.emotion_detector = Emotion_Detector()
        self.music_library = Music_Library()
        self.cap = cv2.VideoCapture(0)
    
    def run(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            emotion = self.emotion_detector.detect_emotion(frame)

            if emotion:
                self.music_library.update_mood(emotion)
            
            cv2.imshow('Emotion Detection', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self.cap.release()
        cv2.destroyAllWindows()