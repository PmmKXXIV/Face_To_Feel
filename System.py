import cv2
import random
import os
import numpy as np
import sys
import csv
from fer import FER
from PIL import Image, ImageDraw, ImageFont

class SongManager:
    def __init__(self, song_folder):
        self.song_folder = song_folder
        self.song_db = {}
        self.target_emotions = ['happy', 'sad', 'angry', 'neutral']
        self._load_songs()

    def _load_songs(self):
        for emotion in self.target_emotions:
            file_path = os.path.join(self.song_folder, f"{emotion}.csv")
            song_list = []
            
            if os.path.exists(file_path):
                try:
                    with open(file_path, 'r', encoding='utf-8-sig', newline='') as f:
                        reader = csv.reader(f)
                        next(reader, None) 
                        for row in reader:
                            if len(row) >= 2:
                                song_name = row[0].strip()
                                artist_name = row[1].strip()
                                song_list.append([song_name, artist_name])
                            elif len(row) == 1 and row[0].strip():
                                song_list.append([row[0].strip(), "Unknown Artist"])
                                
                    self.song_db[emotion] = song_list
                except Exception as e:
                    self.song_db[emotion] = []
            else:
                self.song_db[emotion] = []

    def get_random_song(self, emotion):
        playlist = self.song_db.get(emotion, [])
        if not playlist:
            return ["No Song Found", f"Check {emotion}.csv"]
        return random.choice(playlist)

class ValentineUI:
    def __init__(self):
        self.font_icon_path = self._find_font(["seguiemj.ttf", "arial.ttf"])
        self.font_thai_path = self._find_font(["LeelawUI.ttf", "LeelawadeeUI.ttf", "tahoma.ttf", "angsana.ttf"])
        try:
            self.font_emo_icon = ImageFont.truetype(self.font_icon_path, 30)
            self.font_music_icon = ImageFont.truetype(self.font_icon_path, 40)
            self.font_mic_icon = ImageFont.truetype(self.font_icon_path, 25)
            self.font_emo_text = ImageFont.truetype(self.font_thai_path, 30)
            self.font_song = ImageFont.truetype(self.font_thai_path, 35)
            self.font_artist = ImageFont.truetype(self.font_thai_path, 25)
        except Exception as e:
            self.font_emo_icon = ImageFont.load_default()
            self.font_song = ImageFont.load_default()
            self.font_artist = ImageFont.load_default()

    def _find_font(self, font_candidates):
        for font in font_candidates:
            try:
                ImageFont.truetype(font, 10)
                return font
            except IOError:
                continue
        return "arial.ttf"

    def draw(self, frame, box, emotion, song_info):
        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        w_img, h_img = img_pil.size

        if box is not None:
            x, y, w, h = box
            draw.rectangle([x, y, x+w, y+h], outline=(255, 105, 180), width=4)
            draw.text((x, y-40), "❤️", font=self.font_emo_icon, fill=(255, 0, 0))
            draw.text((x+35, y-45), f"Mood: {emotion.upper()}", font=self.font_emo_text, fill=(255, 105, 180))

        if song_info:
            song_name, artist_name = song_info
            overlay = Image.new('RGBA', img_pil.size, (0,0,0,0))
            draw_overlay = ImageDraw.Draw(overlay)
            draw_overlay.rectangle(
                [20, h_img - 130, w_img - 20, h_img - 20],
                fill=(255, 192, 203, 200),
                outline=(255, 105, 180),
                width=3
            )
            img_pil = Image.alpha_composite(img_pil.convert('RGBA'), overlay)
            draw = ImageDraw.Draw(img_pil)
            draw.text((50, h_img - 115), "🎵", font=self.font_music_icon, fill=(139, 0, 0))
            draw.text((100, h_img - 115), f"{song_name}", font=self.font_song, fill=(139, 0, 0))
            draw.text((55, h_img - 65), "🎤", font=self.font_mic_icon, fill=(80, 80, 80))
            draw.text((100, h_img - 65), f"{artist_name}", font=self.font_artist, fill=(80, 80, 80))

        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

class EmotionDetector:
    def __init__(self):
        self.detector = FER(mtcnn=False)
        self.target_emotions = ['happy', 'sad', 'angry', 'neutral']

    def analyze(self, frame):
        try:
            raw_data = self.detector.detect_emotions(frame)
            if not raw_data:
                return None, None
            top_face = max(raw_data, key=lambda item: item["box"][2] * item["box"][3])
            box = top_face["box"]
            all_emotions = top_face["emotions"]
            filtered = {k: all_emotions.get(k, 0) for k in self.target_emotions}
            dominant_emotion = max(filtered, key=filtered.get)
            return box, dominant_emotion
        except Exception:
            return None, None

class FaceToFeelApp:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.song_manager = SongManager("song")
        self.ui = ValentineUI()
        self.detector = EmotionDetector()
        self.current_song = None
        self.current_emotion = "neutral"
        self.last_detected = None
        self.stable_count = 0

    def _update_song_logic(self, detected_emotion):
        if detected_emotion is None:
            return
        if detected_emotion == self.last_detected:
            self.stable_count += 1
        else:
            self.stable_count = 0
            self.last_detected = detected_emotion

        if self.stable_count >= 5:
            if detected_emotion != self.current_emotion or self.current_song is None:
                self.current_emotion = detected_emotion
                self.current_song = self.song_manager.get_random_song(self.current_emotion)

    def run(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            box, emotion = self.detector.analyze(frame)
            self._update_song_logic(emotion)
            if self.current_song is None:
                self.current_song = ["Waiting for face...", "Welcome"]
            frame = self.ui.draw(frame, box, emotion if emotion else self.current_emotion, self.current_song)
            cv2.imshow('Face-to-Feel', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    if not os.path.exists("song"):
        os.makedirs("song")
    app = FaceToFeelApp()
    app.run()