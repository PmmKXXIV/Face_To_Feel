import cv2
import numpy as np
from tensorflow.keras.models import load_model
import pygame
import os
import random

class Music_Library:
    def __init__(self, library_path="music_library"):
        self.library_path = library_path
        self.current_emotion = None
        pygame.mixer.init() #music player
    
    def get_random_song(self, emotion):
        emotion_folder = os.path.join(self.library_path, emotion)
        song_list = os.listdir(emotion_folder)
        if len(song_list) > 0:
            selected_song = random.choice(song_list)
            full_path = os.path.join(emotion_folder, selected_song)
            return full_path
        else:
            return None
    
    def play_music(self, file_path, emotion):
        if emotion != self.current_emotion:
            if file_path and os.path.exists(file_path):
                song_name = os.path.basename(file_path)
                song_name = os.path.basename(file_path)
                print(f"Changing mood to {emotion}: Playing {song_name}")
                
                try:
                    pygame.mixer.music.load(file_path)
                    pygame.mixer.music.play(-1) # -1 means loop indefinitely
                    self.current_emotion = emotion # Update current emotion
                except pygame.error as e:
                    print(f"Error playing file: {e}")
            else:
                print("File path invalid or None")