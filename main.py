import cv2
from deepface import DeepFace


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ไม่สามารถเปิดกล้อง Webcam ได้")
    exit()

print("กำลังเริ่มระบบ... กด 'q' เพื่อออกจากโปรแกรม")

PINK_COLOR = (180, 105, 255)
THICKNESS = 5

ALLOWED_EMOTIONS = ['happy', 'sad', 'neutral', 'angry']

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    try:
        analyze_result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)

        if isinstance(analyze_result, dict):
            analyze_result = [analyze_result]

        for face in analyze_result:
            x = face['region']['x']
            y = face['region']['y']
            w = face['region']['w']
            h = face['region']['h']
            all_emotions_dict = face['emotion'] 
            
            filtered_emotions = {k: v for k, v in all_emotions_dict.items() if k in ALLOWED_EMOTIONS}
            
            dominant_emotion = max(filtered_emotions, key=filtered_emotions.get)
            score = filtered_emotions[dominant_emotion]

            cv2.rectangle(frame, (x, y), (x + w, y + h), PINK_COLOR, THICKNESS)

            text = f"{dominant_emotion} ({score:.1f}%)"
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                        1.0, PINK_COLOR, 3)

    except Exception as e:
        pass

    cv2.imshow('Real-time Emotion Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()