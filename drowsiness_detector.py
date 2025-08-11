import cv2
import numpy as np
from tensorflow.keras.models import load_model # type: ignore
import winsound

model = load_model('drowsiness_model_mobilenetv2.h5')
classes = ['Closed', 'Open', 'no_yawn', 'yawn']

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)

drowsy_frame_count = 0
BEEP_THRESHOLD = 3

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    state = "No face detected"
    predicted_class = "-"
    confidence = 0
    color = (255, 255, 0)

    for (x, y, w, h) in faces[:1]:  # only first face
        face_roi = frame[y:y+h, x:x+w]
        face_resized = cv2.resize(face_roi, (224, 224))
        face_input = face_resized.astype('float32') / 255.0
        face_input = np.expand_dims(face_input, axis=0)

        preds = model.predict(face_input, verbose=0)[0]
        predicted_class = classes[np.argmax(preds)]
        confidence = np.max(preds) * 100

        if predicted_class in ['Closed', 'yawn']:
            state = "DROWSY"
            color = (0, 0, 255)
            drowsy_frame_count += 1
            if drowsy_frame_count >= BEEP_THRESHOLD:
                winsound.Beep(1000, 500)
                drowsy_frame_count = 0
        else:
            state = "ALERT"
            color = (0, 255, 0)
            drowsy_frame_count = 0

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        break

    label = f"{state} - {predicted_class} ({confidence:.1f}%)"
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
