import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import cv2
import dlib
import numpy as np
import Jetson.GPIO as GPIO
import time

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('using', device)

model = models.resnet18(pretrained=False)
model.fc = nn.Linear(512, 6)
model.load_state_dict(torch.load('model.pth'))
model = model.to(device)
model.eval()
print('loaded model')

GPIO.setmode(GPIO.BOARD)
buzzer_pin = 33
GPIO.setup(buzzer_pin, GPIO.OUT)
GPIO.output(buzzer_pin, GPIO.LOW)
print('setup buzzer on pin', buzzer_pin)

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')
print('loaded dlib')

cap = cv2.VideoCapture(0)
print('opened camera')

def get_eye_ratio(landmarks, eye_points):
    left = (landmarks.part(eye_points[0]).x, landmarks.part(eye_points[0]).y)
    right = (landmarks.part(eye_points[3]).x, landmarks.part(eye_points[3]).y)
    top1 = (landmarks.part(eye_points[1]).x, landmarks.part(eye_points[1]).y)
    top2 = (landmarks.part(eye_points[2]).x, landmarks.part(eye_points[2]).y)
    bottom1 = (landmarks.part(eye_points[5]).x, landmarks.part(eye_points[5]).y)
    bottom2 = (landmarks.part(eye_points[4]).x, landmarks.part(eye_points[4]).y)
    
    width = np.sqrt((right[0] - left[0])**2 + (right[1] - left[1])**2)
    height1 = np.sqrt((top1[0] - bottom1[0])**2 + (top1[1] - bottom1[1])**2)
    height2 = np.sqrt((top2[0] - bottom2[0])**2 + (top2[1] - bottom2[1])**2)
    
    height = (height1 + height2) / 2.0
    ratio = height / width
    return ratio

def get_head_direction(landmarks):
    nose_x = landmarks.part(30).x
    left_face_x = landmarks.part(1).x
    right_face_x = landmarks.part(15).x
    
    left_eye_y = landmarks.part(37).y
    right_eye_y = landmarks.part(44).y
    nose_y = landmarks.part(30).y
    chin_y = landmarks.part(8).y
    
    face_width = right_face_x - left_face_x
    nose_from_center = nose_x - (left_face_x + right_face_x) / 2
    horizontal_ratio = nose_from_center / face_width
    
    eye_level = (left_eye_y + right_eye_y) / 2
    face_height = chin_y - eye_level
    nose_from_eye_level = nose_y - eye_level
    vertical_ratio = nose_from_eye_level / face_height
    
    return horizontal_ratio, vertical_ratio

distracted_count = 0
alarm_on = False

class_names = ['straight', 'left', 'right', 'up', 'down', 'drowsy']

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    h, w, _ = frame.shape
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)
    
    if len(faces) > 0:
        face = faces[0]
        landmarks = predictor(gray, face)
        
        left_eye = get_eye_ratio(landmarks, [36, 37, 38, 39, 40, 41])
        right_eye = get_eye_ratio(landmarks, [42, 43, 44, 45, 46, 47])
        avg_ratio = (left_eye + right_eye) / 2.0
        
        h_ratio, v_ratio = get_head_direction(landmarks)
        
        x1 = face.left()
        y1 = face.top()
        x2 = face.right()
        y2 = face.bottom()
        
        face_img = frame[y1:y2, x1:x2]
        
        is_safe = True
        status = 'SAFE'
        
        if face_img.shape[0] > 0 and face_img.shape[1] > 0:
            face_img = cv2.resize(face_img, (224, 224))
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            t = transforms.ToTensor()
            face_tensor = t(face_img).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = model(face_tensor)
                pred = torch.argmax(output, dim=1).item()
            
            cnn_status = class_names[pred]
            
            if avg_ratio < 0.2:
                is_safe = False
                status = 'drowsy'
            elif pred == 5:
                is_safe = False
                status = 'drowsy'
            elif h_ratio < -0.15:
                is_safe = False
                status = 'looking left'
            elif h_ratio > 0.15:
                is_safe = False
                status = 'looking right'
            elif v_ratio < -0.1:
                is_safe = False
                status = 'looking up'
            elif v_ratio > 0.4:
                is_safe = False
                status = 'looking down'
            else:
                status = 'safe'
            
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            if not is_safe:
                distracted_count += 1
                print(status, 'count =', distracted_count)
                
                if distracted_count > 5:
                    if not alarm_on:
                        GPIO.output(buzzer_pin, GPIO.HIGH)
                        alarm_on = True
                        print('ALARM ON')
            else:
                distracted_count = 0
                if alarm_on:
                    GPIO.output(buzzer_pin, GPIO.LOW)
                    alarm_on = False
                    print('alarm off')
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    
    cv2.imshow('frame', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
GPIO.cleanup()
print('done')
