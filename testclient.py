import cv2
import requests
import time

SERVER_URL ='http://172.16.127.205:5000/upload'  

def capture_and_send(frame):
    _, img_encoded = cv2.imencode('.jpg', frame)
    files = {'file': ('webcam.jpg', img_encoded.tobytes(), 'image/jpeg')}  
    try:
        response = requests.post(SERVER_URL, files=files)
        return response.json()
    except Exception as e:
        print(f"Error sending request: {e}")
        return None

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Can't receive frame. Exiting ...")
        break
    
    result = capture_and_send(frame)
    if result:
        print("Server prediction:", result)
    
    cv2.imshow('Webcam', frame)
    
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
