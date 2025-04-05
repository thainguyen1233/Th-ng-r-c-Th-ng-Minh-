from flask import Flask, request, jsonify, send_file
from ultralytics import YOLO
from PIL import Image
import io
import cv2
import numpy as np
import base64

app = Flask(__name__)
model = YOLO("that_vong_ban_than.pt")

@app.route('/upload', methods=['POST'])
def upload():
    if 'image' not in request.files:
        return jsonify({'error': 'Không có ảnh'}), 400

    file = request.files['image']
    img = Image.open(file.stream).convert('RGB')
    img_np = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    results = model(img_np)
    annotated = results[0].plot()

    # Trích xuất tên lớp
    labels = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        labels.append(label)

    # Chuyển ảnh annotated sang base64
    _, buffer = cv2.imencode('.jpg', annotated)
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    return jsonify({
        'labels': labels,
        'image': img_base64
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
