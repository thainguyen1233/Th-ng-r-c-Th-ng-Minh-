from flask import Flask, request, jsonify
from ultralytics import YOLO
from PIL import Image, UnidentifiedImageError
import io
import os
import logging
import threading
import time

app = Flask(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
werkzeug_logger = logging.getLogger('werkzeug')
werkzeug_logger.setLevel(logging.WARNING)
flask_logger = app.logger 
last_detection_result = {
    "detected_object": "None",
    "waste_type": "None",
    "confidence": 0.0,
    "timestamp": 0
}
result_lock = threading.Lock()

model_path = 'trash2.pt'
model = None

DEFAULT_MODEL_CONFIDENCE = 0.8

try:
    if not os.path.exists(model_path):
        flask_logger.error(f"Lỗi: File model không tìm thấy tại đường dẫn: {os.path.abspath(model_path)}")
    else:
        flask_logger.info(f"Đang tải model từ: {os.path.abspath(model_path)}...")
        model = YOLO(model_path)
        flask_logger.info(f"Model đã được tải thành công.")
except Exception as e:
    flask_logger.error(f"Lỗi nghiêm trọng khi tải model: {e}", exc_info=True)

# --- THÊM MỚI: Endpoint mới cho ESP32 ---
@app.route('/last_result', methods=['GET'])
def get_last_result():
    request_id = request.headers.get('X-Request-ID', 'esp32_poll')
    with result_lock:
        # Trả về bản sao của kết quả để tránh race condition
        response_data = last_detection_result.copy()
    
    # Log khi ESP32 gọi tới
    # flask_logger.info(f"[RequestID: {request_id}] ESP32 requested /last_result. Returning: {response_data}")
    return jsonify(response_data)
# --- KẾT THÚC THÊM MỚI ---

@app.route('/upload', methods=['POST'])
def predict_image():
    # Sử dụng các biến toàn cục đã khai báo
    global last_detection_result
    
    request_id = request.headers.get('X-Request-ID', os.urandom(6).hex())
    flask_logger.info(f"[RequestID: {request_id}] Nhận được yêu cầu POST tới /upload")

    if model is None:
        return jsonify({'error': 'Model chưa được tải trên server'}), 500
    if 'image' not in request.files:
        return jsonify({'error': 'Không có file ảnh nào được cung cấp'}), 400

    file = request.files['image']
    if not file or file.filename == '':
        return jsonify({'error': 'File không hợp lệ'}), 400
    
    # Ngưỡng tin cậy vẫn giữ nguyên logic cũ
    client_min_confidence_str = request.form.get('min_confidence', str(DEFAULT_MODEL_CONFIDENCE))
    try:
        min_confidence_for_model = float(client_min_confidence_str)
    except ValueError:
        min_confidence_for_model = DEFAULT_MODEL_CONFIDENCE

    try:
        img = Image.open(io.BytesIO(file.read())).convert('RGB')
        results = model(img, conf=min_confidence_for_model, verbose=False)

        # Tìm đối tượng có độ tin cậy cao nhất
        best_detection = None
        highest_confidence = 0.0

        if results and results[0].boxes and len(results[0].boxes) > 0:
            for box in results[0].boxes:
                try:
                    conf = float(box.conf[0])
                    if conf > highest_confidence:
                        highest_confidence = conf
                        cls_id = int(box.cls[0])
                        label = model.names.get(cls_id, f"Unknown_{cls_id}")
                        best_detection = {
                            "detected_object": label,
                            "waste_type": "inorganic" if label != "organic" else "organic", # Logic phân loại đơn giản
                            "confidence": conf,
                            "timestamp": time.time()
                        }
                except (IndexError, ValueError) as e_box:
                    flask_logger.warning(f"[RequestID: {request_id}] Lỗi xử lý box: {e_box}")
        
        # --- SỬA ĐỔI: Cập nhật biến toàn cục ---
        if best_detection:
            with result_lock:
                last_detection_result.update(best_detection)
            log_str = f"'{best_detection['detected_object']}' ({best_detection['confidence']:.2f})"
            flask_logger.info(f"[RequestID: {request_id}] Đã cập nhật kết quả mới: {log_str}")
        else:
             flask_logger.info(f"[RequestID: {request_id}] Không phát hiện đối tượng nào đạt ngưỡng.")
        serializable_results = []
        if results and results[0].boxes:
            for box in results[0].boxes:
                serializable_results.append({
                    'label': model.names.get(int(box.cls[0])),
                    'confidence': float(box.conf[0]),
                    'box': box.xyxy[0].tolist()
                })
        return jsonify({'results': serializable_results, 'request_id': request_id})

    except Exception as e:
        flask_logger.error(f"[RequestID: {request_id}] Lỗi không mong muốn: {e}", exc_info=True)
        return jsonify({'error': f'Lỗi server: {str(e)}'}), 500

if __name__ == '__main__':
    flask_logger.info("Khởi chạy Flask server...")
    app.run(host='0.0.0.0', port=5000, debug=False) 