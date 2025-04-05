from flask import Flask, request, jsonify
from ultralytics import YOLO
from PIL import Image, UnidentifiedImageError # Đảm bảo UnidentifiedImageError được import
import io
import os
import logging

app = Flask(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

flask_logger = app.logger
flask_logger.setLevel(logging.INFO)
werkzeug_logger = logging.getLogger('werkzeug')
werkzeug_logger.setLevel(logging.WARNING)

model_path = 'trash.pt'  # ĐẢM BẢO ĐƯỜNG DẪN NÀY ĐÚNG
model = None
DEFAULT_MODEL_CONFIDENCE = 0.25 # Ngưỡng tin cậy mặc định nếu client không gửi

try:
    if not os.path.exists(model_path):
        flask_logger.error(f"Lỗi: File model không tìm thấy tại đường dẫn: {os.path.abspath(model_path)}")
    else:
        flask_logger.info(f"Đang tải model từ: {os.path.abspath(model_path)}...")
        model = YOLO(model_path)
        flask_logger.info(f"Model đã được tải thành công.")
except Exception as e:
    flask_logger.error(f"Lỗi nghiêm trọng khi tải model: {e}", exc_info=True)


@app.route('/upload', methods=['POST'])
def predict_image():
    request_id = request.headers.get('X-Request-ID', os.urandom(6).hex())
    flask_logger.info(f"[RequestID: {request_id}] Nhận được yêu cầu POST tới /upload")

    if model is None:
        flask_logger.error(f"[RequestID: {request_id}] Model chưa được tải, không thể xử lý yêu cầu.")
        return jsonify({'error': 'Model chưa được tải trên server', 'request_id': request_id}), 500

    if 'image' not in request.files:
        flask_logger.warning(f"[RequestID: {request_id}] Yêu cầu không có phần file 'image'.")
        return jsonify({'error': 'Không có file ảnh nào được cung cấp', 'request_id': request_id}), 400

    file = request.files['image']
    if not file or file.filename == '':
        flask_logger.warning(f"[RequestID: {request_id}] Yêu cầu với file không hợp lệ hoặc tên file trống.")
        return jsonify({'error': 'File không hợp lệ hoặc không có file nào được chọn', 'request_id': request_id}), 400

    # --- SỬA ĐỔI: Nhận và xử lý ngưỡng tin cậy từ client ---
    client_min_confidence_str = request.form.get('min_confidence')
    if client_min_confidence_str is None:
        client_min_confidence_str = request.args.get('min_confidence')

    min_confidence_for_model = DEFAULT_MODEL_CONFIDENCE
    if client_min_confidence_str:
        try:
            parsed_conf = float(client_min_confidence_str)
            if 0.0 <= parsed_conf <= 1.0:
                min_confidence_for_model = parsed_conf
                flask_logger.info(f"[RequestID: {request_id}] Sử dụng min_confidence từ client: {min_confidence_for_model}")
            else:
                flask_logger.warning(f"[RequestID: {request_id}] Giá trị min_confidence '{client_min_confidence_str}' từ client không hợp lệ (ngoài khoảng [0,1]). Sử dụng mặc định: {DEFAULT_MODEL_CONFIDENCE}")
        except ValueError:
            flask_logger.warning(f"[RequestID: {request_id}] Giá trị min_confidence '{client_min_confidence_str}' từ client không phải số. Sử dụng mặc định: {DEFAULT_MODEL_CONFIDENCE}")
    else:
        flask_logger.info(f"[RequestID: {request_id}] Client không gửi min_confidence. Sử dụng mặc định của server: {DEFAULT_MODEL_CONFIDENCE}")
    # --- KẾT THÚC SỬA ĐỔI ---

    flask_logger.info(f"[RequestID: {request_id}] Đã nhận file: {file.filename}, content_type: {file.content_type}. Sử dụng conf: {min_confidence_for_model:.2f}")

    try:
        img_bytes = file.read()
        if not img_bytes:
             flask_logger.warning(f"[RequestID: {request_id}] Dữ liệu ảnh nhận được trống.")
             return jsonify({'error': 'Dữ liệu ảnh nhận được trống', 'request_id': request_id}), 400

        img = Image.open(io.BytesIO(img_bytes))
        if img.mode != 'RGB':
            flask_logger.info(f"[RequestID: {request_id}] Chuyển đổi ảnh từ mode {img.mode} sang RGB.")
            img = img.convert('RGB')

        flask_logger.info(f"[RequestID: {request_id}] Đang xử lý ảnh kích thước: {img.size}")
        # --- SỬA ĐỔI: Truyền min_confidence_for_model vào model ---
        results = model(img, conf=min_confidence_for_model, verbose=False)
        # --- KẾT THÚC SỬA ĐỔI ---

        serializable_results = []
        detected_object_labels_for_log = [] # List để lưu tên đối tượng cho log

        # --- SỬA ĐỔI: Logic xử lý results và logging chi tiết hơn ---
        if results and results[0].boxes and len(results[0].boxes) > 0:
            # results[0].boxes đã được lọc bởi ngưỡng `conf` truyền vào model
            result_boxes = results[0].boxes

            flask_logger.info(f"[RequestID: {request_id}] Model trả về {len(result_boxes)} bounding box(es) tiềm năng (sau khi lọc với conf={min_confidence_for_model:.2f}).")

            for i, box in enumerate(result_boxes):
                if not (hasattr(box, 'xyxy') and box.xyxy is not None and len(box.xyxy) > 0 and
                        hasattr(box, 'conf') and box.conf is not None and len(box.conf) > 0 and
                        hasattr(box, 'cls') and box.cls is not None and len(box.cls) > 0):
                    flask_logger.warning(f"[RequestID: {request_id}] Bỏ qua box thứ {i+1} do thiếu dữ liệu: xyxy, conf, hoặc cls.")
                    continue

                try:
                    xyxy = box.xyxy[0].tolist()
                    actual_conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    label = model.names.get(cls_id, f"UnknownClass_{cls_id}")

                    # Log debug cho từng đối tượng (nếu level log là DEBUG)
                    # flask_logger.debug(f"[RequestID: {request_id}] Phát hiện đối tượng: label='{label}', confidence={actual_conf:.4f}, box={xyxy}")

                    serializable_results.append({
                        'label': label,
                        'confidence': actual_conf,
                        'box': xyxy
                    })
                    detected_object_labels_for_log.append(f"{label} ({actual_conf:.2f})")

                except IndexError:
                    flask_logger.warning(f"[RequestID: {request_id}] Bỏ qua box thứ {i+1} do lỗi IndexError khi truy cập xyxy, conf, hoặc cls.")
                except Exception as e_box:
                    flask_logger.warning(f"[RequestID: {request_id}] Lỗi khi xử lý box thứ {i+1}: {e_box}", exc_info=True)
        
        # Block else này được thực thi nếu model không tìm thấy box nào với ngưỡng đã cho
        else: 
            flask_logger.info(f"[RequestID: {request_id}] Model không phát hiện đối tượng nào trong ảnh (với conf >= {min_confidence_for_model:.2f}).")

        # Log cuối cùng trước khi trả về, dựa trên serializable_results
        if not serializable_results: # Nếu không có gì trong list kết quả cuối cùng
            flask_logger.info(f"[RequestID: {request_id}] FINAL RESPONSE: No detections (threshold: {min_confidence_for_model:.2f}). Sending empty list.")
        else:
            log_detected_objects_str = ", ".join(detected_object_labels_for_log)
            flask_logger.info(f"[RequestID: {request_id}] FINAL RESPONSE: Returning {len(serializable_results)} detection(s) (threshold: {min_confidence_for_model:.2f}). Objects: [{log_detected_objects_str}]")
        # --- KẾT THÚC SỬA ĐỔI ---

        return jsonify({'results': serializable_results, 'request_id': request_id})

    except UnidentifiedImageError:
        flask_logger.warning(f"[RequestID: {request_id}] Không thể xác định định dạng file ảnh: {file.filename}", exc_info=True)
        return jsonify({'error': 'File cung cấp không phải là ảnh hợp lệ hoặc định dạng không được hỗ trợ', 'request_id': request_id}), 400
    except Exception as e:
        flask_logger.error(f"[RequestID: {request_id}] Lỗi không mong muốn khi xử lý ảnh: {e}", exc_info=True)
        return jsonify({'error': f'Lỗi server khi xử lý ảnh: {str(e)}', 'request_id': request_id}), 500


if __name__ == '__main__':
    flask_logger.info("Khởi chạy Flask server...")
    app.run(host='0.0.0.0', port=5000, debug=False)
    flask_logger.info("Flask server đã dừng.")