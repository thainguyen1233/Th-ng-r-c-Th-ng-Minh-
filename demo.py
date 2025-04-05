import cv2
import requests
import threading
import numpy as np
import time
import json
import asyncio
import websockets
import os

# --- Cấu hình WebSocket Server ---
WEBSOCKET_HOST = '0.0.0.0'
WEBSOCKET_PORT = 8888
connected_clients = set()
# --- Kết thúc cấu hình WebSocket Server ---

# --- Cấu hình Client Camera ---
SERVER_YOLO_URL = 'http://192.168.100.182:5000/upload' # ĐỊA CHỈ SERVER YOLO CỦA BẠN
WEBCAM_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
SEND_INTERVAL = 0.75
REQUEST_TIMEOUT = 5
RECOGNIZED_RECYCLE_LABEL = "recycled trash"
MIN_CONFIDENCE_THRESHOLD = 0.45 # <<--- THAY ĐỔI Ở ĐÂY: Tăng ngưỡng tin cậy

BOX_COLORS = {
    "recycled trash_high_conf": (0, 255, 0),
    "recycled trash_low_conf": (0, 255, 255),
    "organic": (0, 165, 255),
    "inorganic": (255, 0, 0),
    "other_detection": (128, 128, 128)
}
TEXT_COLOR_INSIDE_BOX = (0, 0, 0)
TEXT_PADDING = 5
FONT_SCALE = 0.5
FONT_THICKNESS = 1
BOX_THICKNESS = 2
# --- Kết thúc cấu hình Client Camera ---

# --- Cấu hình Lưu Ảnh Debug ---
DEBUG_FRAME_SAVE_PATH = "debug_frames_recycle_errors"
if not os.path.exists(DEBUG_FRAME_SAVE_PATH):
    try:
        os.makedirs(DEBUG_FRAME_SAVE_PATH)
        print(f"[{time.strftime('%H:%M:%S')}] [CONFIG] Đã tạo thư mục debug: {os.path.abspath(DEBUG_FRAME_SAVE_PATH)}")
    except Exception as e:
        print(f"[{time.strftime('%H:%M:%S')}] [ERROR] Không thể tạo thư mục debug '{DEBUG_FRAME_SAVE_PATH}': {e}")
        DEBUG_FRAME_SAVE_PATH = "."

SAVE_ALL_RECYCLE_DETECTIONS_FOR_DEBUG = True
# --- Kết thúc Cấu hình Lưu Ảnh Debug ---

# --- Biến toàn cục ---
last_sent_time_yolo = 0
processing_lock = threading.Lock()
is_processing_yolo = False
current_frame_cv = None
last_detection_results_cv = []
results_lock_cv = threading.Lock()
# --- Kết thúc biến toàn cục ---

# --- Khởi tạo Webcam ---
cap = cv2.VideoCapture(WEBCAM_INDEX, cv2.CAP_DSHOW)
if not cap.isOpened():
    print(f"[{time.strftime('%H:%M:%S')}] [ERROR] Không thể mở webcam index {WEBCAM_INDEX}. Vui lòng kiểm tra lại.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"[{time.strftime('%H:%M:%S')}] [INFO] Webcam đang chạy với độ phân giải: {actual_width}x{actual_height}")
print(f"[{time.strftime('%H:%M:%S')}] [INFO] WebSocket server sẽ chạy trên ws://{WEBSOCKET_HOST}:{WEBSOCKET_PORT}")
print(f"[{time.strftime('%H:%M:%S')}] [INFO] Trên ứng dụng Android, hãy kết nối tới IP LAN của PC này, cổng {WEBSOCKET_PORT}")
# --- Kết thúc khởi tạo Webcam ---

# --- Các hàm xử lý WebSocket (GIỮ NGUYÊN NHƯ TRƯỚC) ---
async def notify_clients_async(message_json_str):
    if connected_clients:
        clients_to_notify = list(connected_clients)
        for ws_client in clients_to_notify:
            try:
                await ws_client.send(message_json_str)
            except websockets.exceptions.ConnectionClosed:
                print(f"[{time.strftime('%H:%M:%S')}] [WS] Client {ws_client.remote_address} đã đóng kết nối (trong khi gửi).")
            except Exception as e:
                print(f"[{time.strftime('%H:%M:%S')}] [WS] Lỗi khi gửi tin nhắn tới {ws_client.remote_address}: {e}")

def schedule_notify_clients(loop, message_json_str):
    if loop and loop.is_running():
        asyncio.run_coroutine_threadsafe(notify_clients_async(message_json_str), loop)
    else:
        print(f"[{time.strftime('%H:%M:%S')}] [WS_ERROR] Event loop không chạy hoặc không tồn tại để gửi tin nhắn: '{message_json_str}'")

async def ws_handler_async(websocket_client, path):
    global connected_clients
    connected_clients.add(websocket_client)
    client_ip, client_port = websocket_client.remote_address
    print(f"[{time.strftime('%H:%M:%S')}] [WS] Client mới kết nối từ {client_ip}:{client_port}. Tổng số client: {len(connected_clients)}")
    try:
        async for message_from_client in websocket_client:
            print(f"[{time.strftime('%H:%M:%S')}] [WS] Nhận được từ client {client_ip}:{client_port}: {message_from_client}")
            if message_from_client.strip().lower() == "ping_android":
                pong_message = {"event": "pong_server", "message": "Server is active and received ping!"}
                await websocket_client.send(json.dumps(pong_message))
                print(f"[{time.strftime('%H:%M:%S')}] [WS] Đã gửi pong tới {client_ip}:{client_port}")
    except websockets.exceptions.ConnectionClosed:
        print(f"[{time.strftime('%H:%M:%S')}] [WS] Client {client_ip}:{client_port} đã đóng kết nối.")
    except Exception as e:
        print(f"[{time.strftime('%H:%M:%S')}] [WS_ERROR] Lỗi trong ws_handler với client {client_ip}:{client_port}: {e}")
    finally:
        if websocket_client in connected_clients:
            connected_clients.remove(websocket_client)
        print(f"[{time.strftime('%H:%M:%S')}] [WS] Client {client_ip}:{client_port} đã ngắt kết nối. Số client còn lại: {len(connected_clients)}")

def start_websocket_server_thread(loop_to_run_on):
    asyncio.set_event_loop(loop_to_run_on)
    try:
        start_server = websockets.serve(ws_handler_async, WEBSOCKET_HOST, WEBSOCKET_PORT)
        print(f"[{time.strftime('%H:%M:%S')}] [WS] Chuẩn bị khởi chạy WebSocket server trên {WEBSOCKET_HOST}:{WEBSOCKET_PORT}...")
        server_instance = loop_to_run_on.run_until_complete(start_server)
        actual_server_address = server_instance.sockets[0].getsockname()
        print(f"[{time.strftime('%H:%M:%S')}] [WS] WebSocket server đang lắng nghe trên {actual_server_address}!")
        loop_to_run_on.run_forever()
    except OSError as e:
        print(f"[{time.strftime('%H:%M:%S')}] [WS_ERROR] LỖI KHỞI CHẠY WEBSOCKET SERVER: {e}. Cổng {WEBSOCKET_PORT} có thể đã được sử dụng.")
    except Exception as e:
        print(f"[{time.strftime('%H:%M:%S')}] [WS_ERROR] Lỗi không xác định khi khởi chạy WebSocket server: {e}")
    finally:
        print(f"[{time.strftime('%H:%M:%S')}] [WS] WebSocket server thread đã dừng.")
        if not loop_to_run_on.is_closed():
             loop_to_run_on.close()
# --- Kết thúc các hàm xử lý WebSocket ---

# --- (TÙY CHỌN) Hàm kiểm tra màu trắng ---
# def is_mostly_white(frame, threshold_percentage=0.90, white_s_max=40, white_v_min=200):
#     h, w = frame.shape[:2]
#     # Phân tích toàn bộ frame hoặc một ROI lớn
#     roi = frame 
#     # Hoặc ROI trung tâm:
#     # center_x, center_y = w // 2, h // 2
#     # roi_w, roi_h = int(w * 0.8), int(h * 0.8) # 80% frame
#     # x1 = max(0, center_x - roi_w // 2)
#     # y1 = max(0, center_y - roi_h // 2)
#     # x2 = min(w, x1 + roi_w)
#     # y2 = min(h, y1 + roi_h)
#     # roi = frame[y1:y2, x1:x2]

#     if roi.size == 0: return False

#     hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
#     lower_white = np.array([0, 0, white_v_min])      # V_MIN cao cho màu sáng
#     upper_white = np.array([180, white_s_max, 255]) # S_MAX thấp cho ít màu
    
#     mask_white = cv2.inRange(hsv_roi, lower_white, upper_white)
    
#     num_white_pixels = cv2.countNonZero(mask_white)
#     total_pixels_in_roi = roi.shape[0] * roi.shape[1]
    
#     if total_pixels_in_roi == 0: return False # Tránh chia cho 0
        
#     percentage_white = num_white_pixels / total_pixels_in_roi
    
#     if percentage_white >= threshold_percentage:
#         # print(f"[{time.strftime('%H:%M:%S')}] [COLOR_CHECK] Frame có vẻ chủ yếu là màu trắng ({percentage_white*100:.2f}%).")
#         return True
#     return False
# --- Kết thúc hàm kiểm tra màu trắng ---

# --- Hàm xử lý frame và gửi đến YOLO server ---
def process_frame_for_yolo_thread(frame_to_process, ws_event_loop_ref):
    global is_processing_yolo, last_detection_results_cv
    current_results_for_drawing = []

    # --- (TÙY CHỌN) Bỏ qua xử lý nếu frame chủ yếu là màu trắng ---
    # if is_mostly_white(frame_to_process.copy(), threshold_percentage=0.90): # Ngưỡng 90% trắng
    #     print(f"[{time.strftime('%H:%M:%S')}] [YOLO_SKIP] Bỏ qua xử lý YOLO, frame chủ yếu là màu trắng.")
    #     with results_lock_cv:
    #         last_detection_results_cv = [] # Xóa các phát hiện cũ
    #     with processing_lock:
    #         is_processing_yolo = False
    #     return
    # --- Kết thúc kiểm tra màu trắng tùy chọn ---

    try:
        is_success, img_encoded = cv2.imencode('.jpg', frame_to_process, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not is_success:
            print(f"[{time.strftime('%H:%M:%S')}] [YOLO_ERROR] Lỗi: Không thể mã hóa frame thành JPEG")
            return

        byte_im = img_encoded.tobytes()
        files = {'image': ('webcam_frame.jpg', byte_im, 'image/jpeg')}
        response = requests.post(SERVER_YOLO_URL, files=files, timeout=REQUEST_TIMEOUT)

        if response.status_code == 200:
            try:
                data = response.json()
                results_from_server = data.get('results', [])
                
                # Lọc kết quả theo MIN_CONFIDENCE_THRESHOLD ngay tại đây
                filtered_results = []
                for res_item in results_from_server:
                    confidence = res_item.get('confidence', 0.0)
                    if confidence >= MIN_CONFIDENCE_THRESHOLD: # Áp dụng ngưỡng ở đây
                        filtered_results.append(res_item)
                
                current_results_for_drawing = filtered_results # Chỉ lưu các kết quả đã lọc

                detected_labels_and_conf_in_frame = []
                sent_notification_for_this_frame = False

                for res_item in current_results_for_drawing: # Duyệt qua các kết quả đã lọc
                    label = res_item.get('label', 'N/A')
                    confidence = res_item.get('confidence', 0.0) # Đã được đảm bảo >= MIN_CONFIDENCE_THRESHOLD
                    detected_labels_and_conf_in_frame.append(f"{label} ({confidence:.2f})")

                    if label == RECOGNIZED_RECYCLE_LABEL: # Không cần kiểm tra confidence nữa vì đã lọc
                        if SAVE_ALL_RECYCLE_DETECTIONS_FOR_DEBUG:
                            timestamp_str = time.strftime("%Y%m%d_%H%M%S")
                            random_suffix = os.urandom(3).hex()
                            image_filename = f"recycled_error_{timestamp_str}_{random_suffix}_conf_{confidence:.2f}.jpg"
                            save_path = os.path.join(DEBUG_FRAME_SAVE_PATH, image_filename)
                            try:
                                cv2.imwrite(save_path, frame_to_process)
                                print(f"[{time.strftime('%H:%M:%S')}] [DEBUG_SAVE] Đã lưu ảnh '{label}' tại: {os.path.abspath(save_path)}")
                            except Exception as e_save:
                                print(f"[{time.strftime('%H:%M:%S')}] [ERROR_SAVE] Không thể lưu ảnh debug: {e_save}")

                        if not sent_notification_for_this_frame:
                            print(f"[{time.strftime('%H:%M:%S')}] [YOLO_SUCCESS_ANDROID] ĐÃ PHÁT HIỆN '{label}' ({confidence:.2f})! Gửi tới Android.")
                            message_payload = {"event": "recycle_detected", "type": label, "points": 1}
                            message_json_str = json.dumps(message_payload)
                            schedule_notify_clients(ws_event_loop_ref, message_json_str)
                            sent_notification_for_this_frame = True
                
                if current_results_for_drawing: # Kiểm tra xem có kết quả nào sau khi lọc không
                    if detected_labels_and_conf_in_frame:
                        print(f"[{time.strftime('%H:%M:%S')}] [YOLO] Nhận dạng (đã lọc): {', '.join(detected_labels_and_conf_in_frame)}")
                # else:
                    # Nếu current_results_for_drawing rỗng, không cần in gì, main loop sẽ hiển thị "No detection"
                    # print(f"[{time.strftime('%H:%M:%S')}] [YOLO] Không có đối tượng nào vượt ngưỡng {MIN_CONFIDENCE_THRESHOLD}.")

            except json.JSONDecodeError:
                print(f"[{time.strftime('%H:%M:%S')}] [YOLO_ERROR] Lỗi JSON: Server YOLO trả về không phải JSON. Status: {response.status_code}, Text: {response.text[:200]}...")
            except Exception as e_json:
                 print(f"[{time.strftime('%H:%M:%S')}] [YOLO_ERROR] Lỗi xử lý JSON response: {e_json}")
        else:
            print(f"[{time.strftime('%H:%M:%S')}] [YOLO_ERROR] Lỗi server YOLO: Code {response.status_code} - {response.text[:200]}...")
            current_results_for_drawing = [] # Đảm bảo rỗng nếu server lỗi

    except requests.exceptions.Timeout:
        print(f"[{time.strftime('%H:%M:%S')}] [YOLO_ERROR] Lỗi: Request YOLO timed out ({REQUEST_TIMEOUT}s).")
        current_results_for_drawing = []
    except requests.exceptions.RequestException as e_req:
        print(f"[{time.strftime('%H:%M:%S')}] [YOLO_ERROR] Lỗi kết nối/gửi dữ liệu YOLO: {e_req}")
        current_results_for_drawing = []
    except Exception as e:
        print(f"[{time.strftime('%H:%M:%S')}] [YOLO_ERROR] Lỗi không xác định trong process_frame_for_yolo_thread: {e}")
        current_results_for_drawing = [] # Đảm bảo rỗng nếu có lỗi không mong muốn
    finally:
        with results_lock_cv:
            last_detection_results_cv = current_results_for_drawing
        with processing_lock:
            is_processing_yolo = False
# --- Kết thúc hàm xử lý frame ---

# --- Hàm main ---
def main_camera_loop():
    global last_sent_time_yolo, current_frame_cv, is_processing_yolo

    ws_event_loop = asyncio.new_event_loop()
    websocket_server_thread = threading.Thread(
        target=start_websocket_server_thread,
        args=(ws_event_loop,),
        daemon=True
    )
    websocket_server_thread.start()
    time.sleep(1.5)

    print(f"[{time.strftime('%H:%M:%S')}] [MAIN] Bắt đầu vòng lặp chính của camera...")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print(f"[{time.strftime('%H:%M:%S')}] [MAIN_ERROR] Lỗi: Không thể đọc frame từ webcam. Kết thúc.")
                break

            current_frame_cv = frame.copy()
            display_frame = frame.copy()
            frame_h, frame_w = display_frame.shape[:2]

            current_time = time.time()
            should_process_for_yolo = False

            with processing_lock:
                 if not is_processing_yolo and (current_time - last_sent_time_yolo) >= SEND_INTERVAL:
                     should_process_for_yolo = True
                     is_processing_yolo = True
                     last_sent_time_yolo = current_time

            if should_process_for_yolo:
                yolo_thread = threading.Thread(
                    target=process_frame_for_yolo_thread,
                    args=(current_frame_cv.copy(), ws_event_loop),
                    daemon=True
                )
                yolo_thread.start()

            with results_lock_cv:
                 detections_to_draw = list(last_detection_results_cv) # Đây là các detection đã được lọc theo ngưỡng

            # <<--- THAY ĐỔI Ở ĐÂY ĐỂ HIỂN THỊ "NO DETECTION" ---
            if detections_to_draw: # Nếu có phát hiện (đã lọc) để vẽ
                for det_item in detections_to_draw:
                    try:
                        label = det_item.get('label', 'N/A')
                        conf = det_item.get('confidence', 0.0) # Đã được đảm bảo >= MIN_CONFIDENCE_THRESHOLD
                        box_coords_orig = det_item.get('box')

                        if not box_coords_orig or len(box_coords_orig) != 4:
                            continue

                        try:
                            x1_orig, y1_orig, x2_orig, y2_orig = map(float, box_coords_orig)
                        except (ValueError, TypeError) as e_coord:
                            print(f"[{time.strftime('%H:%M:%S')}] [DRAW_ERROR] Lỗi chuyển đổi tọa độ box: {e_coord}, box_data: {box_coords_orig}")
                            continue
                        
                        x1 = max(0, int(x1_orig))
                        y1 = max(0, int(y1_orig))
                        x2 = min(frame_w - 1, int(x2_orig))
                        y2 = min(frame_h - 1, int(y2_orig))

                        if x1 >= x2 or y1 >= y2:
                            continue
                        
                        color = BOX_COLORS["other_detection"]
                        # Điều chỉnh logic màu một chút dựa trên MIN_CONFIDENCE_THRESHOLD
                        # Ví dụ, "high_conf" có thể là MIN_CONFIDENCE_THRESHOLD + 0.2
                        high_conf_recycle_threshold = MIN_CONFIDENCE_THRESHOLD + 0.15 
                        if high_conf_recycle_threshold > 1.0: high_conf_recycle_threshold = MIN_CONFIDENCE_THRESHOLD # Đảm bảo không vượt quá 1

                        if label == RECOGNIZED_RECYCLE_LABEL:
                            if conf > high_conf_recycle_threshold: 
                                color = BOX_COLORS["recycled trash_high_conf"]
                            else: # Vẫn trên MIN_CONFIDENCE_THRESHOLD
                                color = BOX_COLORS["recycled trash_low_conf"]
                        elif label == "organic":
                            color = BOX_COLORS["organic"]
                        elif label == "inorganic":
                            color = BOX_COLORS["inorganic"]
                        
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, BOX_THICKNESS)
                        
                        text_label_str = f"{label}: {conf:.2f}"
                        (text_w, text_h), baseline = cv2.getTextSize(text_label_str, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS)

                        text_bg_rect_y1 = y1 - text_h - baseline - TEXT_PADDING * 2
                        text_bg_rect_y2 = y1 - baseline + TEXT_PADDING
                        text_actual_y = y1 - baseline - TEXT_PADDING

                        if text_bg_rect_y1 < 0:
                            text_bg_rect_y1 = y2 + baseline - TEXT_PADDING
                            text_bg_rect_y2 = y2 + text_h + baseline + TEXT_PADDING * 2
                            text_actual_y = y2 + text_h + baseline + TEXT_PADDING
                        
                        text_bg_rect_x1 = x1
                        text_bg_rect_x2 = x1 + text_w + TEXT_PADDING * 2
                        
                        final_text_bg_x1 = max(0, text_bg_rect_x1)
                        final_text_bg_y1 = max(0, text_bg_rect_y1)
                        final_text_bg_x2 = min(frame_w - 1, text_bg_rect_x2)
                        final_text_bg_y2 = min(frame_h - 1, text_bg_rect_y2)

                        if final_text_bg_x1 < final_text_bg_x2 and final_text_bg_y1 < final_text_bg_y2:
                            cv2.rectangle(display_frame, (final_text_bg_x1, final_text_bg_y1), (final_text_bg_x2, final_text_bg_y2), color, cv2.FILLED)
                        
                        final_text_actual_x = max(final_text_bg_x1 + TEXT_PADDING, x1 + TEXT_PADDING)
                        if text_actual_y < final_text_bg_y1 + text_h:
                            final_text_actual_y = final_text_bg_y1 + text_h + TEXT_PADDING - baseline // 2
                        elif text_actual_y > final_text_bg_y2 - TEXT_PADDING:
                             final_text_actual_y = final_text_bg_y2 - TEXT_PADDING - baseline // 2
                        else:
                            final_text_actual_y = text_actual_y
                        
                        final_text_actual_y = max(text_h, min(final_text_actual_y, frame_h - baseline - TEXT_PADDING))

                        cv2.putText(display_frame, text_label_str, (final_text_actual_x, final_text_actual_y), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, TEXT_COLOR_INSIDE_BOX, FONT_THICKNESS, cv2.LINE_AA)

                    except Exception as e_draw:
                        print(f"[{time.strftime('%H:%M:%S')}] [MAIN_ERROR] Lỗi khi vẽ detection: {e_draw}, data: {det_item}")
            else:
                # Không có phát hiện nào (sau khi đã lọc) để vẽ
                no_detection_text = "No detection"
                font_no_detection = cv2.FONT_HERSHEY_DUPLEX # Chọn font khác một chút
                font_scale_no_detection = 0.8
                font_thickness_no_detection = 1
                text_color_no_detection = (50, 50, 255) # Màu đỏ sẫm

                (text_w, text_h), _ = cv2.getTextSize(no_detection_text, font_no_detection, font_scale_no_detection, font_thickness_no_detection)
                text_x = (frame_w - text_w) // 2
                text_y = (frame_h + text_h) // 2
                
                # Thêm một background mờ cho chữ "No detection"
                bg_x1 = text_x - TEXT_PADDING
                bg_y1 = text_y - text_h - TEXT_PADDING
                bg_x2 = text_x + text_w + TEXT_PADDING
                bg_y2 = text_y + TEXT_PADDING
                
                # Tạo một lớp phủ mờ (alpha blending)
                sub_img = display_frame[bg_y1:bg_y2, bg_x1:bg_x2]
                if sub_img.size > 0 : # Kiểm tra nếu sub_img không rỗng
                    white_rect = np.ones(sub_img.shape, dtype=np.uint8) * 50 # Màu xám nhạt
                    res = cv2.addWeighted(sub_img, 0.8, white_rect, 0.2, 1.0) # Alpha blend
                    display_frame[bg_y1:bg_y2, bg_x1:bg_x2] = res

                cv2.putText(display_frame, no_detection_text, (text_x, text_y),
                            font_no_detection, font_scale_no_detection, text_color_no_detection, font_thickness_no_detection, cv2.LINE_AA)
            # --- KẾT THÚC THAY ĐỔI ---

            cv2.imshow("Smart Camera (PC) - Nhan Q de thoat", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print(f"[{time.strftime('%H:%M:%S')}] [MAIN] Đã nhấn Q. Bắt đầu quá trình thoát...")
                break
            elif key == ord('p'):
                print(f"[{time.strftime('%H:%M:%S')}] [MAIN] Gửi PING tới client...")
                ping_payload = {"event": "manual_ping", "message": "Hello from PC!"}
                schedule_notify_clients(ws_event_loop, json.dumps(ping_payload))

    except KeyboardInterrupt:
        print(f"[{time.strftime('%H:%M:%S')}] [MAIN] Ngắt bởi người dùng (Ctrl+C) trong vòng lặp camera.")
    finally:
        print(f"[{time.strftime('%H:%M:%S')}] [MAIN] Đang dọn dẹp và thoát khỏi vòng lặp camera...")
        if ws_event_loop.is_running():
            print(f"[{time.strftime('%H:%M:%S')}] [MAIN] Yêu cầu dừng WebSocket event loop...")
            ws_event_loop.call_soon_threadsafe(ws_event_loop.stop)
        
        if websocket_server_thread.is_alive():
             print(f"[{time.strftime('%H:%M:%S')}] [MAIN] Đợi luồng WebSocket server kết thúc (tối đa 5s)...")
             websocket_server_thread.join(timeout=5)
             if websocket_server_thread.is_alive():
                  print(f"[{time.strftime('%H:%M:%S')}] [MAIN_WARN] Luồng WebSocket server chưa dừng sau timeout.")
        else:
            print(f"[{time.strftime('%H:%M:%S')}] [MAIN] Luồng WebSocket server đã kết thúc.")

        if cap.isOpened():
            cap.release()
        cv2.destroyAllWindows()
        print(f"[{time.strftime('%H:%M:%S')}] [MAIN] Đã đóng webcam và tất cả cửa sổ OpenCV.")

if __name__ == "__main__":
    print(f"[{time.strftime('%H:%M:%S')}] [GLOBAL] Bắt đầu chương trình Camera Client.")
    try:
        main_camera_loop()
    except Exception as e_global:
        print(f"[{time.strftime('%H:%M:%S')}] [GLOBAL_ERROR] Lỗi toàn cục không mong muốn: {e_global}")
    finally:
        print(f"[{time.strftime('%H:%M:%S')}] [GLOBAL] Kết thúc chương trình Camera Client.")