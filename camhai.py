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
SERVER_YOLO_URL = 'http://192.168.212.253:5000/upload'
WEBCAM_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
SEND_INTERVAL = 0.75
REQUEST_TIMEOUT = 5
RECOGNIZED_RECYCLE_LABEL = "recycled trash"
MIN_CONFIDENCE_THRESHOLD = 0.86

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

# --- Các hàm xử lý WebSocket ---
async def notify_clients_async(message_json_str):
    if connected_clients:
        clients_to_notify = list(connected_clients)
        for ws_client in clients_to_notify:
            try:
                await ws_client.send(message_json_str)
            except websockets.exceptions.ConnectionClosed:
                print(f"[{time.strftime('%H:%M:%S')}] [WS] Client {ws_client.remote_address} đã đóng kết nối (trong khi gửi). Sẽ được xóa sau.")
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

# --- Hàm xử lý frame và gửi đến YOLO server ---
def process_frame_for_yolo_thread(frame_to_process, ws_event_loop_ref):
    global is_processing_yolo, last_detection_results_cv

    current_results_for_drawing = []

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
                current_results_for_drawing = results_from_server

                detected_labels_and_conf_in_frame = []
                sent_notification_for_this_frame = False

                for res_item in results_from_server:
                    label = res_item.get('label', 'N/A')
                    confidence = res_item.get('confidence', 0.0)
                    detected_labels_and_conf_in_frame.append(f"{label} ({confidence:.2f})")

                    if not sent_notification_for_this_frame and \
                       label == RECOGNIZED_RECYCLE_LABEL and \
                       confidence > MIN_CONFIDENCE_THRESHOLD:

                        print(f"[{time.strftime('%H:%M:%S')}] [YOLO_SUCCESS_ANDROID] ĐÃ PHÁT HIỆN '{label}' ({confidence:.2f})! Gửi tới Android.")
                        message_payload = {
                            "event": "recycle_detected",
                            "type": label,
                            "points": 1
                        }
                        message_json_str = json.dumps(message_payload)
                        schedule_notify_clients(ws_event_loop_ref, message_json_str)
                        sent_notification_for_this_frame = True

                if detected_labels_and_conf_in_frame:
                    print(f"[{time.strftime('%H:%M:%S')}] [YOLO] Nhận dạng trong frame: {', '.join(detected_labels_and_conf_in_frame)}")
                else:
                    pass

            except json.JSONDecodeError:
                print(f"[{time.strftime('%H:%M:%S')}] [YOLO_ERROR] Lỗi JSON: Server YOLO trả về không phải JSON. Status: {response.status_code}, Text: {response.text[:200]}...")
            except Exception as e_json:
                 print(f"[{time.strftime('%H:%M:%S')}] [YOLO_ERROR] Lỗi xử lý JSON response: {e_json}")
        else:
            print(f"[{time.strftime('%H:%M:%S')}] [YOLO_ERROR] Lỗi server YOLO: Code {response.status_code} - {response.text[:200]}...")

    except requests.exceptions.Timeout:
        print(f"[{time.strftime('%H:%M:%S')}] [YOLO_ERROR] Lỗi: Request YOLO timed out ({REQUEST_TIMEOUT}s).")
    except requests.exceptions.RequestException as e_req:
        print(f"[{time.strftime('%H:%M:%S')}] [YOLO_ERROR] Lỗi kết nối/gửi dữ liệu YOLO: {e_req}")
    except Exception as e:
        print(f"[{time.strftime('%H:%M:%S')}] [YOLO_ERROR] Lỗi không xác định trong process_frame_for_yolo_thread: {e}")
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
                 detections_to_draw = list(last_detection_results_cv)

            if detections_to_draw:
                for det_item in detections_to_draw:
                    try:
                        label = det_item.get('label', 'N/A')
                        conf = det_item.get('confidence', 0.0)
                        box_coords_orig = det_item.get('box')

                        if box_coords_orig and len(box_coords_orig) == 4:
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
                            if label == RECOGNIZED_RECYCLE_LABEL:
                                if conf > MIN_CONFIDENCE_THRESHOLD:
                                    color = BOX_COLORS["recycled trash_high_conf"]
                                else:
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
                            final_text_actual_y = text_actual_y
                            if text_actual_y < final_text_bg_y1 + text_h:
                                final_text_actual_y = final_text_bg_y1 + text_h + TEXT_PADDING - baseline
                            if text_actual_y > final_text_bg_y2 - TEXT_PADDING:
                                 final_text_actual_y = final_text_bg_y2 - TEXT_PADDING - baseline
                            
                            final_text_actual_y = max(text_h, min(final_text_actual_y, frame_h - baseline - TEXT_PADDING))

                            cv2.putText(display_frame, text_label_str, (final_text_actual_x, final_text_actual_y), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, TEXT_COLOR_INSIDE_BOX, FONT_THICKNESS, cv2.LINE_AA)

                    except Exception as e_draw:
                        print(f"[{time.strftime('%H:%M:%S')}] [MAIN_ERROR] Lỗi khi vẽ detection: {e_draw}, data: {det_item}")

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