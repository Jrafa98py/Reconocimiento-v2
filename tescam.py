import cv2
from deepface import DeepFace
import numpy as np
import time
import os
from ultralytics import YOLO
import threading
import queue

# --- CONFIGURACIÓN DE COLAS (para manejo de hilos) ---
gender_task_queue = queue.Queue()
gender_result_queue = queue.Queue()
capture_queue = queue.Queue()

# Variables globales para el mouse
is_mouse_down = False
mouse_x, mouse_y = -1, -1

def mouse_callback(event, x, y, flags, param):
    global is_mouse_down, mouse_x, mouse_y
    if event == cv2.EVENT_LBUTTONDOWN:
        is_mouse_down = True
        mouse_x, mouse_y = x, y
    elif event == cv2.EVENT_LBUTTONUP:
        is_mouse_down = False
        mouse_x, mouse_y = -1, -1

# Crear carpeta de capturas si no existe
if not os.path.exists("capturas"):
    os.makedirs("capturas")

# Inicialización de detección facial
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
last_genders = {}
last_capture_times = {}
capture_interval = 30  # segundos entre capturas de rostros
last_vehicle_captures = {}
vehicle_capture_interval = 60  # segundos entre capturas de vehículos

# Cargar modelo YOLO para detección de vehículos
yolo_model = YOLO('yolov8n.pt')

# Obtener IDs de clases correspondientes a vehículos
VEHICLE_CLASSES = ['car', 'motorcycle', 'truck', 'bus']
VEHICLE_CLASS_IDS = [i for i, name in yolo_model.names.items() if name in VEHICLE_CLASSES]
print(f"✅ Clases de vehículos detectadas: {[yolo_model.names[i] for i in VEHICLE_CLASS_IDS]}")

# --- HILO 1: Análisis de género (DeepFace) ---
def deepface_worker():
    print("🧠 Hilo DeepFace iniciado.")
    MODEL = 'Facenet'

    while True:
        try:
            face_img, face_id, current_time = gender_task_queue.get(timeout=1)
            if face_img is not None:
                print(f"Analizando rostro {face_id}...")
                result = DeepFace.analyze(
                    face_img,
                    actions=['gender'],
                    enforce_detection=False,
                    detector_backend='opencv',
                    model_name=MODEL
                )
                gender = result['dominant_gender']
                print(f"➡ Resultado: {gender}")
                gender_result_queue.put(('RESULT', face_id, gender, current_time, face_img))
            gender_task_queue.task_done()
        except queue.Empty:
            pass
        except Exception as e:
            print(f"⚠️ Error DeepFace: {e}")
            gender_result_queue.put(('ERROR', face_id, 'Error', time.time(), None))

# --- HILO 2: Guardado de imágenes ---
def save_worker():
    print("💾 Hilo de guardado iniciado.")
    while True:
        try:
            filename, frame_to_save = capture_queue.get(timeout=1)
            cv2.imwrite(filename, frame_to_save)
            print(f"📸 Imagen guardada: {filename}")
            capture_queue.task_done()
        except queue.Empty:
            pass
        except Exception as e:
            print(f"Error guardando: {e}")

# --- CONFIGURACIÓN DE CÁMARAS ---
ip = "192.168.10.66"
user = "admin"
password = "kennedy2023"
channels = [2, 10, 14, 8]

dvr_urls = [
    f"rtsp://{user}:{password}@{ip}:554/cam/realmonitor?channel={ch}&subtype=0"
    for ch in channels
]

caps = [cv2.VideoCapture(url) for url in dvr_urls]

# Iniciar hilos
threading.Thread(target=deepface_worker, daemon=True).start()
threading.Thread(target=save_worker, daemon=True).start()

# Crear ventana
cv2.namedWindow('Reconocimiento - Multicam', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Reconocimiento - Multicam', 1280, 720)
cv2.setMouseCallback('Reconocimiento - Multicam', mouse_callback)

current_genders_to_display = {}

# --- BUCLE PRINCIPAL ---
while True:
    frames = []

    # Procesar resultados de DeepFace
    while not gender_result_queue.empty():
        item = gender_result_queue.get()
        if item[0] == 'RESULT':
            _, face_id, gender, current_time, face_img_to_save = item
            should_capture = (
                face_id not in last_genders or
                last_genders[face_id] != gender or
                current_time - last_capture_times.get(face_id, 0) > capture_interval
            )
            if should_capture and face_img_to_save is not None:
                label = 'HOMBRE' if gender == 'Man' else 'MUJER'
                filename = f"capturas/{label}_CAM{face_id.split('_')[0].replace('cam','')}_{int(current_time)}.jpg"
                capture_queue.put((filename, face_img_to_save))

            last_genders[face_id] = gender
            last_capture_times[face_id] = current_time
            current_genders_to_display[face_id] = gender

        elif item[0] == 'ERROR':
            _, face_id, _, _, _ = item
            current_genders_to_display[face_id] = "ANALIZANDO..."

        gender_result_queue.task_done()

    # Leer cámaras
    for idx, cap in enumerate(caps):
        ret, frame = cap.read()
        if not ret:
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.putText(frame, f"Cámara {channels[idx]} sin señal", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            frame_resized = cv2.resize(frame, (320, 240))
            current_time = time.time()

            # --- Detección de vehículos ---
            results = yolo_model(frame_resized, classes=VEHICLE_CLASS_IDS, verbose=False)
            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    class_id = int(box.cls[0])
                    class_name = yolo_model.names[class_id]

                    cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame_resized, class_name.upper(), (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    vehicle_id = f"{class_name}_{idx}"
                    if current_time - last_vehicle_captures.get(vehicle_id, 0) > vehicle_capture_interval:
                        filename = f"capturas/{class_name}_CAM{channels[idx]}_{int(current_time)}.jpg"
                        vehicle_roi = frame_resized[y1:y2, x1:x2].copy()
                        if vehicle_roi.size > 0:
                            capture_queue.put((filename, vehicle_roi))
                            last_vehicle_captures[vehicle_id] = current_time

            # --- Detección facial ---
            gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            print(f"Cam {channels[idx]} - Rostros detectados: {len(faces)}")

            for (x, y, w, h) in faces:
                if w < 50 or h < 50:
                    continue
                face_img = frame_resized[y:y+h, x:x+w]
                face_id = f"cam{idx}_{x}_{y}_{w}_{h}"
                gender = current_genders_to_display.get(face_id, "ANALIZANDO...")

                if (gender == "ANALIZANDO..." or
                    current_time - last_capture_times.get(face_id, 0) > capture_interval):
                    gender_task_queue.put((face_img.copy(), face_id, current_time))
                    current_genders_to_display[face_id] = "ANALIZANDO..."

                label = gender
                color = (255, 255, 0)
                if gender == 'Man':
                    label = 'HOMBRE'
                    color = (255, 0, 0)
                elif gender == 'Woman':
                    label = 'MUJER'
                    color = (0, 0, 255)

                cv2.rectangle(frame_resized, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame_resized, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            frame = frame_resized

        frames.append(frame)

    # Composición visual (4 cámaras)
    if len(frames) == 4:
        top_row = cv2.hconcat(frames[:2])
        bottom_row = cv2.hconcat(frames[2:4])
        combined = cv2.vconcat([top_row, bottom_row])
    else:
        combined = frames[0] if frames else np.zeros((480, 640, 3), dtype=np.uint8)

    # Interfaz
    cv2.putText(combined, "Presiona 'q' o click en X para salir", (10, combined.shape[0]-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    button_size = 25
    button_x = combined.shape[1] - button_size - 10
    button_y = 10
    cv2.rectangle(combined, (button_x, button_y), (button_x+button_size, button_y+button_size),
                  (0, 0, 255), cv2.FILLED)
    cv2.putText(combined, "X", (button_x + 5, button_y + button_size - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    if is_mouse_down and mouse_x != -1 and mouse_y != -1:
        if button_x <= mouse_x <= button_x + button_size and button_y <= mouse_y <= button_y + button_size:
            break

    cv2.imshow('Reconocimiento - Multicam', combined)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Cierre ---
print("Liberando recursos...")
for cap in caps:
    cap.release()
cv2.destroyAllWindows()
