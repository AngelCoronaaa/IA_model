import cv2
import torch
import numpy as np
import threading
import time
import os
import json
import requests
from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1

DB_FOLDER = 'base_datos_rostros'
ARCHIVO_JSON = 'datos_usuarios.json'

# --- 1. CONFIGURACIÓN DE TU RTX ---
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"\nMOTOR DE INTELIGENCIA ARTIFICIAL: {device.type.upper()}")

# --- 2. DESCARGAR Y CARGAR YOLOv8-FACE (Servidor Espejo de Hugging Face) ---
modelo_yolo_path = "yolov8n-face.pt"
if not os.path.exists(modelo_yolo_path):
    print("Descargando modelo")
    url = "https://huggingface.co/ElenaRyumina/MASAI_models/resolve/main/yolov8n-face.pt"
    try:
        respuesta = requests.get(url, stream=True, allow_redirects=True)
        respuesta.raise_for_status() 
        with open(modelo_yolo_path, 'wb') as f:
            for chunk in respuesta.iter_content(chunk_size=8192):
                f.write(chunk)
        print("Descarga completada")
    except Exception as e:
        print(f"Error al descargar automáticamente{e}")
        exit()

# Cargar el detector YOLO en la tarjeta gráfica
detector_yolo = YOLO(modelo_yolo_path)

# --- 3. CARGAR FACENET (Para saber quién eres) ---
# Cargar la red neuronal Resnet en la tarjeta gráfica
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# Globales
frame_a_procesar = None
datos_dibujo = [] 
procesando_ia = False
ejecutando = True

def cargar_datos_texto():
    if not os.path.exists(ARCHIVO_JSON): return {}
    with open(ARCHIVO_JSON, 'r') as f: return json.load(f)

class CamaraAntiLag:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280) 
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.ret, self.frame = self.cap.read()
        self.ejecutando = True
        self.hilo = threading.Thread(target=self._actualizar, daemon=True)
        self.hilo.start()

    def _actualizar(self):
        while self.ejecutando:
            ret, frame = self.cap.read()
            if ret: self.frame = frame

    def leer(self):
        return self.ret, self.frame.copy() if self.frame is not None else None

    def detener(self):
        self.ejecutando = False
        self.cap.release()

# Función matemática para preparar la foto para la red neuronal
def procesar_recorte_para_resnet(recorte_bgr):
    recorte_rgb = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2RGB)
    recorte_redimensionado = cv2.resize(recorte_rgb, (160, 160))
    # Convertir a formato PyTorch y mandar a la RTX
    tensor = torch.tensor(recorte_redimensionado.transpose(2, 0, 1)).float().to(device)
    # Normalización matemática que exige Facenet
    tensor = (tensor - 127.5) / 128.0
    return tensor.unsqueeze(0)

def cargar_rostros_conocidos():
    codificaciones, ids_personas = [], []
    print("Extrayendo vectores...")
    if not os.path.exists(DB_FOLDER): return [], []
    
    for archivo in os.listdir(DB_FOLDER):
        if archivo.lower().endswith(('.jpg', '.jpeg', '.png')):
            ruta = os.path.join(DB_FOLDER, archivo)
            try:
                img = cv2.imread(ruta)
                # YOLO detecta la cara en la foto de la base de datos
                resultados = detector_yolo(img, device=device.type, verbose=False)
                cajas = resultados[0].boxes
                
                if len(cajas) > 0:
                    x1, y1, x2, y2 = map(int, cajas[0].xyxy[0])
                    recorte = img[y1:y2, x1:x2]
                    
                    if recorte.size > 0:
                        tensor_rostro = procesar_recorte_para_resnet(recorte)
                        emb = resnet(tensor_rostro).detach().cpu().numpy()[0]
                        codificaciones.append(emb)
                        ids_personas.append(archivo.split('-')[0].lower())
                        print(f"   + Listo: {archivo}")
            except Exception as e: 
                print(f"   - Error con {archivo}")
    return codificaciones, ids_personas

def procesar_ia_en_fondo(codigos_db, ids_db):
    global frame_a_procesar, datos_dibujo, procesando_ia, ejecutando
    
    while ejecutando:
        if procesando_ia and frame_a_procesar is not None:
            img_ia = frame_a_procesar.copy()
            alto_img, ancho_img, _ = img_ia.shape
            nuevos_datos = []
            
            try:
                # 1. YOLOv8 busca todas las cabezas/caras a la velocidad de la luz
                resultados = detector_yolo(img_ia, device=device.type, verbose=False)
                cajas = resultados[0].boxes
                
                # 2. Por cada cara encontrada, Facenet adivina quién es
                for caja in cajas:
                    x1, y1, x2, y2 = map(int, caja.xyxy[0])
                    
                    # Expandir un 10% el recuadro para tener buen contexto
                    margen_x = int((x2 - x1) * 0.1)
                    margen_y = int((y2 - y1) * 0.1)
                    y1_m = max(0, y1 - margen_y)
                    y2_m = min(alto_img, y2 + margen_y)
                    x1_m = max(0, x1 - margen_x)
                    x2_m = min(ancho_img, x2 + margen_x)
                    
                    recorte = img_ia[y1_m:y2_m, x1_m:x2_m]
                    
                    if recorte.size > 0:
                        tensor_rostro = procesar_recorte_para_resnet(recorte)
                        emb = resnet(tensor_rostro).detach().cpu().numpy()[0]
                        
                        id_temp = "desconocido"
                        max_sim = -1
                        
                        for j, db_emb in enumerate(codigos_db):
                            sim = np.dot(emb, db_emb) / (np.linalg.norm(emb) * np.linalg.norm(db_emb))
                            if sim > max_sim:
                                max_sim = sim
                                # 0.60 es el umbral de seguridad
                                if sim > 0.60: 
                                    id_temp = ids_db[j]
                        
                        seguridad = max(0, min(100, max_sim * 100))
                        nuevos_datos.append((x1, y1, x2-x1, y2-y1, id_temp, seguridad))
            except Exception:
                pass
                
            datos_dibujo = nuevos_datos
            procesando_ia = False
            
        time.sleep(0.01)

def reconocer_en_vivo():
    global frame_a_procesar, procesando_ia, ejecutando
    codigos_db, ids_db = cargar_rostros_conocidos()
    datos_usuarios = cargar_datos_texto()
    
    threading.Thread(target=procesar_ia_en_fondo, args=(codigos_db, ids_db), daemon=True).start()
    
    print("\nIniciando cámara")
    cam = CamaraAntiLag(0)

    while True:
        ret, frame = cam.leer()
        if not ret: continue
        
        if not procesando_ia:
            frame_a_procesar = frame.copy()
            procesando_ia = True

        for (x, y, w, h, id_m, seg_m) in datos_dibujo:
            info = datos_usuarios.get(id_m, {"nombre_completo": id_m.title() if id_m != "desconocido" else "Desconocido", "cuenta": "S/N"})
            nom_m, cta_m = info["nombre_completo"], info["cuenta"]

            color = (0, 255, 0) if id_m != "desconocido" else (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            if id_m != "desconocido":
                cv2.rectangle(frame, (x, y+h-55), (x+w, y+h), color, cv2.FILLED)
                cv2.putText(frame, f"{nom_m} ({seg_m:.0f}%)", (x+6, y+h-32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
                cv2.putText(frame, f"Cta: {cta_m}", (x+6, y+h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
            else:
                cv2.rectangle(frame, (x, y+h-35), (x+w, y+h), color, cv2.FILLED)
                cv2.putText(frame, "Desconocido", (x+6, y+h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv2.imshow('Radar YOLOv8 + Facenet', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    ejecutando = False
    cam.detener()
    cv2.destroyAllWindows()

if __name__ == "__main__": 
    reconocer_en_vivo()