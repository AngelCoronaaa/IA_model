import face_recognition
import cv2
import os
import numpy as np
import threading
import time
import math

DB_FOLDER = 'base_datos_rostros'

# Variables globales para comunicación entre hilos
frame_a_procesar = None
ubicaciones_a_procesar = []
rostros_identificados = [] # Guarda (centro_x, centro_y, nombre)
procesando_ia = False
ejecutando = True

# --- NUEVO: Hilo dedicado exclusivamente a evitar el lag del Buffer de OpenCV ---
class CamaraAntiLag:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) # CAP_DSHOW acelera el inicio en Windows
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.ret, self.frame = self.cap.read()
        self.ejecutando = True
        # Este hilo correrá en segundo plano siempre
        self.hilo = threading.Thread(target=self._actualizar, daemon=True)
        self.hilo.start()

    def _actualizar(self):
        # Bucle infinito que vacía el buffer a máxima velocidad
        while self.ejecutando:
            ret, frame = self.cap.read()
            if ret:
                self.frame = frame

    def leer(self):
        # Siempre devuelve el frame más reciente, sin delay
        return self.ret, self.frame.copy() if self.frame is not None else None

    def detener(self):
        self.ejecutando = False
        self.cap.release()

def cargar_rostros_conocidos():
    codificaciones_conocidas = []
    nombres_conocidos = []

    print("🔄 Cargando rostros de la base de datos...")
    if not os.path.exists(DB_FOLDER):
        print("❌ No existe la carpeta base_datos_rostros. ¡Ejecuta 1_registrar.py primero!")
        return [], []

    for archivo in os.listdir(DB_FOLDER):
        if archivo.lower().endswith(('.jpg', '.jpeg', '.png')):
            ruta = os.path.join(DB_FOLDER, archivo)
            imagen = face_recognition.load_image_file(ruta)
            
            nombre_base = archivo.split('.')[0].replace('_', ' ').title()
            encodings = face_recognition.face_encodings(imagen)
            if len(encodings) > 0:
                codificaciones_conocidas.append(encodings[0])
                nombres_conocidos.append(nombre_base)
                print(f"   + Listo: {nombre_base}")
                
    return codificaciones_conocidas, nombres_conocidos

# --- EL CEREBRO DE LA IA ---
def procesar_ia_en_fondo(codigos_db, nombres_db):
    global frame_a_procesar, ubicaciones_a_procesar, rostros_identificados, procesando_ia, ejecutando
    
    while ejecutando:
        if procesando_ia and frame_a_procesar is not None and len(ubicaciones_a_procesar) > 0:
            
            # La RTX extrae encodings aquí
            codigos_actuales = face_recognition.face_encodings(frame_a_procesar, ubicaciones_a_procesar)

            nuevos_rostros = []
            for (top, right, bottom, left), codigo_actual in zip(ubicaciones_a_procesar, codigos_actuales):
                coincidencias = face_recognition.compare_faces(codigos_db, codigo_actual)
                nombre = "Desconocido"

                distancias = face_recognition.face_distance(codigos_db, codigo_actual)
                if len(distancias) > 0:
                    mejor_indice = np.argmin(distancias)
                    if coincidencias[mejor_indice]:
                        nombre = nombres_db[mejor_indice]
                
                centro_x = (left + right) / 2
                centro_y = (top + bottom) / 2
                nuevos_rostros.append((centro_x, centro_y, nombre))

            rostros_identificados = nuevos_rostros
            procesando_ia = False
        else:
            time.sleep(0.01)

# --- EL CEREBRO DE LA CÁMARA ---
def reconocer_en_vivo():
    global frame_a_procesar, ubicaciones_a_procesar, rostros_identificados, procesando_ia, ejecutando
    
    codigos_db, nombres_db = cargar_rostros_conocidos()
    if not codigos_db:
        return

    print("\nEncendiendo motor de IA en segundo plano...")
    hilo_ia = threading.Thread(target=procesar_ia_en_fondo, args=(codigos_db, nombres_db))
    hilo_ia.start()

    print("Iniciando cámara Anti-Lag... Presiona 'q' para salir.")
    camara = CamaraAntiLag(0)

    while True:
        # Extraemos el video directamente de nuestra nueva clase sin delay
        ret, frame = camara.leer()
        if not ret or frame is None:
            continue

        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Usamos model="cnn" para aprovechar los CUDA cores de la RTX 3060 Ti al buscar caras
        ubicaciones_actuales = face_recognition.face_locations(rgb_small_frame, model="hog")

        if not procesando_ia and len(ubicaciones_actuales) > 0:
            frame_a_procesar = rgb_small_frame.copy()
            ubicaciones_a_procesar = ubicaciones_actuales.copy()
            procesando_ia = True

        for (top, right, bottom, left) in ubicaciones_actuales:
            centro_x_actual = (left + right) / 2
            centro_y_actual = (top + bottom) / 2

            nombre_a_mostrar = "Analizando..."
            distancia_minima = 9999

            for (cx_ia, cy_ia, nombre_ia) in rostros_identificados:
                distancia = math.hypot(centro_x_actual - cx_ia, centro_y_actual - cy_ia)
                if distancia < 50: 
                    if distancia < distancia_minima:
                        distancia_minima = distancia
                        nombre_a_mostrar = nombre_ia

            top *= 4; right *= 4; bottom *= 4; left *= 4

            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, nombre_a_mostrar, (left + 6, bottom - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow('Reconocimiento IA + Tracking (RTX 3060 Ti)', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            ejecutando = False
            break

    camara.detener()
    cv2.destroyAllWindows()
    hilo_ia.join()

if __name__ == "__main__":
    reconocer_en_vivo()