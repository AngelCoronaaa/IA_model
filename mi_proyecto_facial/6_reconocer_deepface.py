import cv2
import os
import numpy as np
import threading
import time
# Silenciar los logs de TensorFlow para mantener la terminal limpia
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
from deepface import DeepFace

DB_FOLDER = 'base_datos_rostros'

# Variables globales
frame_a_procesar = None
rostros_identificados = [] # Guardará: (x, y, ancho, alto, nombre_con_porcentaje)
procesando_ia = False
ejecutando = True

# --- MOTOR ANTI-LAG PARA LA CÁMARA ---
class CamaraAntiLag:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.ret, self.frame = self.cap.read()
        self.ejecutando = True
        self.hilo = threading.Thread(target=self._actualizar, daemon=True)
        self.hilo.start()

    def _actualizar(self):
        while self.ejecutando:
            ret, frame = self.cap.read()
            if ret:
                self.frame = frame

    def leer(self):
        return self.ret, self.frame.copy() if self.frame is not None else None

    def detener(self):
        self.ejecutando = False
        self.cap.release()

# --- CARGAR BASE DE DATOS CON ARCFACE ---
def cargar_rostros_conocidos():
    codificaciones = []
    nombres = []
    print("🔄 Procesando base de datos con Red Neuronal (ArcFace)...")
    
    if not os.path.exists(DB_FOLDER):
        print("❌ No existe la carpeta. Ejecuta el registro primero.")
        return [], []

    for archivo in os.listdir(DB_FOLDER):
        if archivo.lower().endswith(('.jpg', '.jpeg', '.png')):
            ruta = os.path.join(DB_FOLDER, archivo)
            try:
                # Extraemos el vector de 512 dimensiones
                representacion = DeepFace.represent(
                    img_path=ruta, 
                    model_name="ArcFace", 
                    detector_backend="retinaface", 
                    enforce_detection=False # Evita que el programa crashee si la foto es mala
                )
                if len(representacion) > 0:
                    codificaciones.append(representacion[0]["embedding"])
                    nombre_base = archivo.split('.')[0].replace('_', ' ').title()
                    nombres.append(nombre_base)
                    print(f"   + Listo: {nombre_base}")
            except Exception as e:
                print(f"⚠️ Error cargando {archivo}: {e}")
                
    return codificaciones, nombres

# --- CEREBRO DE LA IA EN SEGUNDO PLANO (RTX 3060 Ti) ---
def procesar_ia_en_fondo(codigos_db, nombres_db):
    global frame_a_procesar, rostros_identificados, procesando_ia, ejecutando
    
    while ejecutando:
        if procesando_ia and frame_a_procesar is not None:
            try:
                # RetinaFace busca la cara (incluso perfiles) y ArcFace saca la identidad
                resultados = DeepFace.represent(
                    img_path=frame_a_procesar, 
                    model_name="ArcFace", 
                    detector_backend="retinaface",
                    enforce_detection=True # Lanza ValueError si no hay caras (para limpiar el cuadro)
                )
                
                nuevos_rostros = []
                for rostro in resultados:
                    vector_actual = rostro["embedding"]
                    area = rostro["facial_area"]
                    
                    nombre_final = "Desconocido"
                    distancia_minima = 999
                    
                    # Comparar matemáticamente con nuestra base de datos
                    for i, codigo_db in enumerate(codigos_db):
                        A = np.array(codigo_db)
                        B = np.array(vector_actual)
                        
                        # Cálculo de Distancia Coseno (La más precisa para ArcFace)
                        distancia = 1 - np.dot(A, B) / (np.linalg.norm(A) * np.linalg.norm(B))
                        
                        # El umbral oficial de DeepFace para ArcFace es 0.68. Menor significa más estricto.
                        if distancia < distancia_minima:
                            distancia_minima = distancia
                            if distancia < 0.68: 
                                seguridad = (1 - distancia) * 100
                                nombre_final = f"{nombres_db[i]} {seguridad:.0f}%"
                    
                    nuevos_rostros.append((area['x'], area['y'], area['w'], area['h'], nombre_final))
                
                rostros_identificados = nuevos_rostros

            except ValueError:
                # Si RetinaFace no detecta caras, limpiamos los recuadros de la pantalla
                rostros_identificados = []
            except Exception as e:
                pass 
            
            # Liberamos a la IA para que tome el siguiente frame de la cámara
            procesando_ia = False
        else:
            time.sleep(0.01)

# --- BUCLE PRINCIPAL DE VIDEO ---
def reconocer_en_vivo():
    global frame_a_procesar, procesando_ia, ejecutando
    
    codigos_db, nombres_db = cargar_rostros_conocidos()
    if not codigos_db:
        return

    print("\n🚀 Encendiendo motor RetinaFace + ArcFace en segundo plano...")
    hilo_ia = threading.Thread(target=procesar_ia_en_fondo, args=(codigos_db, nombres_db))
    hilo_ia.start()

    print("📷 Iniciando cámara Anti-Lag... Presiona 'q' para salir.")
    camara = CamaraAntiLag(0)

    while True:
        ret, frame = camara.leer()
        if not ret or frame is None:
            continue

        # Si la gráfica está libre, le mandamos una copia de la imagen actual
        if not procesando_ia:
            frame_a_procesar = frame.copy()
            procesando_ia = True

        # Dibujar los recuadros que la IA encontró en su última pasada
        for (x, y, w, h, nombre) in rostros_identificados:
            # Colorear rojo si es desconocido, verde si es conocido
            color = (0, 0, 255) if "Desconocido" in nombre else (0, 255, 0)
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.rectangle(frame, (x, y+h - 35), (x+w, y+h), color, cv2.FILLED)
            cv2.putText(frame, nombre, (x + 6, y+h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow('Reconocimiento Industrial (RetinaFace)', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            ejecutando = False
            break

    camara.detener()
    cv2.destroyAllWindows()
    hilo_ia.join()

if __name__ == "__main__":
    reconocer_en_vivo()