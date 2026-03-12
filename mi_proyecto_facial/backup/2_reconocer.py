import face_recognition
import cv2
import os
import numpy as np

DB_FOLDER = 'base_datos_rostros'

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
            
            # Limpiar nombre del archivo para mostrarlo bonito
            nombre_base = archivo.split('.')[0].replace('_', ' ').title()
            
            encodings = face_recognition.face_encodings(imagen)
            if len(encodings) > 0:
                codificaciones_conocidas.append(encodings[0])
                nombres_conocidos.append(nombre_base)
                print(f"   + Listo: {nombre_base}")
                
    return codificaciones_conocidas, nombres_conocidos

def reconocer_en_vivo():
    codigos_db, nombres_db = cargar_rostros_conocidos()
    if not codigos_db:
        return

    cap = cv2.VideoCapture(0)
    print("\nIniciando cámara... Presiona 'q' para salir.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Achicar imagen para procesar más rápido
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        ubicaciones = face_recognition.face_locations(rgb_small_frame)
        codigos_actuales = face_recognition.face_encodings(rgb_small_frame, ubicaciones)

        for (top, right, bottom, left), codigo_actual in zip(ubicaciones, codigos_actuales):
            coincidencias = face_recognition.compare_faces(codigos_db, codigo_actual)
            nombre = "Desconocido"

            distancias = face_recognition.face_distance(codigos_db, codigo_actual)
            mejor_indice = np.argmin(distancias)

            if coincidencias[mejor_indice]:
                nombre = nombres_db[mejor_indice]

            # Escalar coordenadas de vuelta al tamaño real
            top *= 4; right *= 4; bottom *= 4; left *= 4

            # Dibujar el cuadro y nombre
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, nombre, (left + 6, bottom - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow('Reconocimiento en Vivo', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# --- Inicio del programa ---
if __name__ == "__main__":
    reconocer_en_vivo()