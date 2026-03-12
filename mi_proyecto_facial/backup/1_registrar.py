import cv2
import os

DB_FOLDER = 'base_datos_rostros'

# Crea la carpeta 
if not os.path.exists(DB_FOLDER):
    os.makedirs(DB_FOLDER)

def registrar_persona(nombre):
    nombre_archivo = f"{nombre.lower().replace(' ', '_')}.jpg"
    ruta_completa = os.path.join(DB_FOLDER, nombre_archivo)

    cap = cv2.VideoCapture(0)
    print(f"\nCámara lista. Presiona ESPACIO para capturar a '{nombre}' o la letra 'q' para cancelar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow('Registro de Rostro', frame)
        key = cv2.waitKey(1)

        if key == 32: 
            cv2.imwrite(ruta_completa, frame)
            print(f"✅ Rostro guardado exitosamente en '{ruta_completa}'")
            break
            
        if key == ord('q'):
            print("Registro cancelado.")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    nombre_usuario = input("Ingrese el nombre de la persona a registrar: ").strip()
    if nombre_usuario:
        registrar_persona(nombre_usuario)