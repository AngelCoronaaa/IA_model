import cv2
import os

DB_FOLDER = 'base_datos_rostros'

if not os.path.exists(DB_FOLDER):
    os.makedirs(DB_FOLDER)

def registrar_persona(nombre):
    # Reemplazar espacios por guiones bajos para el nombre
    nombre_limpio = nombre.lower().replace(' ', '_')
    
    cap = cv2.VideoCapture(0)
    
    fase = 0
    # Definimos las instrucciones y los sufijos para los archivos
    instrucciones = [
        ("MIRA DE FRENTE y presiona ESPACIO", "frente"),
        ("MIRA A TU DERECHA (Perfil) y presiona ESPACIO", "perfil_der"),
        ("MIRA A TU IZQUIERDA (Perfil) y presiona ESPACIO", "perfil_izq")
    ]

    print(f"\nIniciando registro para '{nombre}'. Presiona 'q' en cualquier momento para cancelar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Hacemos una copia del video para dibujar las instrucciones sin arruinar la foto
        frame_mostrar = frame.copy()

        if fase < 3:
            texto, sufijo = instrucciones[fase]
            
            # Dibujar un fondo negro semi-transparente para que el texto sea legible
            cv2.rectangle(frame_mostrar, (10, 10), (580, 80), (0, 0, 0), cv2.FILLED)
            
            # Mostrar la instrucción y el progreso
            cv2.putText(frame_mostrar, texto, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame_mostrar, f"Foto {fase+1} de 3", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        cv2.imshow('Registro Multi-Angulo', frame_mostrar)
        key = cv2.waitKey(1)

        if key == 32: # Tecla ESPACIO
            if fase < 3:
                # Usamos un guion medio "-" para separar el nombre del ángulo
                nombre_archivo = f"{nombre_limpio}-{sufijo}.jpg"
                ruta_completa = os.path.join(DB_FOLDER, nombre_archivo)
                
                # Guardamos el frame original (el que no tiene los textos dibujados)
                cv2.imwrite(ruta_completa, frame)
                print(f"✅ Foto {fase+1}/3 guardada: {nombre_archivo}")
                
                fase += 1 # Avanzar al siguiente ángulo
                
                if fase == 3:
                    print("\n🎉 ¡Registro completado exitosamente!")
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