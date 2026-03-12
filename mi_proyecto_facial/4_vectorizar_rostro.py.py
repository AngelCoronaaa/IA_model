import face_recognition
import cv2
import numpy as np

def vectorizar_imagen(ruta_imagen):
    print(f"\nProcesando: {ruta_imagen}")
    
    # 1. Cargar la imagen
    try:
        imagen = face_recognition.load_image_file(ruta_imagen)
    except FileNotFoundError:
        print("❌ No se encontró la imagen. Verifica la ruta.")
        return

    # 2. Buscar el rostro usando el modelo CNN (Aprovechando tu RTX 3060 Ti)
    # El modelo CNN es mucho mejor que el HOG para rostros ligeramente rotados o de perfil
    print("🔍 Buscando rostro con la Red Neuronal (CNN)...")
    ubicaciones = face_recognition.face_locations(imagen, model="cnn")

    if len(ubicaciones) == 0:
        print("❌ La IA no pudo detectar ningún rostro. Si es un perfil muy extremo (90°), dlib podría no verlo.")
        return
    elif len(ubicaciones) > 1:
        print(f"⚠️ Se encontraron {len(ubicaciones)} rostros. Solo vectorizaremos el primero.")

    # 3. Extraer el vector matemático (128 dimensiones)
    print("🧠 Vectorizando facciones...")
    vectores = face_recognition.face_encodings(imagen, known_face_locations=ubicaciones)
    
    vector_rostro = vectores[0] # Tomamos el vector del primer rostro detectado

    # --- Mostrar los resultados ---
    print("\n✅ ¡Rostro vectorizado con éxito!")
    print(f"Tipo de dato: {type(vector_rostro)}")
    print(f"Tamaño del vector: {len(vector_rostro)} dimensiones")
    
    # Imprimimos los primeros 5 y los últimos 5 números del vector para no saturar la pantalla
    print("\nExtracto del Vector Matemático:")
    print(np.array2string(vector_rostro, precision=4, separator=', ', edgeitems=5))

    # Opcional: Dibujar un recuadro para confirmar qué detectó
    top, right, bottom, left = ubicaciones[0]
    imagen_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
    cv2.rectangle(imagen_rgb, (left, top), (right, bottom), (0, 255, 0), 3)
    
    # Reducir tamaño para mostrar en pantalla si la foto es muy grande
    alto, ancho = imagen_rgb.shape[:2]
    if ancho > 1000:
        imagen_rgb = cv2.resize(imagen_rgb, (0, 0), fx=0.5, fy=0.5)

    cv2.imshow("Rostro Detectado para Vectorizar", imagen_rgb)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Cambia esto por la ruta de tu foto frontal y luego prueba con la de perfil
    ruta_prueba = input("Ingresa la ruta de la imagen (ej. foto_perfil.jpg): ").strip()
    if ruta_prueba:
        vectorizar_imagen(ruta_prueba)