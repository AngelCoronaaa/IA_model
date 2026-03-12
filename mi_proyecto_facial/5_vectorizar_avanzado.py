from deepface import DeepFace
import json
import numpy as np

def vectorizar_rostro_industrial(ruta_imagen):
    print(f"\n🚀 Iniciando motor DeepFace para: {ruta_imagen}")
    print("Buscando rostro (incluso de perfil) usando RetinaFace...")
    
    try:
        # La función 'represent' extrae el vector matemático (embedding).
        # model_name: ArcFace es excelente y muy preciso.
        # detector_backend: retinaface es brutal para perfiles y ángulos difíciles.
        resultados = DeepFace.represent(
            img_path=ruta_imagen, 
            model_name="ArcFace", 
            detector_backend="retinaface"
        )

        print(f"\n✅ Se encontraron {len(resultados)} rostro(s).")
        
        # DeepFace devuelve una lista. Iteramos por si hay más de una persona en la foto.
        for i, rostro in enumerate(resultados):
            vector = rostro["embedding"]
            area_facial = rostro["facial_area"] # Coordenadas de dónde está la cara
            confianza = rostro["face_confidence"] # Qué tan seguro está de que es una cara
            
            print(f"\n--- Rostro {i+1} ---")
            print(f"Confianza de detección: {confianza * 100:.2f}%")
            print(f"Ubicación (x, y, ancho, alto): {area_facial}")
            print(f"Tamaño del vector (ArcFace): {len(vector)} dimensiones")
            
            # Imprimimos una pequeña muestra del vector
            vector_np = np.array(vector)
            print(f"Extracto del vector: {np.array2string(vector_np, precision=4, separator=', ', edgeitems=3)}")

    except ValueError as e:
        # DeepFace lanza un ValueError si no encuentra ninguna cara
        print(f"\n❌ La IA no pudo detectar ningún rostro en la imagen.")
        print(f"Detalle del error: {e}")
    except Exception as e:
        print(f"\n❌ Ocurrió un error inesperado: {e}")

if __name__ == "__main__":
    ruta_prueba = input("Ingresa la ruta de tu foto de perfil (ej. cara_lado.jpg): ").strip()
    if ruta_prueba:
        vectorizar_rostro_industrial(ruta_prueba)