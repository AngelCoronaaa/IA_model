import os
import face_recognition
from PIL import Image, ImageDraw
import glob

DB_FOLDER = 'base_datos_rostros'

def dibujar_puntos():
    # Buscar todos los archivos jpg
    archivos = glob.glob(os.path.join(DB_FOLDER, "*.jpg"))

    if not archivos:
        print("❌ No hay fotos en la carpeta. ¡Ejecuta 1_registrar.py primero!")
        return

    # Encontrar  archivo más reciente
    ultima_foto = max(archivos, key=os.path.getctime)
    print(f"✅ Analizando la foto: {os.path.basename(ultima_foto)}")

    try:
        imagen_a_analizar = face_recognition.load_image_file(ultima_foto)
        puntos_faciales = face_recognition.face_landmarks(imagen_a_analizar)

        if not puntos_faciales:
            print(" No se detectaron puntos")
            return
            
        print(f" Se detectaron {len(puntos_faciales)} rostro(s). Dibujando líneas verdes...")

        pil_image = Image.fromarray(imagen_a_analizar)
        d = ImageDraw.Draw(pil_image)

        for rostro in puntos_faciales:
            for caracteristica in rostro.keys(): # Ojos, nariz, labios, etc.
                d.line(rostro[caracteristica], fill=(0, 255, 0), width=3)

        print("📸 Abriendo la imagen...")
        pil_image.show()

    except Exception as e:
        print(f"❌ Ocurrió un error: {e}")

# --- Inicio del programa ---
if __name__ == "__main__":
    dibujar_puntos()