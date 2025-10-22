import cv2
from roboflow import Roboflow
from PIL import Image
import os
import numpy as np

# Função para redimensionar a imagem antes de enviar à API
def resize_frame_for_api(image_path, max_size=800):
    img = Image.open(image_path)
    img.thumbnail((max_size, max_size))  # mantém proporção
    resized_path = "temp_frame_resized.jpg"
    img.save(resized_path)
    return resized_path

# Setup Roboflow
api_key = os.getenv("ROBOFLOW_API_KEY")
if not api_key:
    raise ValueError("Configure a variável ROBOFLOW_API_KEY no ambiente.")

rf = Roboflow(api_key=api_key)
project = rf.workspace().project("forest-fire-xawoh-7sccj")
model = project.version(1).model

# Caminhos
input_video_path = "input/video-fogo.mp4"
output_video_path = "output/video_annotated.mp4"
temp_image_path = "temp_frame.jpg"

# Abrir vídeo de entrada
cap = cv2.VideoCapture(input_video_path)
if not cap.isOpened():
    raise IOError("Erro ao abrir o vídeo de entrada.")

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Inicializar vídeo de saída
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec para .mp4
out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % 5 != 0:
        continue

    print(f"Processando frame {frame_count}...")

    # Converter o frame para PIL e salvar como imagem temporária
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(frame_rgb)
    pil_image.save(temp_image_path)

    # Reduzir imagem para envio à API
    resized_frame_path = resize_frame_for_api(temp_image_path, max_size=800)

    # Inferência
    result = model.predict(resized_frame_path, confidence=0.01, overlap=0.01)
    result.save("temp_annotated.jpg")

    # Ler imagem anotada e redimensionar para o tamanho original do vídeo
    annotated_frame = cv2.imread("temp_annotated.jpg")
    annotated_frame = cv2.resize(annotated_frame, (width, height))

    out.write(annotated_frame)

# Finaliza tudo
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"✅ Vídeo anotado salvo em: {output_video_path}")

# Mostrar vídeo pronto com OpenCV
print("🎬 Abrindo vídeo final...")
video = cv2.VideoCapture(output_video_path)
while True:
    ret, frame = video.read()
    if not ret:
        break

    cv2.imshow("Vídeo Anotado", frame)
    if cv2.waitKey(int(1000 / fps)) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
