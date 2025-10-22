from inference import get_model
import supervision as sv
import cv2
import os
os.environ["PALIGEMMA_ENABLED"] = "False"
os.environ["FLORENCE2_ENABLED"] = "False"
# Carrega a imagem
image_path = "fabio-bispo-fogo-amazonia-4.jpg"
image = cv2.imread(image_path)

# Pega o modelo pelo ID
model = get_model("fire-w6h8d/2")

# Faz a inferência
results = model.infer(image)[0]

# Processa os resultados com supervision
detections = sv.Detections.from_inference(results)

# Cria anotadores (opcional)
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

# Anota a imagem
annotated_image = box_annotator.annotate(scene=image, detections=detections)
annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections)

# Mostra a imagem
sv.plot_image(annotated_image)
