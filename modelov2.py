import cv2
from inference_sdk import InferenceHTTPClient, InferenceConfiguration

# Configura cliente
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="NJ4kSZOWpI6Ogdy14I43"
)
config = InferenceConfiguration(
    confidence_threshold=0.3,
    max_detections=50,
    iou_threshold=0.4
)

image_path = "florestacomfogo.jpg"

with CLIENT.use_configuration(config):
    result = CLIENT.infer(image_path, model_id="fire-w6h8d/2")

# Carrega a imagem com OpenCV
image = cv2.imread(image_path)

# Desenha caixas e rótulos
for pred in result["predictions"]:
    x = int(pred["x"])
    y = int(pred["y"])
    w = int(pred["width"])
    h = int(pred["height"])
    label = pred["class"]
    conf = pred["confidence"]

    # Caixa delimitadora
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), 2)

    # Texto com classe e confiança
    text = f"{label}: {conf:.2f}"
    cv2.putText(image, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 255), 2)

# Mostra a imagem anotada
cv2.namedWindow("Detections", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Detections", 800, 600)        
cv2.imshow("Detections", image)
cv2.waitKey(0)
cv2.destroyAllWindows()


# Se quiser salvar
cv2.imwrite("annotated_image.jpg", image)
