import os
from roboflow import Roboflow
from PIL import Image
import pandas as pd
import re

def next_filename_index(folder, prefix, ext):
    if not os.path.exists(folder):
        os.makedirs(folder)
        return 1
    files = os.listdir(folder)
    pattern = re.compile(rf"{prefix}(\d+)\.{ext}")
    indices = [int(pattern.match(f).group(1)) for f in files if pattern.match(f)]
    return max(indices) + 1 if indices else 1

def resize_image(image_path, max_size=800):
    img = Image.open(image_path)
    img.thumbnail((max_size, max_size))
    resized_path = "temp_resized.jpg"
    img.save(resized_path)
    return resized_path

api_key = os.getenv("ROBOFLOW_API_KEY")
if not api_key:
    raise ValueError("Configure a variável ROBOFLOW_API_KEY no ambiente.")

rf = Roboflow(api_key=api_key)
project = rf.workspace().project("forest-fire-xawoh-7sccj")
model = project.version(1).model

input_image_path = "input/florestacomfogo.jpg"
resized_image_path = resize_image(input_image_path, max_size=800)

result = model.predict(resized_image_path, confidence=0.01, overlap=0.01)

result_data = result.json()
print(result_data)

# Extrair predições e criar tabela
predictions = result_data.get('predictions', [])

data = []
for pred in predictions:
    data.append({
        'Classe': pred['class'],
        'Confiança': pred['confidence'],
        'x': pred['x'],
        'y': pred['y'],
        'width': pred['width'],
        'height': pred['height']
    })

df = pd.DataFrame(data)
print(df)

# Salvar tabela em CSV
output_folder_table = "output-tabela"
output_folder = "output"
prefix = "incendio"
ext = "jpg"
index = next_filename_index(output_folder, prefix, ext)

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

csv_path = os.path.join(output_folder_table, f"{prefix}{index}_predictions.csv")
df.to_csv(csv_path, index=False)
print(f"Arquivo CSV com predições salvo em: {csv_path}")

# Salvar a imagem anotada
output_path = os.path.join(output_folder, f"{prefix}{index}.{ext}")
result.save(output_path)
print(f"Imagem anotada salva em {output_path}")

# Mostrar a imagem
image = Image.open(output_path)
image.show()
