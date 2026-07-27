from flask import Flask, render_template, request
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)


# 1. Load Model
model = models.efficientnet_b3(weights=None)

num_classes = 28
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

model.load_state_dict(torch.load("model/plant_disease_model.pth", map_location='cpu'))
model.eval()

# 2. Class Names
class_names = [
    'Apple Scab Leaf', 'Apple leaf', 'Apple rust leaf',
    'Bell_pepper leaf', 'Bell_pepper leaf spot', 'Blueberry leaf',
    'Cherry leaf', 'Corn Gray leaf spot', 'Corn leaf blight',
    'Corn rust leaf', 'Peach leaf', 'Potato leaf early blight',
    'Potato leaf late blight', 'Raspberry leaf', 'Soyabean leaf',
    'Squash Powdery mildew leaf', 'Strawberry leaf',
    'Tomato Early blight leaf', 'Tomato Septoria leaf spot',
    'Tomato leaf', 'Tomato leaf bacterial spot',
    'Tomato leaf late blight', 'Tomato leaf mosaic virus',
    'Tomato leaf yellow virus', 'Tomato mold leaf',
    'Tomato two spotted spider mites leaf',
    'grape leaf', 'grape leaf black rot'
]

# 3. Image Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# 4. Routes
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']

    if file:
        # Create upload folder if not exists
        upload_folder = 'static/uploads'
        if not os.path.exists(upload_folder):
            os.makedirs(upload_folder)

        # Secure filename (important for safety)
        filename = secure_filename(file.filename)

        # Save file
        upload_path = os.path.join(upload_folder, filename)
        file.save(upload_path)

        # Open image
        img = Image.open(upload_path).convert('RGB')
        img = transform(img).unsqueeze(0)

        # Prediction
        with torch.no_grad():
            outputs = model(img)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

            result = class_names[predicted.item()]
            conf = round(confidence.item() * 100, 2)

        return render_template(
            'result.html',
            prediction=result,
            confidence=conf,
            image_path=upload_path
        )

    return "No file uploaded"


# 5. Run App
if __name__ == '__main__':
    app.run(debug=True)