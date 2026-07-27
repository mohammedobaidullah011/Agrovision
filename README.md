# 🌿 AgroVision — Plant Disease Detection

AgroVision is a deep learning web app that identifies plant leaf diseases from a single uploaded image. It uses a fine-tuned **EfficientNet-B3** model trained on the **PlantDoc** dataset to classify leaves into **28 categories** spanning crops like apple, tomato, corn, potato, grape, and more — then serves predictions through a clean Flask web interface with a live confidence meter.

---

## ✨ Features

- 🔍 **Image-based disease classification** across 28 plant/leaf classes
- 🧠 Powered by a fine-tuned **EfficientNet-B3** CNN (PyTorch)
- ⚡ Simple drag-and-drop style upload via a Flask web UI
- 📊 Animated confidence score with color-coded certainty (high / medium / low)
- 📄 One-click downloadable result summary report
- 💻 Lightweight, easy to run locally — no GPU required for inference

---

## 🖼️ Preview

| Upload Page | Prediction Result |
|---|---|
| Simple form to upload a leaf image | Card-based UI showing prediction + confidence bar |

---

## 🏗️ Tech Stack

| Layer | Technology |
|---|---|
| Model | PyTorch, TorchVision (EfficientNet-B3) |
| Backend | Flask (Python) |
| Frontend | HTML, CSS (Jinja templates) |
| Dataset | [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) |

---

## 📁 Project Structure

```
AgroVision/
├── app.py                  # Flask app: routes, model loading, inference
├── model/
│   └── plant_disease_model.pth   # Trained EfficientNet-B3 weights
├── templates/
│   ├── index.html           # Upload page
│   └── result.html          # Prediction result page
├── static/
│   ├── style.css             # Base styling
│   └── uploads/              # Uploaded images (created at runtime)
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/zakriya00/AgroVision.git
cd AgroVision
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install flask torch torchvision pillow werkzeug
```

> 💡 Tip: run `pip freeze > requirements.txt` after installing so others can use `pip install -r requirements.txt`.

### 4. Add the trained model

Place `plant_disease_model.pth` inside a `model/` folder at the project root:

```
AgroVision/model/plant_disease_model.pth
```

### 5. Run the app

```bash
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

---

## 🧪 How It Works

1. User uploads a leaf image through the home page.
2. The image is resized to `224x224`, normalized, and converted to a tensor.
3. The EfficientNet-B3 model runs inference and outputs class probabilities via softmax.
4. The predicted class and confidence score are rendered on a results page with a live progress bar.

---

## 🌱 Supported Classes

<details>
<summary>Click to expand the full list of 28 classes</summary>

- Apple Scab Leaf
- Apple leaf
- Apple rust leaf
- Bell pepper leaf
- Bell pepper leaf spot
- Blueberry leaf
- Cherry leaf
- Corn Gray leaf spot
- Corn leaf blight
- Corn rust leaf
- Peach leaf
- Potato leaf early blight
- Potato leaf late blight
- Raspberry leaf
- Soyabean leaf
- Squash Powdery mildew leaf
- Strawberry leaf
- Tomato Early blight leaf
- Tomato Septoria leaf spot
- Tomato leaf
- Tomato leaf bacterial spot
- Tomato leaf late blight
- Tomato leaf mosaic virus
- Tomato leaf yellow virus
- Tomato mold leaf
- Tomato two spotted spider mites leaf
- Grape leaf
- Grape leaf black rot

</details>

---

## 📌 Roadmap / Ideas for Improvement

- [ ] Add a `requirements.txt` for one-command setup
- [ ] Deploy live demo (Render / Railway / HuggingFace Spaces)
- [ ] Add treatment/remedy suggestions per disease class
- [ ] Support batch image uploads
- [ ] Add unit tests for the inference pipeline

---

## 👥 Contributors

Built as a final-year B.E. project by a 6-member team.

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

<p align="center">Made with 🌱 and PyTorch</p>
