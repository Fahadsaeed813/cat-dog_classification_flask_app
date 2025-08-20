from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

# Load the pretrained model
model_path = os.path.join("model", "cats_and_dogs_small_1.h5")
model = load_model(model_path)

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(150, 150))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    prediction = model.predict(img_array)
    class_label = "Dog" if prediction[0] > 0.5 else "Cat"
    confidence = prediction[0][0] if class_label == "Dog" else 1 - prediction[0][0]
    return class_label, round(confidence * 100, 2)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    if 'image' not in request.files:
        return "No file uploaded", 400

    file = request.files['image']
    if file.filename == '':
        return "No selected file", 400

    file_path = os.path.join('static/uploads', file.filename)
    file.save(file_path)

    label, confidence = predict_image(file_path)
    return render_template('result.html', label=label, confidence=confidence, image_url=file_path)

if __name__ == "__main__":
    app.run(debug=True)
