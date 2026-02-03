import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from flask import Flask, request, render_template
from class_names import class_names

app = Flask(__name__)

model = tf.keras.models.load_model("DenseNet121_best_model.keras")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    img_file = request.files['image']
    img_path = "uploaded.jpg"
    img_file.save(img_path)

    img = image.load_img(img_path, target_size=(224, 224))
    img = image.img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    result = class_names[np.argmax(prediction)]

    return f"Predicted Skin Disease: {result}"

if __name__ == "__main__":
    app.run(debug=True)
