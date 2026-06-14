from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import os

app = Flask(__name__)
model = load_model("digit_cnn_model.h5")

def prepare_image(img_path):
    img = Image.open(img_path).convert('L')
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    img = np.array(img)
    
    if np.mean(img) > 127:
        img = 255 - img

    img = img / 255.0
    print("Mean pixel value:", np.mean(img))
    img = img.reshape(1, 28, 28, 1)

    return img

@app.route('/', methods=['GET', 'POST'])
def index():

    prediction = None

    if request.method == 'POST':

        file = request.files['file']

        if file:
            filepath = os.path.join("static", "uploaded.png")
            file.save(filepath)

            img = prepare_image(filepath)

            pred = model.predict(img)
            prediction = int(np.argmax(pred))

    return render_template('index.html', prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)
