import numpy as np
import joblib
from flask import Flask, request, render_template_string
from PIL import Image

app = Flask(__name__)
model = joblib.load('savedmodel.pth')

# HTML Template
HTML = """
<!doctype html>
<html>
<body>
    <h1>Olivetti Faces Predictor</h1>
    <form method="POST" enctype="multipart/form-data">
        <input type="file" name="file">
        <input type="submit" value="Predict">
    </form>
    {% if prediction %}
        <h2>Predicted Class: {{ prediction }}</h2>
    {% endif %}
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    prediction = None
    if request.method == 'POST':
        file = request.files['file']
        if file:
            img = Image.open(file).convert('L')
            img = img.resize((64, 64))
            img_data = np.array(img).reshape(1, -1)
            pred = model.predict(img_data)
            prediction = int(pred[0])
            
    return render_template_string(HTML, prediction=prediction)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
