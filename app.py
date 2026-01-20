# app.py

from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load the model
# Using absolute path to ensure it finds the model file
base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, 'model', 'house_price_model.pkl')

with open(model_path, 'rb') as f:
    model = pickle.load(f)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        try:
            # Get data from form
            overall_qual = int(request.form['OverallQual'])
            gr_liv_area = int(request.form['GrLivArea'])
            total_bsmt_sf = int(request.form['TotalBsmtSF'])
            garage_cars = int(request.form['GarageCars'])
            full_bath = int(request.form['FullBath'])
            year_built = int(request.form['YearBuilt'])

            # Create input array
            input_data = np.array([[overall_qual, gr_liv_area, total_bsmt_sf, garage_cars, full_bath, year_built]])

            # Predict
            pred_value = model.predict(input_data)[0]
            prediction = f"${pred_value:,.2f}"
        
        except Exception as e:
            prediction = f"Error: {e}"

    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)