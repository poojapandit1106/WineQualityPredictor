from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)
model = pickle.load(open('trained_model.pkl', 'rb'))

@app.route('/', methods=['GET', 'POST'])
def predict_wine_quality_view():
    if request.method == 'GET':
        return render_template('predict_wine.html')
    if request.method == 'POST':
        fa = float(request.form['fixedacidity'])
        va = float(request.form['volatileacidity'])
        ca = float(request.form['citricacid'])
        s = float(request.form['sugar'])
        c = float(request.form['chlorides'])
        fs = float(request.form['freesulfur'])
        ts = float(request.form['totalsulfur'])
        d = float(request.form['density'])
        p = float(request.form['ph'])
        sul = float(request.form['sulphates'])
        alc = float(request.form['alcohol'])
        cons_arr = model.predict([[fa, va, ca, s, c, fs, ts, d, p, sul, alc]])
        arr = np.array([cons_arr])
        cons = np.round(arr.item(),2)
        return render_template('result.html', pred = cons)

if __name__ == '__main__':
    app.run(debug=True)