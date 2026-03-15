import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression

df = pd.read_csv('wine_quality.csv')
#print(df.head())

X = df[["fixed acidity", "volatile acidity", "citric acid", "residual sugar", "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density", "pH", "sulphates", "alcohol"]]
y = df[["quality"]]
#print(y)

model = LinearRegression()
model.fit(X, y)

#pred = model.predict([[7.4,0.7,0.0,1.9,0.076,11.0,34.0,0.9978,3.51,0.56,9.4]])
#print(pred)

fh = open('trained_model.pkl', 'wb')
pickle.dump(model, fh)
fh.close()

