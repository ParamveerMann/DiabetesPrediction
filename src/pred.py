import numpy as np
import pickle 

model = pickle.load(open('models/model.pkl','rb'))
scaler = pickle.load(open('models/scaler.pkl','rb'))

def predict_diabetes(data):
    input_array = np.asarray(data).reshape(1,-1)
    scaled =  scaler.transform(input_array)
    prediction = model.predict(scaled)
    return prediction[0]