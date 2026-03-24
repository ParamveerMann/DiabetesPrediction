import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

diabetes_dataset = pd.read_csv('data/Diabetes.csv')

diabetes_dataset.columns = diabetes_dataset.columns.str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)

diabetes_dataset['class variable'] = diabetes_dataset['class variable'].str.strip().map({'YES':1,'NO':0})

X = diabetes_dataset.drop(columns = 'class variable')
Y= diabetes_dataset['class variable']

scaler = StandardScaler()
scaler.fit(X)
standardized_data = scaler.transform(X)
X = standardized_data

X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size = 0.2, stratify=Y, random_state=2)

model = RandomForestClassifier()

model.fit(X_train, Y_train)

pickle.dump(model, open('models/model.pkl', 'wb'))
pickle.dump(scaler, open('models/scaler.pkl', 'wb'))

print("Model trained and saved!")
