# Importing The Dependencies 

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score

# Data Collection and Analysis  - PIMA Diabetes Dataset 
diabetes_dataset = pd.read_csv('data/Diabetes.csv') 
pd.set_option('display.max_columns', None)
#number of rows and columns in this dataset
# print(diabetes_dataset.shape)
# for getting the statistical measures of the data
# print(diabetes_dataset.describe())
diabetes_dataset.columns = diabetes_dataset.columns.str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)
diabetes_dataset['class variable'] = diabetes_dataset['class variable'].str.strip()
# separating the data and labels 
X = diabetes_dataset.drop(columns = 'class variable')
Y= diabetes_dataset['class variable']
# Data Standardization
scaler = StandardScaler()
scaler.fit(X)
standardized_data = scaler.transform(X)
X = standardized_data
# Train test split
X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size = 0.2, stratify=Y, random_state=2)
##print(X.shape, X_train.shape, X_test.shape)
# Training the model
classifier = svm.SVC(kernel='linear')
# training the support vector machine classifier
classifier.fit(X_train, Y_train) 
# Model Evaluation
# Accuracy score on the training data
X_train_prediction = classifier.predict(X_train)
training_data_accuracy = accuracy_score(X_train_prediction, Y_train)
##print('Accuracy score of the training data : ', training_data_accuracy )
X_test_prediction = classifier.predict(X_test)
testing_data_accuracy = accuracy_score(X_test_prediction, Y_test) 
##print('Accuracy score of the testing data : ', testing_data_accuracy )
# Making a predictive system
input_data = (2,197,70,45,543,30.5,0.158,53)
# changing the input_data to numpy array
input_data_as_numpy_array = np.asarray(input_data)
# reshape the array as we are predicting for one instance
input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)
# standardized the input data
std_data = scaler.transform(input_data_reshaped)
# print(std_data) 

prediction = classifier.predict(std_data)
print(prediction)

if(prediction[0]==0):
    print('The person is not diabetic')
else:
    print('The person is diabetic')