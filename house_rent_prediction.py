""" House Rent Prediction using Python"""
# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

dataset = pd.read_csv("D:/Data Science/Data Science projects/Machine Learning Projects/Supervised Learning- Classification & Regression/3. House Rent Prediction using LSTM neural network/House_Rent_Dataset.csv")
pd.set_option('display.max_columns',None)
print(dataset.head())

#Check the null values and data type of the dataset
print(dataset.info())

# Count the null values in the dataset
print(dataset.isnull().sum())

# Check the descriptive statistics of the dataset
print(dataset.describe())

# Look at the mean, median, highest, and lowest rent of the houses
print(f"Mean Rent: {dataset.Rent.mean()}")
print(f"Median Rent: {dataset.Rent.median()}")
print(f"Highest Rent: {dataset.Rent.max()}")
print(f"Lowest Rent: {dataset.Rent.min()}")
print(f"Standard Deviation: {dataset.Rent.std()}")

# Now Look at the rent in different cities according to bedrooms, hall, and kitchen.
fig = px.bar(dataset, x="City",
             y="Rent",
             color="BHK",
             title= "Rent in different Cities according to BHK")
fig.show()

# Now Look at the rent in different cities according to Area type.
fig = px.bar(dataset, x="City",
             y="Rent",
             color="Area Type",
             title= "Rent in different Cities according to Area Type")
fig.show()

# Now Look at the rent in different cities according to Furnished Status.
fig = px.bar(dataset, x="City",
             y="Rent",
             color="Furnishing Status",
             title= "Rent in different Cities according to Furnishing Status")
fig.show()

# Now Look at the rent in different cities according to Size.
fig = px.bar(dataset, x="City",
             y="Rent",
             color="Size",
             title= "Rent in different Cities according to Size")
fig.show()

# Now Look at the number of houses available for rent in different cities
cities = dataset["City"].value_counts()
label = cities.index
counts = cities.values
colors = ['gold','lightgreen','lightblue','lightpink']

fig = go.Figure(data=[go.Pie(labels=label, values=counts, hole=0.5)])
fig.update_layout(title_text="Number of houses available for rent")
fig.update_traces(hoverinfo='label+percent', textinfo='value', textfont_size=30,
                  marker=dict(colors=colors, line=dict(color='black', width=3)))
fig.show()

# Now Let’s have a look at the number of houses available for different types of tenants
tenants = dataset["Tenant Preferred"].value_counts()
label = tenants.index
counts = tenants.values
colors = ['lightpink','lightgreen','purple']
fig = go.Figure(data=[go.Pie(labels=label, values=counts, hole=0.5)])
fig.update_layout(title_text="Number of houses available for different tenants")
fig.update_traces(hoverinfo='label+percent', textinfo='value', textfont_size=30,
                  marker=dict(colors=colors, line=dict(color='black', width=3)))
fig.show()

# HOUSE RENT PREDICTION MODEL
## Convert all categorical data into numerical data for predictive model
dataset['City'] = dataset['City'].map({'Kolkata': 4000, 'Mumbai': 5000, 'Chennai': 3000,
                                      'Bangalore': 5600, 'Delhi': 1500, 'Hyderabad':6000})
dataset["Area Type"] = dataset["Area Type"].map({"Super Area": 1,
                                                 "Carpet Area": 2,
                                                 "Built Area": 3})
dataset["Furnishing Status"] = dataset["Furnishing Status"].map({"Unfurnished": 1,
                                                                 "Furnished": 2,
                                                                 "Semi-Furnished": 3})
dataset["Tenant Preferred"] = dataset["Tenant Preferred"].map({"Bachelors" : 1,
                                                               "Bachelors/Family" : 2,
                                                               "Family" : 3})
print(dataset.head(10))
print(dataset.info())

# Splitting the data into training and test set
from sklearn.model_selection import train_test_split
x = np.array(dataset[["BHK","Size","Area Type","City","Furnishing Status", "Tenant Preferred", "Bathroom"]])
y = np.array(dataset[["Rent"]])
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.10, random_state=42)

# let’s train a house rent prediction model using an LSTM neural network model
from keras.models import Sequential
from keras.layers import Dense, LSTM
model = Sequential()
model.add(LSTM(128, return_sequences = True, input_shape = (x_train.shape[1],1)))
model.add(LSTM(64, return_sequences=False))
model.add(Dense(25))
model.add(Dense(1))
print(model.summary())

model.compile(optimizer='adam',loss='mean_squared_error')
model.fit(x_train, y_train, epochs=21, batch_size=1)

# Now here’s how to predict the rent of a housing property using the trained model:

print("Enter House Details to Predict Rent")
a = int(input("Number of BHK: "))
b = int(input("Size of the House: "))
c = int(input("Area Type (Super Area = 1, Carpet Area = 2, Built Area = 3): "))
d = int(input("Pin Code of the City: "))
e = int(input("Furnishing Status of the House (Unfurnished = 0, Semi-Furnished = 1, Furnished = 2): "))
f = int(input("Tenant Type (Bachelors = 1, Bachelors/Family = 2, Only Family = 3): "))
g = int(input("Number of bathrooms: "))
features = np.array([[a, b, c, d, e, f, g]])
print("Predicted House Price = ", model.predict(features))
