# House Rent Prediction using LSTM Neural Networks (Python)

## 📌 Project Overview

This project builds a deep learning model using **LSTM (Long Short-Term Memory) Neural Networks** to predict house rent prices based on property features and location data. The goal is to capture complex patterns in housing data and generate accurate rent predictions to support data-driven decision-making in the real estate rental market.

---

## 📊 Dataset Description

The dataset contains the following features:

* **Rent** – Target variable (monthly rent)
* **Size** – Area of the property
* **BHK** – Number of bedrooms, hall, and kitchen
* **Floor** – Floor level of the property
* **Area Type** – Type of area (e.g., built-up, carpet)
* **Area Locality** – Location or locality name
* **City** – City of the property
* **Furnishing Status** – Furnished / Semi-furnished / Unfurnished
* **Tenant Status** – Preferred tenant type
* **Bathroom** – Number of bathrooms
* **Point of Contact** – Listing contact type

---

## 🎯 Objectives

* Build an LSTM-based model for rent prediction
* Capture complex relationships between housing features
* Analyze factors influencing rental prices
* Evaluate model performance using regression metrics

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* TensorFlow / Keras
* Scikit-learn
* Pycharm

---

## 🔍 Project Workflow

### 1. Data Preprocessing

* Handling missing values
* Encoding categorical variables
* Normalizing numerical features

### 2. Exploratory Data Analysis (EDA)

* Distribution analysis
* Correlation between features
* Visualization of rent trends

### 3. Feature Engineering

* Converting categorical data into numerical format
* Scaling and reshaping data for LSTM input

### 4. Model Building

* Designing LSTM Neural Network architecture
* Training model on processed dataset
* Optimizing hyperparameters

### 5. Model Evaluation

* Mean Absolute Error (MAE)
* Mean Squared Error (MSE)
* Root Mean Squared Error (RMSE)

### 6. Visualization

* Training vs validation loss plots
* Actual vs predicted rent comparison

---

## 📈 Key Insights

* Location and city significantly impact rent prices
* Furnishing status and property size strongly influence rent
* Number of rooms and bathrooms affects rental value
* LSTM captures non-linear relationships effectively

---

## 🚀 How to Run the Project

1. Clone the repository:

   ```bash
   git clone https://github.com/your-username/house-rent-lstm.git
   ```

2. Navigate to the project directory:

   ```bash
   cd house-rent-lstm
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the notebook:

   ```bash
   jupyter notebook
   ```

---

## 📁 Project Structure

```
House-Rent-LSTM/
│
├── data/
│   └── dataset.csv
│
├── notebooks/
│   └── lstm_model.ipynb
│
├── src/
│   └── model.py
│
├── models/
│   └── trained_model.h5
│
├── visuals/
│   └── plots/
│
├── requirements.txt
└── README.md
```

---

## 📌 Future Improvements

* Compare LSTM with traditional ML models (Linear Regression, Random Forest)
* Hyperparameter tuning for better performance
* Deploy model using Streamlit or Flask
* Add real-time rent prediction interface

---

## 🤝 Contributing

Contributions are welcome! Feel free to fork the repository and submit a pull request.

---

## 📄 License

This project is licensed under the MIT License.

---

## 📬 Contact

For any questions or suggestions, feel free to reach out.
