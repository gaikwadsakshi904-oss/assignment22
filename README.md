# ❤️ Heart Disease Prediction System

## 📌 Project Overview

Heart Disease Prediction System is a Machine Learning based application that predicts whether a person is likely to have heart disease based on medical parameters.

This project uses **Logistic Regression** classification algorithm and provides an interactive web interface using **Streamlit** where users can enter patient details and get prediction results instantly.

---

## 🎯 Objectives

- To analyze heart disease dataset using Machine Learning techniques.
- To perform data preprocessing and feature encoding.
- To train a classification model for heart disease prediction.
- To evaluate model performance using different metrics.
- To deploy the trained model using Streamlit.

---

## 📂 Project Structure

```
Heart_Disease_Prediction/
│
├── dataset/
│   └── heart.csv
│
├── models/
│   ├── heart_model.pkl
│   └── columns.pkl
│
├── app.py
│
├── assignment22.py
│
├── requirements.txt
│
└── README.md
```

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit

---

## 📊 Dataset Information

Dataset Used:

**Heart Disease Dataset**

The dataset contains medical information of patients including:

- Age
- Sex
- Chest Pain Type
- Resting Blood Pressure
- Cholesterol
- Fasting Blood Sugar
- Resting ECG
- Maximum Heart Rate
- Exercise Angina
- Oldpeak
- ST Slope
- Heart Disease Status

Target Variable:

```
HeartDisease
```

---

# 🔍 Machine Learning Workflow

## 1. Data Loading

- Loaded heart disease dataset using Pandas.
- Checked dataset structure and information.

## 2. Data Preprocessing

Performed:

- Missing value checking
- Duplicate value removal
- Separation of numerical and categorical features
- One-Hot Encoding for categorical variables

## 3. Model Training

Algorithm Used:

**Logistic Regression**

Steps:

- Split data into training and testing sets.
- Trained Logistic Regression model.
- Generated predictions.

## 4. Model Evaluation

Performance evaluated using:

- Accuracy Score
- Precision Score
- Recall Score
- F1 Score
- Confusion Matrix
- Classification Report

## 5. Model Saving

The trained model and column information are saved using Joblib.

Saved Files:

```
heart_model.pkl
columns.pkl
```

---

# 🌐 Streamlit Application

The project includes a Streamlit web application.

Users can enter:

- Age
- Gender
- Chest Pain Type
- Blood Pressure
- Cholesterol
- Heart Rate
- ECG Details
- Exercise Angina
- ST Slope

The application predicts:

✅ No Heart Disease Detected

or

⚠️ Heart Disease Detected

---

# ▶️ How to Run Project

### Step 1: Install Required Libraries

Open terminal and run:

```
pip install -r requirements.txt
```

---

### Step 2: Train Model

Run:

```
python assignment22.py
```

This will create model files inside the models folder.

---

### Step 3: Run Streamlit Application

Run:

```
streamlit run app.py
```

The application will open in your browser.

---

# 📈 Model Algorithm

## Logistic Regression

Logistic Regression is a supervised machine learning algorithm used for classification problems.

In this project, it classifies patients into:

- 0 → No Heart Disease
- 1 → Heart Disease Present

---

# 📌 Features

✔ User-friendly Streamlit Interface  
✔ Machine Learning Prediction  
✔ Data Preprocessing  
✔ Model Evaluation  
✔ Saved Trained Model  
✔ Real-time Prediction  

---

# 📷 Application Output

The Streamlit application provides:

- Patient input form
- Prediction button
- Result display
- Medical recommendation message

---

# 📚 Libraries Required

```
pandas
numpy
matplotlib
seaborn
scikit-learn
joblib
streamlit
```

---

# 🚀 Future Improvements

- Add more Machine Learning algorithms for comparison.
- Improve prediction accuracy using advanced models.
- Add graphical patient health analysis.
- Deploy application online.

---

# 👩‍💻 Developer

**Sakshi Jairam Gaikwad**  
AIML Student  

Project: Heart Disease Prediction System  
Assignment 22

---

# ✅ Conclusion

The Heart Disease Prediction System successfully applies Machine Learning techniques to predict heart disease risk. Logistic Regression provides an effective classification approach, and the Streamlit application makes the prediction system simple and interactive for users.