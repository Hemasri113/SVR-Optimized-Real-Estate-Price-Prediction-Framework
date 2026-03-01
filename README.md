# RealEstateIQ — SVR-Optimized Property Price Prediction Platform

RealEstateIQ is an end-to-end machine learning web application that predicts real estate prices using structured property data.  
The system benchmarks multiple regression models and deploys the best-performing Support Vector Regression (SVR) model through a Flask-based web interface for real-time predictions.

---

## 🚀 Project Highlights

- Built a complete ML pipeline using Python, Pandas, NumPy, and Scikit-Learn  
- Trained and evaluated Linear Regression, Random Forest, Gradient Boosting, and SVR  
- Selected SVR based on highest performance (92% accuracy) using R² and MAPE metrics  
- Applied feature scaling and categorical encoding  
- Deployed trained model via Flask web application  
- Enabled real-time house price prediction through user input  

---

## 🧠 Machine Learning Workflow

1. Dataset Loading (`House Price.csv`)
2. Data Cleaning & Preprocessing
3. Feature Encoding (City Encoder)
4. Feature Scaling (StandardScaler)
5. Model Training:
   - Linear Regression  
   - Random Forest  
   - Gradient Boosting  
   - Support Vector Regression (SVR)
6. Model Evaluation using R² Score and MAPE
7. Best Model Selection (SVR)
8. Model Serialization (`model.pkl`)
9. Flask Deployment (`app.py`)

---

## 🛠 Tech Stack

### Programming
- Python

### Libraries
- Pandas  
- NumPy  
- Scikit-Learn  
- Flask  
- Pickle  

### Tools
- VS Code / Jupyter Notebook  
- Git & GitHub  

---

## 📁 Project Structure

```
├── 📁 house prediction
│   ├── 📁 templates
│   │   └── 🌐 index.html
│   ├── ⚙️ .txt
│   ├── 📄 House Price.csv.csv
│   ├── 🐍 app.py
│   ├── 📄 city_encoder.pkl
│   ├── 📄 model.pkl
│   ├── 📄 scaler.pkl
│   └── 🐍 train_model.py
└── 📄 Smart House Price Predictor.pptx
```
