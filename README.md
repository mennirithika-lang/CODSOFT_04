# Sales Prediction (Advertising dataset)

This project trains a machine learning regression model to predict **Sales** from:
- **TV** advertising spend
- **Radio** advertising spend
- **Newspaper** advertising spend

It then asks you to input TV/Radio/Newspaper values and prints the predicted Sales.

## Prerequisites
- Python **3.9+**

## Setup & Run (Windows)
Open Command Prompt/PowerShell in this folder and run:

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python sales_prediction.py
```

## What you should see
- Model training status
- Test metrics (MAE and R²)
- Prompts for TV, Radio, Newspaper
- Predicted Sales output

