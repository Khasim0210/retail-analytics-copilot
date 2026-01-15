# Retail Analytics Copilot

An industry-style analytics chatbot for retail demand forecasting and anomaly detection.

## 🚀 Features
- Weekly sales trend analysis
- Rolling-mean demand forecasting
- Statistical anomaly detection (mean + 3×std)
- Interactive dashboard with Streamlit
- Chat-based analytics (forecast, anomalies, averages)

## 🧠 Tech Stack
- Python
- Pandas / NumPy
- Matplotlib
- Streamlit
- Parquet (enterprise data format)

## 📊 Data
- Corporación Favorita Grocery Sales dataset (Kaggle)
- 59M+ rows of transaction-level data

## 💡 Example Questions
- "What is the average weekly sales?"
- "Forecast next 4 weeks"
- "Show anomaly weeks"

## ▶️ Run the App
```bash
pip install -r requirements.txt
streamlit run app.py
