# Intelligent Maintenance Platform

## Overview

The Intelligent Maintenance Platform is an AI-enabled Predictive Maintenance 4.0 solution developed using the NASA Turbofan Engine Degradation Dataset.

The platform predicts the Remaining Useful Life (RUL) of industrial assets using a deep learning LSTM model and provides AI-generated maintenance recommendations through Large Language Models (LLMs).

The solution combines predictive analytics and generative AI to support maintenance planning, reduce unplanned downtime, and improve operational decision-making.

---

## Key Features

### Predictive Maintenance

* Remaining Useful Life (RUL) prediction using LSTM deep learning model
* Asset health scoring
* Risk assessment and maintenance prioritisation
* Critical asset identification

### AI Maintenance Advisor

* LLM-powered maintenance recommendations
* Maintenance urgency assessment
* Condition assessment summaries
* Operational impact analysis
* Groq (Qwen) integration with OpenAI fallback support

### Interactive Dashboard

* Streamlit web application
* NASA test dataset upload
* Real-time prediction and asset ranking
* Asset health visualisation
* AI-generated maintenance insights

---

## Technology Stack

### Machine Learning

* Python
* Pandas
* NumPy
* Scikit-Learn
* TensorFlow / Keras

### AI / LLM

* Groq API
* Qwen3-32B
* OpenAI API
* GPT-4.1 Mini

### Frontend

* Streamlit

### Version Control

* Git
* GitHub

---

## Project Structure

project/

├── data/

├── models/

│ ├── lstm_final.keras

│ └── scaler.pkl

├── notebooks/

├── outputs/

├── src/

│ ├── prediction_pipeline.py

│ ├── llm_wrapper.py

│ └── llm_advisor.py

├── streamlit_app/

│ └── app.py

├── requirements.txt

└── README.md

---

## System Workflow

1. Upload NASA engine test dataset.
2. Generate Remaining Useful Life (RUL) predictions.
3. Calculate asset health scores and maintenance priorities.
4. Identify high-risk and business-critical assets.
5. Generate AI-powered maintenance recommendations.
6. Present results through the Streamlit dashboard.

---

## Future Enhancements

* Real-time IoT sensor integration
* Predictive maintenance alerts
* Multi-agent maintenance planning using CrewAI
* Work order generation
* Maintenance cost optimisation
* Cloud deployment

---

## Author

Wikum Samaranayake

Capstone Project – Data Science and AI Certification Program
