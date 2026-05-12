# Drug Review Classification & Recommendation System

## Project Overview
This project uses machine learning to classify patient conditions (Depression, High Blood Pressure, and Type 2 Diabetes) based on drug reviews and recommends suitable drugs.

## Model Performance
- Algorithm: Logistic Regression
- Training Accuracy: 96.56%
- Test Accuracy: 96.84%

## Dataset Features
- drugName: Name of the drug
- condition: Patient condition
- review: Patient written review
- rating: 1-10 satisfaction rating
- date: Date of review
- usefulCount: Number of helpful votes

## Project Structure
- data/ � Raw and processed CSV files
- notebooks/ � Jupyter notebooks for each task
- models/ � Saved trained ML models
- dashboard/ � Streamlit prediction dashboard

## How to Run
### Install dependencies
pip install -r requirements.txt

### Run notebooks in order
jupyter notebook

### Launch dashboard
cd dashboard
streamlit run app.py

## Team Members
- Ts'oloane Ratoko 901017224
- Rethabile Khosi 901017475
- Leseo Mphutlane 901017216
- Nteboheleng Mphapang 901017153
- Noabisoa Maremane 901017201
