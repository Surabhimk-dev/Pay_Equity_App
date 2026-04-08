import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

st.title("💰 Pay Equity Analytics System")

# Upload dataset
uploaded_file = st.file_uploader("Upload Employee Dataset (CSV)")

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.write(df.head())

    # Rename columns if needed
    df = df.rename(columns={
        'Total Compensation': 'TotalComp',
        'Job Family': 'JobFamily',
        'Total Benefits': 'Benefits'
    })

    # Drop missing
    df = df.dropna()

    # Encode categorical
    le = LabelEncoder()
    df['Gender'] = le.fit_transform(df['Gender'])
    df['JobFamily'] = le.fit_transform(df['JobFamily'])
    df['Department'] = le.fit_transform(df['Department'])

    # Features
    X = df[['Gender', 'JobFamily', 'Department', 'Hours', 'Overtime', 'Benefits']]
    y = df['TotalComp']

    # Train model
    model = RandomForestRegressor()
    model.fit(X, y)

    # Predict salary
    df['PredictedSalary'] = model.predict(X)

    # Fair Compensation Score
    df['FCS'] = df['TotalComp'] / df['PredictedSalary']

    # Classification
    def classify(fcs):
        if fcs < 0.9:
            return "Underpaid"
        elif fcs > 1.1:
            return "Overpaid"
        else:
            return "Equitable"

    df['Status'] = df['FCS'].apply(classify)

    # Recommendation
    def recommend(row):
        if row['FCS'] < 0.9:
            return f"Increase salary by {round((1-row['FCS'])*100,2)}%"
        elif row['FCS'] > 1.1:
            return "Salary is higher than expected"
        else:
            return "Fair salary"

    df['Recommendation'] = df.apply(recommend, axis=1)

    # Show results
    st.subheader("📊 Pay Equity Results")
    st.write(df[['TotalComp', 'PredictedSalary', 'FCS', 'Status', 'Recommendation']])

    # Summary
    st.subheader("📈 Summary")
    st.write(df['Status'].value_counts())

    # Chart
    st.subheader("📊 Distribution")
    st.bar_chart(df['Status'].value_counts())
