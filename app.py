from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# Step 1: Initialize the FastAPI app
app = FastAPI()

# Step 2: Load the saved model and label encoder
model = joblib.load("random_forest_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# Define the features used in the dataset
FEATURES = ['age', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7', 'A8', 'A9', 'A10', 'gender_f', 'gender_m']

# Step 3: Define the input schema
class PredictionInput(BaseModel):
    age: int
    A1: int
    A2: int
    A3: int
    A4: int
    A5: int
    A6: int
    A7: int
    A8: int
    A9: int
    A10: int
    gender: str  # 'f' for female, 'm' for male

# Helper function to preprocess input data
def preprocess_input(data: dict):
    # Convert input data to DataFrame
    input_df = pd.DataFrame([data])
    
    # One-hot encode the gender column
    input_df = pd.get_dummies(input_df, prefix='gender', columns=['gender'])
    
    # Ensure all required columns are present
    for col in FEATURES:
        if col not in input_df.columns:
            input_df[col] = 0  # Add missing columns with default value 0

    # Reorder columns to match the training data
    input_df = input_df[FEATURES]
    return input_df

# Step 4: Define API endpoints
@app.get("/")
def root():
    return {"message": "Welcome to the Autism Prediction API"}

@app.post("/predict")
def predict(input_data: PredictionInput):
    # Preprocess the input data
    input_dict = input_data.dict()
    input_df = preprocess_input(input_dict)
    
    # Make prediction
    prediction = model.predict(input_df)
    predicted_label = label_encoder.inverse_transform(prediction)
    
    return {"prediction": predicted_label[0]}