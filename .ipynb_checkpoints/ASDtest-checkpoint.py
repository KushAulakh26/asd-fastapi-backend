import logging
from enum import Enum

import joblib
import pandas as pd
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, field_validator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ASD Screening Prediction API",
    description=(
        "Processes ASD screening form submissions from asdg5.webflow.io "
        "and returns predictions from pre-trained Logistic Regression models "
        "(one per age group: Toddler, Child, Adolescent, Adult)."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_FILES: dict[str, str] = {
    "Toddler": "logistic_regression_autism_model_toddler.pkl",
    "Child": "logistic_regression_autism_model_child.pkl",
    "Adolescent": "logistic_regression_autism_model_adolescent.pkl",
    "Adult": "logistic_regression_autism_model_adult.pkl",
}

GENDER_COLUMN: dict[str, str] = {
    "Toddler": "Sex_m",
    "Child": "gender_m",
    "Adolescent": "gender_m",
    "Adult": "gender_m",
}

models: dict = {}

for age_group, filename in MODEL_FILES.items():
    try:
        models[age_group] = joblib.load(filename)
        logger.info(f"Loaded model for {age_group}: {filename}")
    except FileNotFoundError as e:
        logger.error(f"Model file not found for {age_group}: {e}")
        raise

try:
    label_encoder = joblib.load("label_encoder.pkl")
    logger.info("Label encoder loaded successfully.")
except FileNotFoundError:
    label_encoder = None
    logger.warning(
        "label_encoder.pkl not found. "
        "Assuming models output human-readable labels directly."
    )

Q_FIELDS: list[str] = (
    [f"QT{i}" for i in range(1, 11)]
    + [f"QC{i}" for i in range(1, 11)]
    + [f"QA{i}" for i in range(1, 11)]
    + [f"Q{i}" for i in range(1, 11)]
)


class GenderEnum(str, Enum):
    male = "m"
    female = "f"


class AgeGroupEnum(str, Enum):
    toddler = "Toddler"
    child = "Child"
    adolescent = "Adolescent"
    adult = "Adult"


class FormData(BaseModel):
    model_config = ConfigDict(
        extra="ignore",
        use_enum_values=True,
    )

    Gender: GenderEnum
    Age_Group: AgeGroupEnum

    QT1: int = 0
    QT2: int = 0
    QT3: int = 0
    QT4: int = 0
    QT5: int = 0
    QT6: int = 0
    QT7: int = 0
    QT8: int = 0
    QT9: int = 0
    QT10: int = 0

    QC1: int = 0
    QC2: int = 0
    QC3: int = 0
    QC4: int = 0
    QC5: int = 0
    QC6: int = 0
    QC7: int = 0
    QC8: int = 0
    QC9: int = 0
    QC10: int = 0

    QA1: int = 0
    QA2: int = 0
    QA3: int = 0
    QA4: int = 0
    QA5: int = 0
    QA6: int = 0
    QA7: int = 0
    QA8: int = 0
    QA9: int = 0
    QA10: int = 0

    Q1: int = 0
    Q2: int = 0
    Q3: int = 0
    Q4: int = 0
    Q5: int = 0
    Q6: int = 0
    Q7: int = 0
    Q8: int = 0
    Q9: int = 0
    Q10: int = 0

    @field_validator(*Q_FIELDS, mode="before")
    @classmethod
    def coerce_empty_to_zero(cls, v):
        if v is None or v == "":
            return 0
        try:
            return int(v)
        except (ValueError, TypeError):
            return 0


class PredictionResponse(BaseModel):
    status: str
    prediction: str
    message: str


def preprocess_input(data: FormData) -> pd.DataFrame:
    age_group = data.Age_Group
    answers: list[int] = []

    if age_group == "Toddler":
        answers = [
            data.QT1, data.QT2, data.QT3, data.QT4, data.QT5,
            data.QT6, data.QT7, data.QT8, data.QT9, data.QT10,
        ]
    elif age_group == "Child":
        answers = [
            data.QC1, data.QC2, data.QC3, data.QC4, data.QC5,
            data.QC6, data.QC7, data.QC8, data.QC9, data.QC10,
        ]
    elif age_group == "Adolescent":
        answers = [
            data.QA1, data.QA2, data.QA3, data.QA4, data.QA5,
            data.QA6, data.QA7, data.QA8, data.QA9, data.QA10,
        ]
    elif age_group == "Adult":
        answers = [
            data.Q1, data.Q2, data.Q3, data.Q4, data.Q5,
            data.Q6, data.Q7, data.Q8, data.Q9, data.Q10,
        ]
    else:
        answers = [0] * 10

    is_male: bool = data.Gender == "m"
    gender_col = GENDER_COLUMN[age_group]

    row: dict = {
        "A1": answers[0],
        "A2": answers[1],
        "A3": answers[2],
        "A4": answers[3],
        "A5": answers[4],
        "A6": answers[5],
        "A7": answers[6],
        "A8": answers[7],
        "A9": answers[8],
        "A10": answers[9],
        gender_col: is_male,
    }

    features = [
        "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9", "A10",
        gender_col,
    ]

    input_df = pd.DataFrame([row])[features]

    logger.info(f"Preprocessed input: {row}")
    return input_df


def run_prediction(data: FormData) -> str:
    age_group = data.Age_Group

    if age_group not in models:
        raise ValueError(f"No model loaded for age group: {age_group}")

    selected_model = models[age_group]
    input_df = preprocess_input(data)

    logger.info(f"Using model for age group: {age_group}")

    prediction = selected_model.predict(input_df)

    if label_encoder is not None:
        predicted_label = label_encoder.inverse_transform(prediction)[0]
    else:
        predicted_label = prediction[0]

    return str(predicted_label)


@app.get("/")
async def root():
    return {
        "message": "Welcome to the ASD Screening Prediction API.",
        "models_loaded": list(models.keys()),
        "usage": {
            "GET  /": "This welcome message",
            "POST /predict": "Submit JSON for a prediction",
            "POST /webhook": "Webflow webhook endpoint",
        },
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: Request):
    try:
        content_type = request.headers.get("content-type", "")
        if "json" in content_type:
            raw_data = await request.json()
        else:
            raw_data = dict(await request.form())

        form_data = FormData(**raw_data)
        predicted_label = run_prediction(form_data)

        return PredictionResponse(
            status="success",
            prediction=predicted_label,
            message=f"The predicted result is: {predicted_label}",
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"/predict error: {exc}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(exc)}",
        )


@app.post("/webhook")
async def webhook(request: Request):
    try:
        body = await request.json()
        logger.info(
            f"Webhook received | triggerType={body.get('triggerType')} | "
            f"form={body.get('payload', {}).get('name')}"
        )

        raw_data: dict = body.get("payload", {}).get("data", {})
        if not raw_data:
            logger.warning("Webhook payload contained no form data.")
            return {
                "status": "error",
                "message": "No form data found in payload.data",
            }

        form_data = FormData(**raw_data)
        logger.info(
            f"Validated → Gender={form_data.Gender}, "
            f"Age_Group={form_data.Age_Group}"
        )

        predicted_label = run_prediction(form_data)

        logger.info(f"Prediction → {predicted_label}")

        return {
            "status": "success",
            "prediction": predicted_label,
            "message": f"The predicted result is: {predicted_label}",
        }

    except Exception as exc:
        logger.error(f"/webhook error: {exc}", exc_info=True)
        return {
            "status": "error",
            "message": f"An error occurred: {str(exc)}",
        }