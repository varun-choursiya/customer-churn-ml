from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from app.predict import predict_churn


app = FastAPI(
    title="Customer Churn Prediction API",
    description="This API is for predicting customer churn system",
    version="1.0"
)

# Input validation schema
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0, le=100)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)

# root endpoint
@app.get("/")
def home():
    return {
        "message": "customer churn prediction API",
        "docs": "/docs"
    }

@app.get("/health")
def health_check():
    return {
        "status":"healthy",
        "model":"Random Forest",
        "model_loaded":True
    }

# prediction endpoint
@app.post("/predict")
def predict(customers: CustomerData):
    try:
        customer_dict = customers.model_dump()

        result = predict_churn(customer_dict)

        return {
            "success": True,
            "prediction": result["churn prediction"],
            "probability": result["churn probability"]
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
