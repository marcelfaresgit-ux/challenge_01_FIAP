from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    tenure_months: int = Field(ge=0, examples=[24])
    monthly_charges: float = Field(ge=0, examples=[89.9])
    total_charges: float = Field(ge=0, examples=[1840.5])
    support_tickets: int = Field(ge=0, examples=[2])
    avg_call_minutes: float = Field(ge=0, examples=[120.0])
    contract_type: str = Field(examples=["Month-to-month"])
    internet_service: str = Field(examples=["Fiber optic"])
    payment_method: str = Field(examples=["Electronic check"])
    paperless_billing: str = Field(examples=["Yes"])


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
