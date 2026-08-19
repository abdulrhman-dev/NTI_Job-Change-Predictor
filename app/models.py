"""Pydantic request/response models — validation happens at the API boundary."""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from .schema import (COMPANY_SIZE_MAP, LAST_NEW_JOB_MAP, ONEHOT_CATEGORIES,
                     ORDINAL_CATEGORIES)


class EnrolleeFeatures(BaseModel):
    """One raw row of the HR-analytics dataset.

    All fields are optional — missing values are imputed exactly like training.
    """
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    city: Optional[str] = Field(None, description="Ignored by the model (dropped).")
    city_development_index: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="0.0 – 1.0"
    )
    gender: Optional[Literal["Male", "Female", "Other"]] = None
    relevent_experience: Optional[
        Literal["Has relevent experience", "No relevent experience"]
    ] = None
    enrolled_university: Optional[
        Literal["no_enrollment", "Full time course", "Part time course"]
    ] = None
    education_level: Optional[
        Literal["Primary School", "High School", "Graduate", "Masters", "Phd", "Other"]
    ] = None
    major_discipline: Optional[
        Literal["STEM", "Business Degree", "Arts", "Humanities",
                "No Major", "Other"]
    ] = None
    experience: Optional[str] = Field(
        None, description="'<1', '1'..'20', or '>20'"
    )
    company_size: Optional[str] = Field(
        None, description=f"One of {list(COMPANY_SIZE_MAP.keys())}"
    )
    company_type: Optional[
        Literal["Pvt Ltd", "Funded Startup", "Early Stage Startup",
                "Public Sector", "NGO", "Other"]
    ] = None
    last_new_job: Optional[str] = Field(
        None, description=f"One of {list(LAST_NEW_JOB_MAP.keys())}"
    )
    training_hours: Optional[float] = Field(None, ge=0)


class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="0 = will stay, 1 = looking for a job change")
    label: Literal["stay", "looking_for_job_change"]
    probability_looking_for_job_change: float = Field(..., ge=0.0, le=1.0)
    probability_stay: float = Field(..., ge=0.0, le=1.0)
    threshold: float = 0.5


class BatchRequest(BaseModel):
    items: List[EnrolleeFeatures]


class BatchResponse(BaseModel):
    predictions: List[PredictionResponse]
    count: int


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    n_features: int
    model_metrics: dict


class SchemaResponse(BaseModel):
    ordinal_categories: dict
    onehot_categories: dict
    company_size_options: list
    last_new_job_options: list
    experience_hint: str
    raw_input_columns: list
