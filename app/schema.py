"""Allowed values / column definitions — mirrors the notebook exactly."""

# Ordinal (ordered) categoricals — order MUST match the notebook.
ORDINAL_CATEGORIES = {
    "gender":              ["Other", "Female", "Male"],
    "relevent_experience": ["No relevent experience", "Has relevent experience"],
    "enrolled_university": ["no_enrollment", "Part time course", "Full time course"],
    "education_level":     ["Other", "Primary School", "High School",
                            "Graduate", "Masters", "Phd"],
}

# One-hot categoricals (drop='first' in the notebook, so first level is dropped).
ONEHOT_COLUMNS = ["company_type", "major_discipline"]

ONEHOT_CATEGORIES = {
    "company_type": ["Other", "Early Stage Startup", "Funded Startup",
                     "NGO", "Public Sector", "Pvt Ltd"],
    "major_discipline": ["Other", "Arts", "Business Degree", "Humanities",
                         "No Major", "STEM"],
}

# Ranked numeric mappings (identical to the notebook's rank_map dicts).
COMPANY_SIZE_MAP = {
    "<10": 0, "10/49": 1, "50-99": 2, "100-500": 3,
    "500-999": 4, "1000-4999": 5, "5000-9999": 6, "10000+": 7,
}
LAST_NEW_JOB_MAP = {
    "never": 0, "1": 1, "2": 2, "3": 3, "4": 4, ">4": 5,
}
EXPERIENCE_REPLACE = {"<1": 0, ">20": 21}

# Columns the raw payload MUST provide (any of them may be None/null → imputed).
RAW_INPUT_COLUMNS = [
    "city", "city_development_index", "gender", "relevent_experience",
    "enrolled_university", "education_level", "major_discipline",
    "experience", "company_size", "company_type", "last_new_job",
    "training_hours",
]

# Columns actually used by the model AFTER preprocessing (city + enrollee_id dropped).
MODEL_INPUT_COLUMNS = [
    "city_development_index", "gender", "relevent_experience",
    "enrolled_university", "education_level", "experience",
    "company_size", "last_new_job", "training_hours",
    "company_type", "major_discipline",  # → expanded by OneHot
]
