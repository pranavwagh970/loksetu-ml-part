from __future__ import annotations

from datetime import date, datetime, time
from math import exp, radians, sin, cos, asin, sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import joblib
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "loksetu_combined_training_dataset.csv"
MODEL_PATH = ROOT / "models" / "loksetu_models.joblib"
DUPLICATE_MAX_DISTANCE_KM = 0.1  # 100 metres
DUPLICATE_MAX_TIME_DAYS = 90  # approximately three months


DEPARTMENT_RULES = {
    "solid waste": ("sanitation", "waste management", "garbage", "dumping"),
    "water supply": ("water", "waterworks", "water management"),
    "drainage": ("drainage",),
    "roads": ("road", "roads", "highways", "pothole"),
    "electrical": ("electrical", "electric"),
    "garden and parks": ("park", "garden", "recreation"),
    "traffic": ("traffic", "parking"),
    "public safety": ("public safety",),
    "noise control": ("noise",),
    "community services": ("community", "event management"),
}


def normalize_department(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    for department, keywords in DEPARTMENT_RULES.items():
        if any(keyword in text for keyword in keywords):
            return department
    return "other"


def combine_text(description: str, category: str, secondary_category: str) -> str:
    parts = [description, category, secondary_category]
    return " ".join(str(part or "").strip() for part in parts if str(part or "").strip())


@st.cache_data
def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    frame = pd.read_csv(DATA_PATH).fillna("")
    frame["description"] = frame["description"].astype(str)
    frame["category"] = frame["category"].astype(str)
    frame["secondary_category"] = frame["secondary_category"].astype(str)
    frame["model_text"] = frame.apply(
        lambda row: combine_text(row["description"], row["category"], row["secondary_category"]),
        axis=1,
    )
    frame["reported_ts"] = pd.to_datetime(frame["reported_at"], errors="coerce")
    frame["latitude_num"] = pd.to_numeric(frame["latitude"], errors="coerce")
    frame["longitude_num"] = pd.to_numeric(frame["longitude"], errors="coerce")
    frame["department_target"] = frame["department_label"].map(normalize_department)
    return frame


@st.cache_resource
def train_text_model(frame: pd.DataFrame, target_column: str):
    labeled = frame[frame[target_column].astype(str).str.strip() != ""].copy()
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )
    features = vectorizer.fit_transform(labeled["model_text"])
    model = LogisticRegression(max_iter=2000, class_weight="balanced")
    model.fit(features, labeled[target_column])
    return vectorizer, model, labeled


@st.cache_resource
def build_duplicate_index(frame: pd.DataFrame):
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(frame["model_text"])
    return vectorizer, matrix


def dataset_signature() -> str:
    """Return a lightweight signature so changed data triggers one retraining."""
    stat = DATA_PATH.stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}"


@st.cache_resource
def load_or_train_assets(frame: pd.DataFrame):
    """Load saved ML assets, training and saving them only when needed."""
    signature = dataset_signature()
    if MODEL_PATH.exists():
        try:
            bundle = joblib.load(MODEL_PATH)
            if bundle.get("dataset_signature") == signature:
                return (
                    bundle["priority_vectorizer"],
                    bundle["priority_model"],
                    bundle["priority_rows"],
                    bundle["department_vectorizer"],
                    bundle["department_model"],
                    bundle["department_rows"],
                    bundle["duplicate_vectorizer"],
                    bundle["duplicate_matrix"],
                    False,
                )
        except Exception:
            # A missing or incompatible artifact is safely rebuilt below.
            pass

    priority_vectorizer, priority_model, priority_rows = train_text_model(frame, "priority_label")
    department_vectorizer, department_model, department_rows = train_text_model(frame, "department_target")
    duplicate_vectorizer, duplicate_matrix = build_duplicate_index(frame)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "dataset_signature": signature,
            "priority_vectorizer": priority_vectorizer,
            "priority_model": priority_model,
            "priority_rows": priority_rows,
            "department_vectorizer": department_vectorizer,
            "department_model": department_model,
            "department_rows": department_rows,
            "duplicate_vectorizer": duplicate_vectorizer,
            "duplicate_matrix": duplicate_matrix,
        },
        MODEL_PATH,
        compress=3,
    )
    return (
        priority_vectorizer,
        priority_model,
        priority_rows,
        department_vectorizer,
        department_model,
        department_rows,
        duplicate_vectorizer,
        duplicate_matrix,
        True,
    )


def explain_prediction(vectorizer, model, text: str, prediction: str, limit: int = 5) -> list[str]:
    vector = vectorizer.transform([text])
    feature_names = np.asarray(vectorizer.get_feature_names_out())
    present = vector.toarray()[0]
    classes = list(model.classes_)
    predicted_index = classes.index(prediction)

    if len(classes) == 2:
        coefficients = model.coef_[0]
        if predicted_index == 0:
            coefficients = -coefficients
    else:
        coefficients = model.coef_[predicted_index]

    contributions = present * coefficients
    indexes = np.argsort(contributions)[::-1]
    return [feature_names[index] for index in indexes if contributions[index] > 0][:limit]


def haversine_km(lat1: float, lon1: float, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    earth_radius_km = 6371.0
    lat1_rad = radians(lat1)
    lon1_rad = radians(lon1)
    lat2_rad = np.radians(lat2.astype(float))
    lon2_rad = np.radians(lon2.astype(float))
    delta_lat = lat2_rad - lat1_rad
    delta_lon = lon2_rad - lon1_rad
    value = np.sin(delta_lat / 2) ** 2 + cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2) ** 2
    return 2 * earth_radius_km * np.arcsin(np.sqrt(value.clip(0, 1)))


def duplicate_candidates(
    frame: pd.DataFrame,
    duplicate_vectorizer,
    duplicate_matrix,
    description: str,
    category: str,
    secondary_category: str,
    reported_at: datetime,
    latitude: float | None,
    longitude: float | None,
    limit: int = 5,
) -> pd.DataFrame:
    query_text = combine_text(description, category, secondary_category)
    query_vector = duplicate_vectorizer.transform([query_text])
    text_similarity = (duplicate_matrix @ query_vector.T).toarray().ravel()

    # Reset the index because the distance/time filters remove rows. Keeping
    # the old index can make later Pandas alignment produce empty values.
    scored = frame.copy().reset_index(drop=True)
    scored["text_similarity"] = np.nan_to_num(text_similarity, nan=0.0, posinf=0.0, neginf=0.0)
    exact_text = scored["description"].str.strip().str.casefold().eq(description.strip().casefold())
    scored.loc[exact_text, "text_similarity"] = 1.0

    if latitude is not None and longitude is not None:
        valid_location = scored["latitude_num"].notna() & scored["longitude_num"].notna()
        location_km = pd.Series(np.nan, index=scored.index)
        location_km.loc[valid_location] = haversine_km(
            latitude,
            longitude,
            scored.loc[valid_location, "latitude_num"],
            scored.loc[valid_location, "longitude_num"],
        )
        location_score = np.exp(-location_km / 1.0).fillna(0.0)
        scored["location_km"] = location_km
        # A known complaint location more than 100 metres away cannot be a
        # duplicate for this prototype, regardless of text similarity.
        scored = scored[
            scored["location_km"].notna() & (scored["location_km"] <= DUPLICATE_MAX_DISTANCE_KM)
        ].copy().reset_index(drop=True)

    if pd.notna(reported_at):
        time_difference_days = (scored["reported_ts"] - pd.Timestamp(reported_at)).abs().dt.total_seconds() / 86400
        # Reports more than approximately three months apart are not treated
        # as duplicates for this prototype, regardless of text similarity.
        scored["time_difference_days"] = time_difference_days
        scored = scored[
            scored["time_difference_days"].notna()
            & (scored["time_difference_days"] <= DUPLICATE_MAX_TIME_DAYS)
        ].copy().reset_index(drop=True)

    if scored.empty:
        scored["duplicate_confidence"] = pd.Series(dtype=float)
        scored["reasons"] = pd.Series(dtype=str)
        return scored

    # Build the score on the filtered frame's exact index. This avoids pandas
    # index alignment turning valid values into NaN after filtering.
    score = pd.Series(0.0, index=scored.index)
    total_weight = 0.0

    score = score.add(scored["text_similarity"].fillna(0.0) * 0.60, fill_value=0.0)
    total_weight += 0.60

    if latitude is not None and longitude is not None:
        location_score = np.exp(-scored["location_km"] / 1.0).fillna(0.0)
        score = score.add(location_score * 0.25, fill_value=0.0)
        total_weight += 0.25

    if pd.notna(reported_at):
        time_score = np.exp(-scored["time_difference_days"] / 7.0).fillna(0.0)
        score = score.add(time_score * 0.15, fill_value=0.0)
        total_weight += 0.15

    category_match = scored["category"].str.lower().eq(str(category or "").lower()).astype(float)
    score = score.add(category_match * 0.10, fill_value=0.0)
    total_weight += 0.10

    scored["duplicate_confidence"] = (score / total_weight).fillna(0.0).clip(0, 1)
    scored = scored.sort_values(["duplicate_confidence", "text_similarity"], ascending=False).head(limit)

    def reasons(row: pd.Series) -> str:
        explanation = [f"text similarity {row['text_similarity']:.0%}"]
        if "location_km" in row and pd.notna(row["location_km"]):
            explanation.append(f"{row['location_km']:.2f} km away")
        if "time_difference_days" in row and pd.notna(row["time_difference_days"]):
            explanation.append(f"{row['time_difference_days']:.1f} days apart")
        if str(row["category"]).lower() == str(category or "").lower() and category:
            explanation.append("same category")
        return "; ".join(explanation)

    scored["reasons"] = scored.apply(reasons, axis=1)
    return scored


def parse_optional_float(value: str) -> float | None:
    if not value.strip():
        return None
    try:
        return float(value)
    except ValueError:
        return None


st.set_page_config(page_title="LokSetu ML Demo", page_icon="🏛️", layout="wide")
st.title("LokSetu ML Complaint Assistant")
st.caption("Prototype: priority, department, and possible-duplicate suggestions")

with st.sidebar:
    st.header("Prototype notes")
    st.info(
        "The duplicate value is a similarity confidence, not a guaranteed probability. "
        "An officer should confirm the result."
    )
    st.markdown(
        "The current training data is mixed US and Jharkhand data. "
        "It is suitable for demonstrating the workflow, not for claiming Pune accuracy."
    )
    st.caption("Duplicate candidates are limited to 100 metres and approximately three months apart.")
    st.markdown(f"**Rows loaded:** {len(load_data()):,}")

try:
    data = load_data()
    (
        priority_vectorizer,
        priority_model,
        priority_rows,
        department_vectorizer,
        department_model,
        department_rows,
        duplicate_vectorizer,
        duplicate_matrix,
        models_were_trained,
    ) = load_or_train_assets(data)
except Exception as error:
    st.error(f"Could not load the ML assets: {error}")
    st.stop()

if models_were_trained:
    st.sidebar.success("Models trained and saved for future launches.")
else:
    st.sidebar.success("Saved models loaded; no retraining was needed.")

categories = sorted(value for value in data["category"].dropna().unique() if str(value).strip())
category_options = categories + ["Other / type manually"]

left, right = st.columns([1.3, 1])
with left:
    description = st.text_area(
        "Complaint description",
        placeholder="Example: Large pothole near the school gate causing danger to children",
        height=150,
    )
    category_choice = st.selectbox("Main category", category_options)
    if category_choice == "Other / type manually":
        category = st.text_input("Type category", placeholder="road, water, sanitation...")
    else:
        category = category_choice
    secondary_category = st.text_input("Secondary category (optional)")

with right:
    st.subheader("Optional location and time")
    latitude_text = st.text_input("Latitude", placeholder="18.5204")
    longitude_text = st.text_input("Longitude", placeholder="73.8567")
    reported_date = st.date_input("Reported date", value=date.today())
    reported_time = st.time_input("Reported time", value=time(12, 0))
    st.caption("Location and time improve duplicate suggestions. Leave them blank if unknown.")

analyze = st.button("Analyze complaint", type="primary", use_container_width=True)

if analyze:
    if not description.strip():
        st.warning("Enter a complaint description first.")
        st.stop()

    model_text = combine_text(description, category, secondary_category)
    reported_at = datetime.combine(reported_date, reported_time)
    latitude = parse_optional_float(latitude_text)
    longitude = parse_optional_float(longitude_text)

    if (latitude_text.strip() and latitude is None) or (longitude_text.strip() and longitude is None):
        st.warning("Latitude and longitude must be numbers, or both can be left blank.")
        st.stop()
    if (latitude is None) != (longitude is None):
        st.warning("Enter both latitude and longitude to apply the 100-metre duplicate radius.")
        st.stop()

    priority_vector = priority_vectorizer.transform([model_text])
    priority_probabilities = priority_model.predict_proba(priority_vector)[0]
    priority_order = np.argsort(priority_probabilities)[::-1]
    priority_prediction = str(priority_model.classes_[priority_order[0]])
    priority_confidence = float(priority_probabilities[priority_order[0]])
    priority_reasons = explain_prediction(priority_vectorizer, priority_model, model_text, priority_prediction)

    department_vector = department_vectorizer.transform([model_text])
    department_probabilities = department_model.predict_proba(department_vector)[0]
    department_order = np.argsort(department_probabilities)[::-1]
    department_prediction = str(department_model.classes_[department_order[0]])
    department_confidence = float(department_probabilities[department_order[0]])
    department_reasons = explain_prediction(department_vectorizer, department_model, model_text, department_prediction)

    st.divider()
    result_left, result_middle, result_right = st.columns(3)
    with result_left:
        st.metric("Suggested priority", priority_prediction.title(), f"{priority_confidence:.0%} confidence")
        if priority_reasons:
            st.caption("Text signals: " + ", ".join(priority_reasons))
    with result_middle:
        st.metric("Suggested department", department_prediction.title(), f"{department_confidence:.0%} confidence")
        if department_reasons:
            st.caption("Text signals: " + ", ".join(department_reasons))
    with result_right:
        st.metric("Duplicate candidates", "Searching")
        st.caption("The list below ranks similar complaints for officer review.")

    candidates = duplicate_candidates(
        data,
        duplicate_vectorizer,
        duplicate_matrix,
        description,
        category,
        secondary_category,
        reported_at,
        latitude,
        longitude,
    )
    st.subheader("Possible duplicate complaints")
    st.caption("Scores are similarity confidence. Confirm the result before grouping complaints.")
    if candidates.empty and latitude is not None and longitude is not None:
        st.info("No existing complaint was found within 100 metres and approximately three months of this report.")
    elif candidates.empty:
        st.info("No possible duplicate was found in the available records.")
    else:
        display = candidates[
            ["complaint_id", "duplicate_confidence", "category", "reported_at", "description", "reasons"]
        ].copy()
        display["duplicate_confidence"] = display["duplicate_confidence"].map(lambda value: f"{value:.0%}")
        display["description"] = display["description"].str.slice(0, 180)
        display = display.rename(
            columns={
                "complaint_id": "Complaint",
                "duplicate_confidence": "Confidence",
                "category": "Category",
                "reported_at": "Reported at",
                "description": "Description",
                "reasons": "Why it matched",
            }
        )
        st.dataframe(display, use_container_width=True, hide_index=True)

    with st.expander("Model details"):
        st.write(f"Priority training rows: {len(priority_rows):,}")
        st.write(f"Department training rows: {len(department_rows):,}")
        st.write(
            "Department labels use a small demonstration mapping from the source labels; "
            "they are not yet an official PMC taxonomy."
        )
