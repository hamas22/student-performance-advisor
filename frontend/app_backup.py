
#!/usr/bin/env python3
"""Streamlit Frontend for Student Performance Advisor."""

from pathlib import Path

import streamlit as st
import requests
import pandas as pd

# =========================
# Page Configuration
# =========================
st.set_page_config(
    page_title="Student Performance Advisor",
    page_icon="🎓",
    layout="wide"
)

# =========================
# Configuration
# =========================
BACKEND_URL = "http://127.0.0.1:5001"

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "data" / "dataset.csv"

# =========================
# Sidebar
# =========================
st.sidebar.title("🎓 Student Advisor")
st.sidebar.markdown("---")

menu = [
    "🏠 Home",
    "📊 Analytics",
    "🔮 Predict",
    "💡 Recommendations",
    "📚 Resources"
]

choice = st.sidebar.selectbox("Menu", menu)

# =========================
# Load Dataset
# =========================
@st.cache_data
def load_data():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    if df.empty:
        raise ValueError("The dataset is empty.")

    return df


# =========================
# Home
# =========================
if choice == "🏠 Home":

    st.title("🎓 Student Performance Advisor")

    st.markdown("""
    Welcome to the Student Performance Advisor system!

    This AI-powered platform helps predict student academic
    performance and provides personalized recommendations.

    ### Features:

    - **Grade Prediction:** Predict final grades based on academic history.
    - **Risk Assessment:** Identify students at risk of poor performance.
    - **Personalized Recommendations:** Tailored academic advice.
    - **Graph Analysis:** Explore student relationships and patterns.
    """)

    try:
        response = requests.get(
            f"{BACKEND_URL}/api/health",
            timeout=5
        )

        if response.ok:
            health = response.json()

            st.success("Backend API is connected.")

            if health.get("model_loaded"):
                st.success("Machine Learning model is loaded.")
            else:
                st.warning(
                    "Backend is running, but the ML model is not loaded yet."
                )
        else:
            st.warning("Backend API returned an error.")

    except requests.RequestException:
        st.error("Cannot connect to the Backend API.")


# =========================
# Analytics
# =========================
elif choice == "📊 Analytics":

    st.title("📊 Student Analytics Dashboard")

    try:
        df = load_data()

        st.success(f"Dataset loaded successfully: {len(df)} records")

        if "final_grade" not in df.columns:
            st.error(
                "The dataset does not contain a 'final_grade' column."
            )
            st.write("Available columns:", df.columns.tolist())

        else:
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Total Students",
                    len(df)
                )

            with col2:
                avg_gpa = df["final_grade"].mean()

                st.metric(
                    "Average GPA",
                    f"{avg_gpa:.2f}" if pd.notna(avg_gpa) else "N/A"
                )

            with col3:
                high_performers = (
                    df["final_grade"] >= 3.0
                ).sum()

                st.metric(
                    "High Performers",
                    int(high_performers)
                )

            st.subheader("Grade Distribution")

            st.bar_chart(
                df["final_grade"].value_counts().sort_index()
            )

            st.subheader("Dataset Preview")

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

    except Exception as e:
        st.error(f"Error loading data: {e}")


# =========================
# Prediction
# =========================
elif choice == "🔮 Predict":

    st.title("🔮 Predict Student Performance")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox("Gender", ["M", "F"])

            region = st.selectbox(
                "Region",
                ["North", "South", "East", "West", "Central"]
            )

            department = st.selectbox(
                "Department",
                ["Computer Science", "Engineering", "Business", "Arts"]
            )

            age = st.number_input(
                "Age",
                min_value=16,
                max_value=30,
                value=20
            )

        with col2:
            gpa_sem1 = st.number_input(
                "Semester 1 GPA",
                min_value=0.0,
                max_value=4.0,
                value=3.0
            )

            gpa_sem2 = st.number_input(
                "Semester 2 GPA",
                min_value=0.0,
                max_value=4.0,
                value=3.0
            )

            family_size = st.number_input(
                "Family Size",
                min_value=1,
                max_value=10,
                value=4
            )

        international = st.checkbox("International Student")
        debt = st.checkbox("Has Debt")

        submitted = st.form_submit_button("Predict Grade")

    if submitted:

        student_data = {
            "gender": gender,
            "region": region,
            "department": department,
            "age": age,
            "gpa_sem1": gpa_sem1,
            "gpa_sem2": gpa_sem2,
            "family_size": family_size,
            "international_student": "Yes" if international else "No",
            "debt": "Yes" if debt else "No"
        }

        try:
            response = requests.post(
                f"{BACKEND_URL}/api/predict",
                json={"student_data": student_data},
                timeout=30
            )

            response.raise_for_status()
            result = response.json()

            if "predicted_grade" in result:
                st.subheader("Prediction Results")

                st.success(
                    f"Predicted Final Grade: {result['predicted_grade']:.2f}"
                )

                st.info(
                    f"Risk Level: {result.get('risk_level', 'Not available')}"
                )
            else:
                st.error(result.get("error", result))

        except requests.RequestException as e:
            st.error(f"Prediction API error: {e}")


# =========================
# Recommendations
# =========================
elif choice == "💡 Recommendations":

    st.title("💡 Get Academic Recommendations")

    with st.form("recommendations_form"):

        col1, col2 = st.columns(2)

        with col1:
            department = st.selectbox(
                "Department",
                [
                    "Computer Science",
                    "Engineering",
                    "Business",
                    "Arts",
                    "Medicine",
                    "Law"
                ]
            )

            gpa = st.number_input(
                "Current GPA",
                min_value=0.0,
                max_value=4.0,
                value=3.0
            )

        with col2:
            interests = st.multiselect(
                "Interests",
                [
                    "Programming",
                    "Design",
                    "Business",
                    "Research",
                    "Sports",
                    "Volunteering"
                ]
            )

        submitted = st.form_submit_button("Get Recommendations")

    if submitted:

        try:
            response = requests.post(
                f"{BACKEND_URL}/api/recommendations",
                json={
                    "department": department,
                    "gpa": gpa,
                    "interests": interests
                },
                timeout=30
            )

            response.raise_for_status()
            result = response.json()

            st.subheader("Recommended Actions:")

            recommendations = result.get("recommendations", [])

            if recommendations:
                for rec in recommendations:
                    st.write(f"✓ {rec}")
            else:
                st.info("No recommendations returned by the API.")

        except requests.RequestException as e:

            st.warning(
                f"Backend unavailable. Using local recommendations. Details: {e}"
            )

            if gpa < 2.0:
                st.write("✓ Enroll in academic support workshops")
                st.write("✓ Meet with academic advisor weekly")

            elif gpa < 3.0:
                st.write("✓ Join study groups in your department")
                st.write("✓ Utilize campus tutoring services")

            else:
                st.write("✓ Explore advanced academic opportunities")
                st.write("✓ Participate in research projects")

            st.write("✓ Maintain a consistent study schedule")
            st.write("✓ Attend all lectures and sessions")


# =========================
# Resources
# =========================
elif choice == "📚 Resources":

    st.title("📚 Academic Resources")

    st.markdown("""
    ### Available Resources:

    1. **Study Guides** - Department-specific study materials
    2. **Tutoring Services** - One-on-one academic support
    3. **Career Counseling** - Professional development guidance
    4. **Research Opportunities** - Undergraduate research programs
    5. **Financial Aid** - Scholarship and loan information
    """)

    st.markdown("---")

    st.markdown(
        "Powered by Machine Learning, Neo4j Graph Database, "
        "ChromaDB, and LangGraph"
    )


# =========================
# Footer
# =========================
st.sidebar.markdown("---")
st.sidebar.caption("Student Performance Advisor v1.0")
