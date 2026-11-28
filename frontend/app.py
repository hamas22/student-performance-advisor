#!/usr/bin/env python3
"""Streamlit Frontend for Student Performance Advisor."""
from pathlib import Path
import streamlit as st
import requests
import pandas as pd
import json
from datetime import datetime

# Page config
st.set_page_config(
    page_title="Student Performance Advisor",
    page_icon="🎓",
    layout="wide"
)

# Sidebar
st.sidebar.title("🎓 Student Advisor")
st.sidebar.markdown("---")

menu = ["🏠 Home", "📊 Analytics", "🔮 Predict", "💡 Recommendations", "📚 Resources", "🤖 AI Academic Advisor"]
choice = st.sidebar.selectbox("Menu", menu)

# Backend URL
BASE_URL = "http://localhost:5001"

if choice == "🏠 Home":
    st.title("Student Performance Advisor")
    st.markdown("""
    Welcome to the Student Performance Advisor system! 
    
    This AI-powered platform helps predict student academic performance and provides personalized recommendations.
    
    ### Features:
    - **Grade Prediction**: Predict student pass/fail based on academic history
    - **Risk Assessment**: Identify students at risk of poor performance
    - **Personalized Recommendations**: Tailored academic advice
    - **Graph Analysis**: Explore student relationships and patterns
    """)

elif choice == "📊 Analytics":
    st.title("📊 Student Analytics Dashboard")
    
    @st.cache_data
    def load_data():
        """Load and merge data from 7 CSV files."""
        DATA_DIR = Path(__file__).resolve().parent.parent / "data"
        
        # Load all 7 CSV files
        student_info = pd.read_csv(DATA_DIR / "studentInfo.csv")
        student_assessment = pd.read_csv(DATA_DIR / "studentAssessment.csv")
        assessments = pd.read_csv(DATA_DIR / "assessments.csv")
        courses = pd.read_csv(DATA_DIR / "courses.csv")
        student_registration = pd.read_csv(DATA_DIR / "studentRegistration.csv")
        vle = pd.read_csv(DATA_DIR / "vle.csv")
        student_vle = pd.read_csv(DATA_DIR / "studentVle.csv")
        
        st.sidebar.success(f"Loaded {len(student_info)} student records")
        
        # Calculate final grade from student assessments
        final_grades = student_assessment.groupby('id_student')['score'].mean().reset_index()
        final_grades.columns = ['id_student', 'final_grade']
        
        # Create target (pass/fail based on score > 0)
        final_grades['target'] = (final_grades['final_grade'] > 0).astype(int)
        
        # Merge with student info
        df = student_info.merge(final_grades, on='id_student', how='inner')
        
        return df
    
    try:
        df = load_data()
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Students", len(df))
        
        with col2:
            pass_rate = (df['target'] == 1).mean() * 100
            st.metric("Pass Rate", f"{pass_rate:.1f}%")
        
        with col3:
            high_performers = (df['target'] == 1).sum()
            st.metric("Students Passing", high_performers)
        
        st.subheader("Pass/Fail Distribution")
        st.bar_chart(df['target'].value_counts().sort_index())
        
    except Exception as e:
        st.error(f"Error loading data: {e}")

elif choice == "🔮 Predict":
    st.title("🔮 Predict Student Performance")
    
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Personal Information")
            gender = st.selectbox("Gender", ["M", "F"])
            region = st.selectbox("Region", ["East Anglian Region", "Scotland", "London", "North West Region", "South East Region", "South West Region", "West Midlands Region", "Yorkshire Region", "Ireland", "Wales"])
            department = st.selectbox("Module", ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH", "III", "JJJ"])
            age_band = st.selectbox("Age Band", ["35-55", "55<=", "0-35"])
            family_size = st.number_input("Family Size", min_value=1, max_value=20, value=4)
            
            marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Widowed"])
            international_student = st.selectbox("International Student", ["No", "Yes"])
            
        with col2:
            st.subheader("Academic Information")
            highest_education = st.selectbox("Highest Education", ["HE Qualification", "A Level", "Lower Than A Level", "Post Graduate Qualification"])
            imd_band = st.selectbox("IMD Band", ["90-100%", "80-90%", "70-80%", "60-70%", "50-60%", "40-50%", "30-40%", "20-30%", "10-20%", "0-10%"])
            num_of_prev_attempts = st.number_input("Previous Attempts", min_value=0, max_value=10, value=0)
            studied_credits = st.number_input("Studied Credits", min_value=0, max_value=300, value=240)
            
            disability = st.selectbox("Disability", ["N", "Y"])
            code_module = st.selectbox("Code Module", ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"])
            code_presentation = st.selectbox("Code Presentation", ["2013J", "2014J", "2013B", "2014B"])
            
            date_registration = st.number_input("Date Registration", value=-159)
            date_unregistration = st.number_input("Date Unregistration", value=0)
        
        submitted = st.form_submit_button("🔮 Predict Final Grade", use_container_width=True)
    
    if submitted:
        student_data = {
            "gender": gender,
            "region": region,
            "highest_education": highest_education,
            "imd_band": imd_band,
            "age_band": age_band,
            "num_of_prev_attempts": num_of_prev_attempts,
            "studied_credits": studied_credits,
            "disability": disability,
            "code_module": code_module,
            "code_presentation": code_presentation,
            "date_registration": date_registration,
            "date_unregistration": date_unregistration
        }
        
        try:
            response = requests.post(
                f"{BASE_URL}/api/predict",
                json={"student_data": student_data},
                timeout=30
            )
            
            if response.ok:
                result = response.json()
                
                st.subheader("Prediction Results")
                st.success(f"Predicted Label: {result['predicted_label']}")
                
                risk = result.get("risk_level", "Unknown")
                if risk == "High":
                    st.error(f"Risk Level: {risk}")
                elif risk == "Medium":
                    st.warning(f"Risk Level: {risk}")
                else:
                    st.success(f"Risk Level: {risk}")
                
                st.info(f"Confidence: {result.get('confidence', 0)*100:.1f}%")
                
            else:
                st.error(response.json().get("error", response.text))
                
        except requests.RequestException as e:
            st.error(f"Prediction API error: {e}")

elif choice == "💡 Recommendations":
    st.title("💡 Get Academic Recommendations")
    
    with st.form("recommendations_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            department = st.selectbox("Department", ["Computer Science", "Engineering", "Business", "Arts", "Medicine", "Law"])
            gpa = st.number_input("Current GPA", min_value=0.0, max_value=4.0, value=3.0)
        
        with col2:
            interests = st.multiselect(
                "Interests",
                ["Programming", "Design", "Business", "Research", "Sports", "Volunteering"]
            )
        
        submitted = st.form_submit_button("Get Recommendations")
    
    # التوصيات تعمل محلياً (لا تحتاج للخادم الخلفي)
    if submitted:
        st.subheader("Recommended Actions:")
        
        if gpa < 2.0:
            st.error("⚠️ High Risk - Immediate intervention needed")
            st.write("✓ Enroll in academic support workshops")
            st.write("✓ Meet with academic advisor weekly")
            st.write("✓ Consider reducing course load")
        elif gpa < 3.0:
            st.warning("⚠️ Medium Risk - Monitor progress closely")
            st.write("✓ Join study groups in your department")
            st.write("✓ Utilize campus tutoring services")
            st.write("✓ Attend all lectures regularly")
        else:
            st.success("✅ Low Risk - Student performing well")
            st.write("✓ Maintain consistent study schedule")
            st.write("✓ Explore advanced courses in your field")
            st.write("✓ Consider mentoring other students")
        
        if interests:
            st.write(f"✓ Explore {', '.join(interests)} related clubs/organizations")
        
        st.write("✓ Form study groups with classmates")
        st.write("✓ Utilize library and online resources")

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
    st.markdown("Powered by Machine Learning, Neo4j Graph Database, ChromaDB, and LangGraph")

elif choice == "🤖 AI Academic Advisor":
    st.title("🤖 AI Academic Advisor")
    st.markdown("Ask me anything about student performance, academic resources, or study strategies!")
    
    # Initialize chat history in session state
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    # Chat input
    with st.form(key='chat_form', clear_on_submit=True):
        user_input = st.text_input("Ask a question:", key='user_input')
        submit_button = st.form_submit_button("Send")
    
    if submit_button and user_input:
        # Show loading indicator
        with st.spinner("Thinking..."):
            import requests
            try:
                response = requests.post(
                    f"{BASE_URL}/api/chat",
                    json={'message': user_input, 'history': st.session_state.chat_history},
                    timeout=30
                )
                
                if response.ok:
                    result = response.json()
                    assistant_response = result.get('response', 'Sorry, I could not generate a response.')
                    
                    # Update chat history
                    st.session_state.chat_history = result.get('history', st.session_state.chat_history)
                else:
                    assistant_response = f"Error: {response.json().get('error', 'Unknown error')}"
                    
            except requests.RequestException as e:
                assistant_response = f"Connection error: {e}"
        
        st.session_state.chat_history.append({'role': 'user', 'content': user_input})
        st.session_state.chat_history.append({'role': 'assistant', 'content': assistant_response})
    
    # Display chat history
    st.markdown("---")
    st.markdown("### Chat History")
    
    for msg in st.session_state.chat_history:
        if msg['role'] == 'user':
            st.markdown(f"**You**: {msg['content']}")
        else:
            st.markdown(f"**Assistant**: {msg['content']}")
    
    # Clear conversation button
    if st.button("Clear Conversation"):
        st.session_state.chat_history = []
        st.rerun()

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("Student Performance Advisor v1.0")
