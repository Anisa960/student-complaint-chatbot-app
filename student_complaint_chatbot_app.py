import os
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Optional ML imports
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

APP_TITLE = "Student Complaint Management Chatbot"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "Datasetprojpowerbi.csv"
DB_PATH = BASE_DIR / "student_complaints.db"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# Styling
# -----------------------------
st.markdown(
    """
    <style>
        .main-title {
            font-size: 38px;
            font-weight: 800;
            color: #1f2937;
            margin-bottom: 0px;
        }
        .subtitle {
            color: #6b7280;
            font-size: 16px;
            margin-top: 0px;
        }
        .metric-card {
            background: #ffffff;
            padding: 18px;
            border-radius: 15px;
            border: 1px solid #e5e7eb;
            box-shadow: 0 2px 12px rgba(0,0,0,0.04);
        }
        .chat-box {
            background: #f9fafb;
            border: 1px solid #e5e7eb;
            border-radius: 14px;
            padding: 16px;
        }
        .success-box {
            background: #ecfdf5;
            border: 1px solid #10b981;
            padding: 14px;
            border-radius: 12px;
            color: #064e3b;
            font-weight: 600;
        }
        .warning-box {
            background: #fffbeb;
            border: 1px solid #f59e0b;
            padding: 14px;
            border-radius: 12px;
            color: #78350f;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Helper functions
# -----------------------------
def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def normalize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Make uploaded/original dataset compatible with this app."""
    df = clean_columns(df)
    rename_map = {
        "Genre": "Category",
        "Reports": "Complaint_Text",
        "Gpa": "GPA",
    }
    df = df.rename(columns=rename_map)

    required_defaults = {
        "Complaint_ID": None,
        "Student_Name": "Dataset Student",
        "Roll_No": "N/A",
        "Department": "N/A",
        "Category": "General",
        "Complaint_Text": "No complaint text provided",
        "Age": np.nan,
        "GPA": np.nan,
        "Year": np.nan,
        "Gender": "Unknown",
        "Nationality": "Unknown",
        "Priority": None,
        "Status": None,
        "Created_At": None,
        "Admin_Remarks": "",
    }

    for col, default in required_defaults.items():
        if col not in df.columns:
            df[col] = default

    # Fill complaint IDs where missing
    df["Complaint_ID"] = df["Complaint_ID"].astype("object")
    missing_id = df["Complaint_ID"].isna() | (df["Complaint_ID"].astype(str).str.strip() == "") | (df["Complaint_ID"].astype(str).str.lower() == "none")
    generated_ids = [f"CMP-{i+1:05d}" for i in range(len(df))]
    df.loc[missing_id, "Complaint_ID"] = np.array(generated_ids, dtype=object)[missing_id.to_numpy()]

    # Fill status and priority
    if df["Status"].isna().all() or (df["Status"].astype(str).str.strip() == "").all():
        statuses = ["Pending", "In Progress", "Resolved"]
        df["Status"] = [statuses[i % 3] for i in range(len(df))]
    else:
        df["Status"] = df["Status"].fillna("Pending").replace("", "Pending")

    df["Priority"] = df["Priority"].apply(lambda x: auto_priority(str(x)) if pd.notna(x) and str(x).strip() else None)
    missing_priority = df["Priority"].isna()
    df.loc[missing_priority, "Priority"] = df.loc[missing_priority, "Complaint_Text"].apply(auto_priority)

    df["Created_At"] = df["Created_At"].fillna(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    df["Admin_Remarks"] = df["Admin_Remarks"].fillna("")

    # Convert numeric columns safely
    for col in ["Age", "GPA", "Year"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    final_cols = [
        "Complaint_ID", "Student_Name", "Roll_No", "Department", "Category",
        "Complaint_Text", "Age", "GPA", "Year", "Gender", "Nationality",
        "Priority", "Status", "Created_At", "Admin_Remarks"
    ]
    return df[final_cols]


def auto_priority(text: str) -> str:
    text = str(text).lower()
    urgent_words = ["harassment", "unsafe", "danger", "medical", "emergency", "threat", "violence", "security", "urgent", "severe"]
    high_words = ["fee", "financial", "exam", "grade", "hostel", "housing", "transport", "missing", "fail", "problem"]
    medium_words = ["delay", "support", "resources", "online", "faculty", "cantine", "food", "internet", "lms"]

    if any(w in text for w in urgent_words):
        return "Urgent"
    if any(w in text for w in high_words):
        return "High"
    if any(w in text for w in medium_words):
        return "Medium"
    return "Low"


def auto_category(text: str, categories: list[str]) -> str:
    """Rule-based fallback category prediction."""
    text_lower = str(text).lower()
    rules = {
        "Academic Support and Resources": ["class", "lecture", "teacher", "course", "assignment", "academic", "library", "resource", "book"],
        "Food and Cantines": ["food", "canteen", "cantine", "cafeteria", "meal", "drink", "hygiene"],
        "Financial Support": ["fee", "fees", "scholarship", "financial", "payment", "installment", "money"],
        "Online learning": ["online", "zoom", "lms", "portal", "internet", "login", "classroom"],
        "Career opportunities": ["career", "job", "internship", "placement", "cv", "resume"],
        "International student experiences": ["visa", "international", "foreign", "nationality", "language"],
        "Athletics and sports": ["sport", "sports", "ground", "gym", "athletic", "match"],
        "Housing and Transportation": ["hostel", "housing", "room", "bus", "transport", "travel", "route"],
        "Health and Well-being Support": ["health", "medical", "doctor", "stress", "mental", "wellbeing", "well-being"],
        "Activities and Travelling": ["trip", "travel", "activity", "event", "tour"],
        "Student Affairs": ["id card", "affair", "administration", "office", "discipline", "certificate"],
    }
    for cat, keywords in rules.items():
        if cat in categories and any(k in text_lower for k in keywords):
            return cat
    return categories[0] if categories else "General"


def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    return conn


def init_db():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS complaints (
            Complaint_ID TEXT PRIMARY KEY,
            Student_Name TEXT,
            Roll_No TEXT,
            Department TEXT,
            Category TEXT,
            Complaint_Text TEXT,
            Age REAL,
            GPA REAL,
            Year REAL,
            Gender TEXT,
            Nationality TEXT,
            Priority TEXT,
            Status TEXT,
            Created_At TEXT,
            Admin_Remarks TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def db_is_empty() -> bool:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM complaints")
    count = cur.fetchone()[0]
    conn.close()
    return count == 0


def load_default_data_if_needed():
    init_db()
    if db_is_empty() and DEFAULT_DATASET.exists():
        df = pd.read_csv(DEFAULT_DATASET)
        df = normalize_dataset(df)
        save_dataframe_to_db(df, replace=True)


def save_dataframe_to_db(df: pd.DataFrame, replace: bool = False):
    conn = get_connection()
    if replace:
        df.to_sql("complaints", conn, if_exists="replace", index=False)
    else:
        df.to_sql("complaints", conn, if_exists="append", index=False)
    conn.close()


def read_complaints() -> pd.DataFrame:
    init_db()
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM complaints", conn)
    conn.close()
    return normalize_dataset(df) if not df.empty else normalize_dataset(pd.DataFrame())


def add_complaint(row: dict):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO complaints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            row["Complaint_ID"], row["Student_Name"], row["Roll_No"], row["Department"],
            row["Category"], row["Complaint_Text"], row["Age"], row["GPA"], row["Year"],
            row["Gender"], row["Nationality"], row["Priority"], row["Status"],
            row["Created_At"], row["Admin_Remarks"],
        ),
    )
    conn.commit()
    conn.close()


def update_complaint(complaint_id: str, status: str, remarks: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "UPDATE complaints SET Status = ?, Admin_Remarks = ? WHERE Complaint_ID = ?",
        (status, remarks, complaint_id),
    )
    conn.commit()
    conn.close()


def delete_complaint(complaint_id: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM complaints WHERE Complaint_ID = ?", (complaint_id,))
    conn.commit()
    conn.close()


def generate_complaint_id(df: pd.DataFrame) -> str:
    today = datetime.now().strftime("%Y%m%d")
    count_today = df["Complaint_ID"].astype(str).str.contains(f"CMP-{today}", regex=False).sum() if not df.empty else 0
    return f"CMP-{today}-{count_today + 1:04d}"


@st.cache_resource(show_spinner=False)
def train_category_model(df: pd.DataFrame):
    model_df = df[["Complaint_Text", "Category"]].dropna()
    model_df = model_df[model_df["Complaint_Text"].astype(str).str.len() > 3]
    if model_df["Category"].nunique() < 2 or len(model_df) < 20:
        return None, None

    X = model_df["Complaint_Text"].astype(str)
    y = model_df["Category"].astype(str)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_features=3000)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        metrics = {
            "accuracy": accuracy_score(y_test, preds),
            "report": classification_report(y_test, preds, output_dict=False, zero_division=0),
            "labels": sorted(y.unique().tolist()),
            "cm": confusion_matrix(y_test, preds, labels=sorted(y.unique().tolist())),
        }
        return pipeline, metrics
    except Exception:
        pipeline.fit(X, y)
        return pipeline, None


def filter_dataframe(df: pd.DataFrame, category, status, priority, search):
    out = df.copy()
    if category != "All":
        out = out[out["Category"] == category]
    if status != "All":
        out = out[out["Status"] == status]
    if priority != "All":
        out = out[out["Priority"] == priority]
    if search:
        search_lower = search.lower()
        out = out[
            out.astype(str).apply(lambda row: row.str.lower().str.contains(search_lower, regex=False).any(), axis=1)
        ]
    return out


# -----------------------------
# App initialization
# -----------------------------
load_default_data_if_needed()
df = read_complaints()
categories = sorted(df["Category"].dropna().astype(str).unique().tolist()) if not df.empty else ["General"]

st.sidebar.title("🎓 Complaint System")
page = st.sidebar.radio(
    "Select Module",
    ["Home", "Student Chatbot", "Admin Dashboard", "Manage Complaints", "ML Category Model", "Dataset"],
)

st.sidebar.markdown("---")
st.sidebar.caption("Developed for Student Complaint Management CCP/FYP")

# -----------------------------
# Home
# -----------------------------
if page == "Home":
    st.markdown(f"<div class='main-title'>{APP_TITLE}</div>", unsafe_allow_html=True)
    st.markdown(
        "<p class='subtitle'>A Python + Streamlit based interactive chatbot and admin dashboard for saving, tracking, and managing student complaints.</p>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Complaints", len(df))
    c2.metric("Pending", int((df["Status"] == "Pending").sum()))
    c3.metric("In Progress", int((df["Status"] == "In Progress").sum()))
    c4.metric("Resolved", int((df["Status"] == "Resolved").sum()))

    st.markdown("### Project Modules")
    st.write(
        "This system allows students to submit complaints through a chatbot-style form. "
        "Every complaint is saved with a unique complaint ID. Admin can view, filter, update, delete, and export records. "
        "The dashboard provides category-wise, status-wise, priority-wise, gender-wise, nationality-wise, and academic-year-wise analysis."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Status Overview")
        status_counts = df["Status"].value_counts().reset_index()
        status_counts.columns = ["Status", "Complaints"]
        fig = px.pie(status_counts, names="Status", values="Complaints", hole=0.45)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown("#### Top Complaint Categories")
        cat_counts = df["Category"].value_counts().head(10).reset_index()
        cat_counts.columns = ["Category", "Complaints"]
        fig = px.bar(cat_counts, x="Complaints", y="Category", orientation="h")
        st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# Student Chatbot
# -----------------------------
elif page == "Student Chatbot":
    st.markdown("<div class='main-title'>🤖 Student Complaint Chatbot</div>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Submit your complaint and receive a tracking ID instantly.</p>", unsafe_allow_html=True)

    model, _ = train_category_model(df)

    with st.container():
        st.markdown("<div class='chat-box'>", unsafe_allow_html=True)
        st.write("**Bot:** Hello student! Please fill the details below and write your complaint. I will save it and generate your complaint ID.")
        st.markdown("</div>", unsafe_allow_html=True)

    with st.form("complaint_form", clear_on_submit=False):
        col1, col2, col3 = st.columns(3)
        student_name = col1.text_input("Student Name", placeholder="Enter your name")
        roll_no = col2.text_input("Roll Number / Student ID", placeholder="Example: BSCS-001")
        department = col3.text_input("Department", placeholder="Example: Computer Science")

        col4, col5, col6 = st.columns(3)
        age = col4.number_input("Age", min_value=15, max_value=70, value=21)
        gpa = col5.number_input("GPA", min_value=0.0, max_value=5.0, value=3.0, step=0.01)
        year = col6.selectbox("Study Year", [1, 2, 3, 4, 5])

        col7, col8 = st.columns(2)
        gender = col7.selectbox("Gender", sorted(df["Gender"].dropna().astype(str).unique().tolist()) or ["Female", "Male"])
        nationality = col8.text_input("Nationality", value="Pakistan")

        complaint_text = st.text_area("Write your complaint", height=140, placeholder="Example: The LMS portal is not working and I cannot submit my assignment.")

        prediction_mode = st.radio("Category Selection", ["Auto Detect Category", "Select Manually"], horizontal=True)
        manual_category = st.selectbox("Manual Category", categories) if prediction_mode == "Select Manually" else None

        submitted = st.form_submit_button("Submit Complaint")

    if submitted:
        if not student_name.strip() or not roll_no.strip() or not complaint_text.strip():
            st.error("Please enter Student Name, Roll Number, and Complaint Text.")
        else:
            if prediction_mode == "Auto Detect Category":
                if model is not None:
                    category = str(model.predict([complaint_text])[0])
                else:
                    category = auto_category(complaint_text, categories)
            else:
                category = manual_category

            priority = auto_priority(complaint_text + " " + category)
            complaint_id = generate_complaint_id(df)
            row = {
                "Complaint_ID": complaint_id,
                "Student_Name": student_name.strip(),
                "Roll_No": roll_no.strip(),
                "Department": department.strip() or "N/A",
                "Category": category,
                "Complaint_Text": complaint_text.strip(),
                "Age": age,
                "GPA": gpa,
                "Year": year,
                "Gender": gender,
                "Nationality": nationality.strip() or "Unknown",
                "Priority": priority,
                "Status": "Pending",
                "Created_At": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Admin_Remarks": "Complaint received. Waiting for admin review.",
            }
            add_complaint(row)
            st.success(f"Complaint submitted successfully! Your Complaint ID is: {complaint_id}")
            st.info(f"Detected Category: {category} | Priority: {priority} | Status: Pending")
            st.balloons()

    st.markdown("---")
    st.markdown("### Track Complaint Status")
    track_id = st.text_input("Enter Complaint ID to Track", placeholder="Example: CMP-20260606-0001")
    if st.button("Track Status"):
        latest_df = read_complaints()
        result = latest_df[latest_df["Complaint_ID"].astype(str).str.lower() == track_id.strip().lower()]
        if result.empty:
            st.error("Complaint ID not found.")
        else:
            r = result.iloc[0]
            st.markdown(
                f"""
                <div class='success-box'>
                Complaint ID: {r['Complaint_ID']}<br>
                Category: {r['Category']}<br>
                Priority: {r['Priority']}<br>
                Current Status: {r['Status']}<br>
                Admin Remarks: {r['Admin_Remarks']}
                </div>
                """,
                unsafe_allow_html=True,
            )

# -----------------------------
# Admin Dashboard
# -----------------------------
elif page == "Admin Dashboard":
    st.markdown("<div class='main-title'>📊 Admin Dashboard</div>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Analyze student complaints and monitor complaint handling progress.</p>", unsafe_allow_html=True)

    df = read_complaints()
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total", len(df))
    col2.metric("Pending", int((df["Status"] == "Pending").sum()))
    col3.metric("In Progress", int((df["Status"] == "In Progress").sum()))
    col4.metric("Resolved", int((df["Status"] == "Resolved").sum()))
    col5.metric("Urgent", int((df["Priority"] == "Urgent").sum()))

    st.markdown("### Filters")
    f1, f2, f3, f4 = st.columns(4)
    category_filter = f1.selectbox("Category", ["All"] + sorted(df["Category"].dropna().astype(str).unique().tolist()))
    status_filter = f2.selectbox("Status", ["All"] + sorted(df["Status"].dropna().astype(str).unique().tolist()))
    priority_filter = f3.selectbox("Priority", ["All"] + ["Low", "Medium", "High", "Urgent"])
    search = f4.text_input("Search")

    filtered = filter_dataframe(df, category_filter, status_filter, priority_filter, search)
    st.write(f"Showing **{len(filtered)}** complaints")

    tab1, tab2, tab3 = st.tabs(["Charts", "Filtered Records", "Export"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            cat_counts = filtered["Category"].value_counts().reset_index()
            cat_counts.columns = ["Category", "Complaints"]
            fig = px.bar(cat_counts, x="Category", y="Complaints", title="Category-wise Complaints")
            fig.update_layout(xaxis_tickangle=-35)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            status_counts = filtered["Status"].value_counts().reset_index()
            status_counts.columns = ["Status", "Complaints"]
            fig = px.pie(status_counts, names="Status", values="Complaints", title="Status-wise Complaints")
            st.plotly_chart(fig, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            priority_counts = filtered["Priority"].value_counts().reset_index()
            priority_counts.columns = ["Priority", "Complaints"]
            fig = px.bar(priority_counts, x="Priority", y="Complaints", title="Priority-wise Complaints")
            st.plotly_chart(fig, use_container_width=True)
        with c4:
            year_counts = filtered["Year"].value_counts().sort_index().reset_index()
            year_counts.columns = ["Year", "Complaints"]
            fig = px.line(year_counts, x="Year", y="Complaints", markers=True, title="Study Year-wise Complaints")
            st.plotly_chart(fig, use_container_width=True)

        c5, c6 = st.columns(2)
        with c5:
            gender_counts = filtered["Gender"].value_counts().reset_index()
            gender_counts.columns = ["Gender", "Complaints"]
            fig = px.pie(gender_counts, names="Gender", values="Complaints", title="Gender-wise Complaints")
            st.plotly_chart(fig, use_container_width=True)
        with c6:
            nat_counts = filtered["Nationality"].value_counts().head(10).reset_index()
            nat_counts.columns = ["Nationality", "Complaints"]
            fig = px.bar(nat_counts, x="Nationality", y="Complaints", title="Nationality-wise Complaints")
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.dataframe(filtered, use_container_width=True, height=450)

    with tab3:
        csv = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Filtered Complaints CSV",
            data=csv,
            file_name="filtered_student_complaints.csv",
            mime="text/csv",
        )

# -----------------------------
# Manage Complaints
# -----------------------------
elif page == "Manage Complaints":
    st.markdown("<div class='main-title'>🛠 Manage Complaints</div>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>Admin can update complaint status, add remarks, or delete records.</p>", unsafe_allow_html=True)

    df = read_complaints()
    if df.empty:
        st.warning("No complaints available.")
    else:
        selected_id = st.selectbox("Select Complaint ID", df["Complaint_ID"].astype(str).tolist())
        selected = df[df["Complaint_ID"].astype(str) == selected_id].iloc[0]

        st.markdown("### Selected Complaint")
        st.write(f"**Student:** {selected['Student_Name']} | **Roll No:** {selected['Roll_No']} | **Department:** {selected['Department']}")
        st.write(f"**Category:** {selected['Category']} | **Priority:** {selected['Priority']} | **Created At:** {selected['Created_At']}")
        st.info(selected["Complaint_Text"])

        new_status = st.selectbox("Update Status", ["Pending", "In Progress", "Resolved", "Rejected"], index=["Pending", "In Progress", "Resolved", "Rejected"].index(selected["Status"]) if selected["Status"] in ["Pending", "In Progress", "Resolved", "Rejected"] else 0)
        new_remarks = st.text_area("Admin Remarks", value=str(selected["Admin_Remarks"]), height=100)

        c1, c2 = st.columns(2)
        if c1.button("Save Update"):
            update_complaint(selected_id, new_status, new_remarks)
            st.success("Complaint updated successfully. Please refresh or change page to view latest data.")
        if c2.button("Delete Complaint"):
            delete_complaint(selected_id)
            st.warning("Complaint deleted successfully. Please refresh or change page to view latest data.")

# -----------------------------
# ML Category Model
# -----------------------------
elif page == "ML Category Model":
    st.markdown("<div class='main-title'>🧠 ML Category Model</div>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>A text classification model predicts the complaint category from complaint text.</p>", unsafe_allow_html=True)

    df = read_complaints()
    model, metrics = train_category_model(df)
    if model is None:
        st.error("Not enough text/category data to train the model.")
    else:
        st.success("Category prediction model is ready.")
        if metrics:
            st.metric("Model Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
            with st.expander("Classification Report"):
                st.text(metrics["report"])

        sample_text = st.text_area("Test a complaint sentence", value="The LMS portal is not working and I cannot submit my assignment.")
        if st.button("Predict Category"):
            pred = model.predict([sample_text])[0]
            priority = auto_priority(sample_text + " " + pred)
            st.success(f"Predicted Category: {pred}")
            st.info(f"Auto Priority: {priority}")

# -----------------------------
# Dataset
# -----------------------------
elif page == "Dataset":
    st.markdown("<div class='main-title'>📁 Dataset</div>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>View, upload, replace, and inspect the complaint dataset.</p>", unsafe_allow_html=True)

    df = read_complaints()
    st.markdown("### Current Dataset Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", len(df))
    c2.metric("Columns", len(df.columns))
    c3.metric("Missing Values", int(df.isna().sum().sum()))
    c4.metric("Duplicate Rows", int(df.duplicated().sum()))

    st.dataframe(df.head(100), use_container_width=True)

    st.markdown("### Upload New Dataset")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        new_df = pd.read_csv(uploaded)
        new_df = normalize_dataset(new_df)
        st.write("Preview after normalization:")
        st.dataframe(new_df.head(), use_container_width=True)
        if st.button("Replace Database with Uploaded Dataset"):
            save_dataframe_to_db(new_df, replace=True)
            st.success("Database replaced successfully. Please refresh the app.")

    st.markdown("### Reset to Original Dataset")
    if st.button("Reset Database"):
        if DEFAULT_DATASET.exists():
            original = pd.read_csv(DEFAULT_DATASET)
            original = normalize_dataset(original)
            save_dataframe_to_db(original, replace=True)
            st.success("Database reset to original dataset successfully. Please refresh the app.")
        else:
            st.error("Original dataset file not found.")
