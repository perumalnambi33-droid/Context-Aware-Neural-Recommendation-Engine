import streamlit as st
import requests

st.set_page_config(
    page_title="Neural Recommendation Engine",
    page_icon="🛍️",
    layout="wide"
)



st.title("🛍️ Context-Aware Neural Recommendation Engine")

st.markdown(
    """
    personalized recommendations system powered by

    **TensorFlow • Redis • FAISS • FastAPI**
    """
)


with st.sidebar:

    st.header("⚙️ Recommendation Settings")

    customer_id = st.text_input(
        "Customer ID"
    )

    top_k = st.slider(
        "Top K Results",
        5,
        20,
        10
    )

    st.markdown("### 🎯 Context Settings")

    day_of_week = st.selectbox(
        "Simulated Day of Week",
        [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday"
        ]
    )

    sales_channel = st.selectbox(
        "Sales Channel Context",
        [
            "Website",
            "Mobile App",
            "Email Campaign",
            "Social Media"
        ]
    )

    device_type = st.selectbox(
        "Device Type",
        [
            "Desktop",
            "Mobile",
            "Tablet"
        ]
    )

    st.markdown("---")

    st.info(
        f"""
        Recommendation Context

        📅 Day: {day_of_week}

        🛒 Channel: {sales_channel}

        📱 Device: {device_type}
        """
    )


    top_k = st.slider(
        "Top K Results",
        5,
        10,
    )

    st.markdown("---")

    st.info(
        """
        Recommendation Pipeline

        User → Redis

        → User Embedding

        → FAISS Search

        → Top-K Articles
        """
    )


c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Users",
    "1.36M"
)

c2.metric(
    "Articles",
    "105K"
)

c3.metric(
    "Model",
    "Two Tower"
)

c4.metric(
    "Vector DB",
    "FAISS"
)

st.divider()


st.subheader("🎯 Active User Context")

c1, c2, c3 = st.columns(3)

c1.info(f"📅 {day_of_week}")
c2.info(f"🛒 {sales_channel}")
c3.info(f"📱 {device_type}")

if st.button("🚀 Generate Recommendations"):

    try:

        response = requests.get(
    f"http://127.0.0.1:8000/recommend/{customer_id}",
    params={
        "day_of_week": day_of_week,
        "sales_channel": sales_channel,
        "device_type": device_type,
        "top_k": top_k
    }
)
        data = response.json()

        st.success(
            "Recommendations Generated Successfully"
        )

        st.subheader(
            f"Recommended Articles for User"
        )

        recommendations = data["recommendations"]

        cols = st.columns(5)

        for i, article in enumerate(recommendations):

            with cols[i % 5]:

                st.markdown(
                    f"""
                    ### Rank #{i+1}

                    **Article ID**

                    `{article}`

                    """
                )

    except Exception as e:

        st.error(
            f"Error: {e}"
        )



st.divider()

st.subheader("System Architecture")

st.code(
"""
Customer ID
    ↓
Redis Feature Store
    ↓
User Embedding
    ↓
FAISS ANN Search
    ↓
Top-K Recommendations
""",
language="text"
)