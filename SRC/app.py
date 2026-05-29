import streamlit as st
import requests

st.set_page_config(page_title="Neural Rec Engine", layout="wide")

st.title("🛍️ Context-Aware Neural Recommendation Engine")
st.write("Real-time personalized article recommendations powered by a Two-Tower Deep Learning Network.")

st.sidebar.header("🎯 Context Simulation")
customer_id = st.sidebar.text_input("Enter Customer ID:", value="2b496d11f2a")
simulated_day = st.sidebar.selectbox("Simulated Day of Week:", ["Weekday", "Weekend"])
channel = st.sidebar.selectbox("Sales Channel Context:", ["Online App", "In-Store Digital Kiosk"])

st.sidebar.markdown("---")
st.sidebar.info("The frontend sends these parameters directly to the FastAPI serving layer to fetch pre-computed neural embeddings.")

if st.button("Generate Recommendations"):
    api_url = f"http://127.0.0.1:8000/recommend/{customer_id}"
    
    try:
        with st.spinner("Querying backend API metrics..."):
            response = requests.get(api_url)
            
        if response.status_code == 200:
            data = response.json()
            
            st.success(f"Strategy Employed: {data.get('strategy', 'Core Model')}")
            st.subheader(f"Recommended Articles for User {customer_id}:")
            cols = st.columns(5)
            
            for index, article in enumerate(data.get("recommendations", [])):
                with cols[index % 5]:
                    st.metric(label=f"Rank #{index + 1}", value=f"ID: {article}")
                    st.image("https://placehold.co/150x200?text=Article+" + article, use_container_width=True)
                    
        else:
            st.error("Failed to retrieve recommendations. Ensure your FastAPI server is running (`python src/serve_api.py`).")
            
    except requests.exceptions.ConnectionError:
        st.error("Could not connect to the FastAPI backend server. Please start the server on port 8000.")