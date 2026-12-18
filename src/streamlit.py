
import streamlit as st
import requests
import time

st.set_page_config(
    page_title="Context-Aware Neural Recommendation Engine",
    page_icon="🛍️",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000"

st.title("🛍️ Context-Aware Neural Recommendation Engine")
st.caption("AI-Powered Personalized Recommendations using TensorFlow Recommenders • Redis • FAISS • FastAPI")

with st.sidebar:
    st.header("Recommendation")
    customer_id = st.text_input("Customer ID", placeholder="Enter customer ID")
    st.divider()
    st.success("Backend Ready")
    st.markdown("""
**Pipeline**

Customer ID

⬇️ Redis

⬇️ User Embedding

⬇️ FAISS Search

⬇️ Article Lookup

⬇️ Personalized Results
""")

c1,c2,c3,c4 = st.columns(4)
c1.metric("Customers","1.3M+")
c2.metric("Articles","105K+")
c3.metric("Model","Two-Tower")
c4.metric("Vector Search","FAISS")

st.divider()

if st.button("🚀 Generate Recommendations", use_container_width=True):
    if not customer_id.strip():
        st.warning("Please enter a Customer ID.")
        st.stop()

    try:
        with st.spinner("Generating recommendations..."):
            start = time.perf_counter()
            response = requests.get(f"{API_URL}/recommend/{customer_id}", timeout=30)
            elapsed = (time.perf_counter() - start) * 1000

        if response.status_code != 200:
            detail = response.json().get("detail","Unknown error")
            st.error(detail)
            st.stop()

        data = response.json()
        recs = data.get("recommendations", [])

        st.success("Recommendations generated successfully!")

        m1,m2,m3 = st.columns(3)
        m1.metric("Customer", data["customer_id"])
        m2.metric("Recommendations", len(recs))
        m3.metric("Latency", f"{elapsed:.0f} ms")

        st.divider()

        if not recs:
            st.info("No recommendations available.")
        else:
            for i, p in enumerate(recs, start=1):
                icon = "🥇" if i==1 else "🥈" if i==2 else "🥉" if i==3 else "⭐"

                with st.container(border=True):
                    h1,h2 = st.columns([5,1])
                    with h1:
                        st.subheader(f"{icon} {p['product_name']}")
                    with h2:
                        st.success(f"#{i}")

                    left,right = st.columns(2)

                    with left:
                        st.markdown(f"**🆔 Article ID**\n\n`{p['article_id']}`")
                        st.markdown(f"**🏷️ Product Type**\n\n{p['product_type']}")
                        st.markdown(f"**📦 Product Group**\n\n{p['product_group']}")
                        st.markdown("**🤖 AI Status**\n\n🟢 Recommended")

                    with right:
                        st.markdown(f"**🎨 Colour**\n\n{p['colour']}")
                        st.markdown(f"**✨ Appearance**\n\n{p['graphical_appearance']}")
                        st.markdown(f"**🧵 Garment Group**\n\n{p['garment_group']}")
                        st.markdown(f"**🏢 Department**\n\n{p['department']}")

                    st.info(
                        f"**Recommendation Summary**\n\n"
                        f"This item belongs to the **{p['department']}** department and "
                        f"is categorized as **{p['product_type']}** in the "
                        f"**{p['product_group']}** group. "
                        f"It features **{p['graphical_appearance']}** styling with "
                        f"**{p['colour']}** colour."
                    )

                    with st.expander("📄 Complete Product Metadata"):
                        st.json(p)

    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to FastAPI. Make sure the server is running.")
    except Exception as e:
        st.exception(e)

st.divider()
st.subheader("System Architecture")
st.code("""
Customer ID
     │
     ▼
Redis Feature Store
     │
     ▼
User Embedding
     │
     ▼
FAISS ANN Search
     │
     ▼
Article Metadata
     │
     ▼
Top Recommendations
""", language="text")

st.subheader("Technology Stack")
t1,t2,t3,t4 = st.columns(4)
t1.info("🧠 TensorFlow\n\nTwo-Tower")
t2.info("⚡ Redis\n\nFeature Store")
t3.info("🔍 FAISS\n\nANN Search")
t4.info("🚀 FastAPI\n\nREST API")

st.caption("Built with Streamlit • FastAPI • Redis • FAISS • TensorFlow Recommenders")
