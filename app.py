
import streamlit as st

from src.predict import load_artifacts, predict_category

# --------------------------------
# Page setup
# --------------------------------
st.set_page_config(page_title="Product Categorizer", page_icon="🛒")

st.title("Intelligent Product Categorization")
st.write(
    "Enter a product title or description. The model will predict one of these "
    "categories: **Books**, **Clothing & Accessories**, **Electronics**, or **Household**."
)


# --------------------------------
# Load model once (cached)
# st.cache_resource keeps the loaded model in memory so it doesn't reload
# every time you click a button.
# --------------------------------
@st.cache_resource
def get_model():
    vectorizer, model, metadata = load_artifacts()
    return vectorizer, model, metadata


try:
    vectorizer, model, metadata = get_model()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

# --------------------------------
# Sidebar: model info
# --------------------------------
with st.sidebar:
    st.header("Model info")
    if metadata:
        st.write("**Model:**", metadata.get("model_name"))
        st.write("**Preprocessing:**", metadata.get("preprocessing"))
        st.write("**N-grams:**", metadata.get("ngram_range"))
        st.write("**Labels:**", ", ".join(metadata.get("labels", [])))
    else:
        st.write("Metadata not found (model can still work).")

# --------------------------------
# Main input
# --------------------------------
examples = [
    "Samsung 55 inch 4K Smart LED TV with Wi-Fi",
    "Men's black leather wallet with 6 card slots",
    "Ceramic coffee mug set of 6, microwave safe",
]

st.subheader("Try it")
example_choice = st.selectbox("Pick an example (optional):", [""] + examples)

default_text = example_choice if example_choice else ""
product_text = st.text_area(
    "Product description",
    value=default_text,
    height=120,
    placeholder="Type a product title/description here...",
)

if st.button("Predict category"):
    if not product_text.strip():
        st.warning("Please enter a product description.")
    else:
        prediction = predict_category(product_text, vectorizer, model)
        st.success(f"Predicted category: {prediction}")

st.caption("Uses the saved Linear SVM + TF-IDF model (CPU only).")