import streamlit as st
import pickle
import pandas as pd

st.set_page_config(
    page_title="Mobile Price Prediction",
    page_icon="📱",
    layout="centered"
)

# Load Model
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

data = load_model()

model = data["model"]
encoder = data["encoder"]
features = data["features"]

st.title("📱 Mobile Price Prediction")
st.write("Enter the mobile specifications below.")

# Brand Dropdown
brand_name = st.selectbox(
    "Brand Name",
    sorted(encoder.classes_)
)

# Ratings
ratings = st.slider("Ratings", 1.0, 5.0, 4.0, 0.1)

# RAM
ram = st.selectbox("RAM (GB)", [2, 3, 4, 6, 8, 12, 16])

# ROM
rom = st.selectbox("Storage (GB)", [16, 32, 64, 128, 256, 512])

# Display Size
mobile_size = st.number_input("Display Size (inches)", 4.0, 8.0, 6.5)

# Primary Camera
primary_cam = st.number_input("Primary Camera (MP)", 5, 200, 50)

# Selfie Camera
selfi_cam = st.number_input("Selfie Camera (MP)", 2, 100, 16)

# Battery
battery = st.number_input("Battery Power (mAh)", 1000, 10000, 5000)

if st.button("Predict Price"):

    try:
        brand_encoded = encoder.transform([brand_name])[0]
    except Exception:
        st.error("Brand not found in the trained model.")
        st.stop()

    input_df = pd.DataFrame([{
        "Brand me": brand_encoded,
        "Ratings": ratings,
        "RAM": ram,
        "ROM": rom,
        "Mobile_Size": mobile_size,
        "Primary_Cam": primary_cam,
        "Selfi_Cam": selfi_cam,
        "Battery_Power": battery
    }])

    # Arrange columns in the same order used during training
    input_df = input_df[features]

    prediction = model.predict(input_df)[0]

    st.success(f"Predicted Mobile Price: ₹{prediction:,.2f}")