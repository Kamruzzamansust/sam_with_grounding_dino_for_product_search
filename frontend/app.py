import base64
import io
import os

import requests
import streamlit as st
from PIL import Image

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Text + Image Product Search", layout="wide")
st.title("Text + Image Product Search")

with st.sidebar:
    api_url = st.text_input("Backend URL", value=BACKEND_URL)
    top_k = st.slider("Top K results per object", min_value=1, max_value=10, value=5)

user_text = st.text_input("What are you looking for? (optional)", placeholder="e.g. I need this type of cup and mug")
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    st.image(Image.open(uploaded_file), caption="Uploaded image", width=300)

if st.button("Search", disabled=uploaded_file is None):
    uploaded_file.seek(0)
    files = {"image": (uploaded_file.name, uploaded_file.read(), uploaded_file.type)}
    data = {"text": user_text or "", "top_k": top_k}

    with st.spinner("Searching..."):
        response = requests.post(f"{api_url}/search", files=files, data=data)

    if response.status_code != 200:
        st.error(f"Request failed: {response.text}")
    else:
        result = response.json()
        st.caption(f"Mode: {result['mode']}")

        for obj in result["objects"]:
            if obj["label"]:
                st.subheader(f"{obj['label']} (score={obj['score']:.2f})")
                if obj.get("cutout_image_base64"):
                    cutout = Image.open(io.BytesIO(base64.b64decode(obj["cutout_image_base64"])))
                    st.image(cutout, caption="SAM cut-out", width=200)
            else:
                st.subheader("Whole image")

            cols = st.columns(len(obj["results"]) or 1)
            for col, item in zip(cols, obj["results"]):
                with col:
                    st.image(f"{api_url}/images/{item['image']}", use_container_width=True)
                    st.write(item["title"])
                    st.write(f"similarity: {item['similarity']}")
