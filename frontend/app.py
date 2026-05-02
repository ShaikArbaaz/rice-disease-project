from __future__ import annotations

import json
from typing import Any

import requests
import streamlit as st
from PIL import Image


BACKEND_BASE_URL_DEFAULT = "http://127.0.0.1:8000"


def _post_predict(base_url: str, filename: str, file_bytes: bytes, content_type: str) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/predict"
    files = {"file": (filename, file_bytes, content_type)}
    resp = requests.post(url, files=files, timeout=30)
    resp.raise_for_status()
    return resp.json()


st.set_page_config(page_title="Rice Disease Detection System", layout="centered")
st.title("Rice Disease Detection System")

with st.sidebar:
    st.subheader("Settings")
    backend_base_url = st.text_input("Backend URL", value=BACKEND_BASE_URL_DEFAULT)

uploaded = st.file_uploader("Upload a rice leaf image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)
    except Exception:
        st.error("Could not read the uploaded file as an image. Please upload a valid JPG/PNG.")
        st.stop()

    predict_clicked = st.button("Predict", type="primary")

    if predict_clicked:
        with st.spinner("Predicting..."):
            try:
                uploaded.seek(0)
                result = _post_predict(backend_base_url, uploaded.name, uploaded.getvalue(), uploaded.type)
            except requests.exceptions.ConnectionError:
                st.error("Cannot reach backend. Make sure FastAPI is running at the configured URL.")
                st.stop()
            except requests.exceptions.Timeout:
                st.error("Request to backend timed out. Please try again.")
                st.stop()
            except requests.exceptions.HTTPError as exc:
                detail = ""
                try:
                    detail = json.dumps(exc.response.json(), indent=2)
                except Exception:
                    detail = exc.response.text if exc.response is not None else str(exc)
                st.error(f"Backend returned an error:\n\n{detail}")
                st.stop()
            except ValueError:
                st.error("Backend returned a non-JSON response.")
                st.stop()
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")
                st.stop()

        predicted_class = result.get("predicted_class")
        confidence = result.get("confidence")

        if predicted_class is None or confidence is None:
            st.error("Backend response missing expected fields: predicted_class / confidence.")
            st.stop()

        st.success("Prediction complete")
        st.markdown(f"**Predicted class:** `{predicted_class}`")
        try:
            st.markdown(f"**Confidence:** `{float(confidence):.4f}`")
        except Exception:
            st.markdown(f"**Confidence:** `{confidence}`")
else:
    st.info("Upload an image to get started.")
