
import os
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import streamlit.components.v1 as components
import csv
import io

st.set_page_config(
    page_title="Sign Language Recognition",
    page_icon="🤟",
    layout="wide"
)

# Session State
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "sentence" not in st.session_state:
    st.session_state.sentence = ""

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

if "recognized_result" not in st.session_state:
    st.session_state.recognized_result = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DIGIT_MODEL_PATH = os.path.join(BASE_DIR, "digit_cnn_model.keras")
ALPHABET_MODEL_PATH = os.path.join(BASE_DIR, "alphabet_cnn_model.keras")


@st.cache_resource
def load_models():
    digit_model = tf.keras.models.load_model(DIGIT_MODEL_PATH)
    alphabet_model = tf.keras.models.load_model(ALPHABET_MODEL_PATH)
    return digit_model, alphabet_model


# Sidebar Navigation
st.sidebar.title("🤟 Sign Language AI")
st.sidebar.write("Recognition System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Recognition",
        "Sentence Builder",
        "History",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.caption("CNN Based Sign Language Recognition")


# DARK / LIGHT MODE
st.sidebar.divider()
st.sidebar.subheader("🎨 Appearance")

theme = st.sidebar.selectbox(
    "Choose Theme",
    ["Light Mode", "Dark Mode"]
)

if theme == "Dark Mode":

    background = "#0E1117"
    sidebar_background = "#161B22"
    text_color = "#F1F5F9"
    card_background = "#1E293B"
    border_color = "#334155"

else:

    background = "#F8FAFC"
    sidebar_background = "#FFFFFF"
    text_color = "#1E293B"
    card_background = "#FFFFFF"
    border_color = "#E2E8F0"


st.markdown(
    f"""
    <style>

    .stApp {{
        background-color: {background};
        color: {text_color};
    }}

    [data-testid="stSidebar"] {{
        background-color: {sidebar_background};
    }}

    .stApp p,
    .stApp label,
    .stApp h1,
    .stApp h2,
    .stApp h3,
    .stApp h4,
    .stApp li,
    .stApp span {{
        color: {text_color};
    }}

    [data-testid="stMetric"] {{
        background-color: {card_background};
        border: 1px solid {border_color};
        padding: 18px;
        border-radius: 12px;
    }}

    [data-testid="stFileUploader"] {{
        background-color: {card_background};
        border: 1px solid {border_color};
        border-radius: 12px;
        padding: 12px;
    }}

    [data-testid="stDataFrame"] {{
        border: 1px solid {border_color};
        border-radius: 10px;
    }}

    .stButton > button {{
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 600;
    }}

    hr {{
        border-color: {border_color};
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# HOME PAGE
if page == "Home":

    st.title("🤟 Sign Language Recognition System")

    st.write(
        "An AI-powered system that recognizes American Sign Language "
        "alphabets and numbers using Convolutional Neural Networks (CNN)."
    )

    st.divider()

    st.subheader("📊 Dashboard Overview")

    total_predictions = len(st.session_state.prediction_history)

    alphabet_predictions = sum(
        1 for item in st.session_state.prediction_history
        if item["Mode"] == "Alphabet Mode"
    )

    number_predictions = sum(
        1 for item in st.session_state.prediction_history
        if item["Mode"] == "Number Mode"
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Predictions", total_predictions)

    with col2:
        st.metric("Alphabet Predictions", alphabet_predictions)

    with col3:
        st.metric("Number Predictions", number_predictions)

    st.divider()

    st.subheader("Welcome!")

    st.write(
        "This system allows users to upload hand sign images and "
        "recognize the corresponding alphabet or digit."
    )

    st.subheader("System Features")

    col1, col2 = st.columns(2)

    with col1:
        st.info("🔤 Alphabet Recognition\n\nRecognizes A to Z.")
        st.info("📝 Sentence Builder\n\nCombines recognized signs into words.")
        st.info("📋 Prediction History\n\nStores previous predictions.")

    with col2:
        st.info("🔢 Number Recognition\n\nRecognizes digits 0 to 9.")
        st.info("🔊 Voice Output\n\nSpeaks recognized signs and sentences.")
        st.info("📥 CSV Export\n\nDownloads prediction history.")

    st.divider()

    st.subheader("Get Started")

    st.write(
        "Select **Recognition** from the sidebar to upload and "
        "recognize a sign language image."
    )


# RECOGNITION PAGE
elif page == "Recognition":

    st.title("🔍 Sign Recognition")

    st.write("Upload an ASL alphabet or digit image.")

    mode = st.selectbox(
        "Select Recognition Mode",
        ["Alphabet Mode", "Number Mode"]
    )

    uploaded_file = st.file_uploader(
        "Upload Sign Language Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(image, caption="Uploaded Image", width=250)

        if st.button("Recognize Sign", type="primary"):

            try:
                digit_model, alphabet_model = load_models()

                image_resized = image.resize((64, 64))

                image_array = np.array(
                    image_resized,
                    dtype=np.float32
                )

                image_array = image_array / 255.0
                image_array = np.expand_dims(image_array, axis=0)

                if mode == "Alphabet Mode":
                    prediction = alphabet_model.predict(
                        image_array,
                        verbose=0
                    )
                    classes = list("abcdefghijklmnopqrstuvwxyz")

                else:
                    prediction = digit_model.predict(
                        image_array,
                        verbose=0
                    )
                    classes = [str(i) for i in range(10)]

                # Top 3 Predictions
                top_3_indices = np.argsort(
                    prediction[0]
                )[-3:][::-1]

                predicted_index = top_3_indices[0]
                predicted_label = classes[predicted_index]

                confidence = (
                    float(prediction[0][predicted_index]) * 100
                )

                # Store Last Prediction
                st.session_state.last_prediction = {
                    "label": predicted_label.upper(),
                    "mode": mode
                }

                st.session_state.recognized_result = {
                    "label": predicted_label.upper(),
                    "confidence": confidence,
                    "top_3": [
                        {
                            "label": classes[i].upper(),
                            "score": float(prediction[0][i])
                        }
                        for i in top_3_indices
                    ]
                }

                # Prediction History
                st.session_state.prediction_history.append({
                    "Image": uploaded_file.name,
                    "Mode": mode,
                    "Prediction": predicted_label.upper(),
                    "Confidence": f"{confidence:.2f}%"
                })

            except Exception as e:
                st.error(f"Error: {e}")

    # Display Prediction Result
    if st.session_state.recognized_result is not None:

        result = st.session_state.recognized_result

        st.success(f"Predicted Sign: {result['label']}")

        st.write(
            f"Confidence: {result['confidence']:.2f}%"
        )

        st.subheader("🏆 Top 3 Predictions")

        for rank, item in enumerate(result["top_3"], start=1):

            st.write(
                f"{rank}. {item['label']} — "
                f"{item['score'] * 100:.2f}%"
            )

            st.progress(item["score"])

        components.html(
            f"""
            <button onclick="speakResult()"
                style="
                    background-color: #2563eb;
                    color: white;
                    padding: 12px 20px;
                    border: none;
                    border-radius: 8px;
                    font-size: 16px;
                    cursor: pointer;
                ">
                🔊 Speak Result
            </button>

            <script>
                function speakResult() {{
                    const message = new SpeechSynthesisUtterance(
                        "The predicted sign is {result['label']}. "
                        + "Confidence is {result['confidence']:.2f} percent."
                    );

                    message.lang = "en-US";
                    message.rate = 0.9;

                    window.speechSynthesis.cancel();
                    window.speechSynthesis.speak(message);
                }}
            </script>
            """,
            height=65
        )


# SENTENCE BUILDER PAGE
elif page == "Sentence Builder":

    st.title("📝 Sentence Builder")

    st.write(
        "Recognize individual signs and combine them "
        "to create words and sentences."
    )

    if st.session_state.last_prediction is not None:

        last = st.session_state.last_prediction

        st.info(
            f"Last recognized sign: {last['label']} "
            f"({last['mode']})"
        )

        if st.button("➕ Add Recognized Sign"):
            st.session_state.sentence += last["label"]
            st.rerun()

    st.divider()

    st.subheader("Your Sentence")

    if st.session_state.sentence:
        st.markdown(f"## {st.session_state.sentence}")
    else:
        st.info("Your sentence will appear here.")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("Add Space"):
            st.session_state.sentence += " "
            st.rerun()

    with col2:
        if st.button("⌫ Backspace"):
            st.session_state.sentence = (
                st.session_state.sentence[:-1]
            )
            st.rerun()

    with col3:
        if st.button("Clear Sentence"):
            st.session_state.sentence = ""
            st.rerun()

    if st.session_state.sentence.strip():

        sentence_to_speak = st.session_state.sentence

        components.html(
            f"""
            <button onclick="speakSentence()"
                style="
                    background-color: #16a34a;
                    color: white;
                    padding: 12px 20px;
                    border: none;
                    border-radius: 8px;
                    font-size: 16px;
                    cursor: pointer;
                ">
                🔊 Speak Sentence
            </button>

            <script>
                function speakSentence() {{
                    const message = new SpeechSynthesisUtterance(
                        {sentence_to_speak!r}
                    );

                    message.lang = "en-US";
                    message.rate = 0.9;

                    window.speechSynthesis.cancel();
                    window.speechSynthesis.speak(message);
                }}
            </script>
            """,
            height=65
        )


# HISTORY PAGE
elif page == "History":

    st.title("📋 Prediction History")

    if st.session_state.prediction_history:

        history_data = st.session_state.prediction_history

        st.dataframe(
            history_data,
            use_container_width=True
        )

        csv_buffer = io.StringIO()

        writer = csv.DictWriter(
            csv_buffer,
            fieldnames=[
                "Image",
                "Mode",
                "Prediction",
                "Confidence"
            ]
        )

        writer.writeheader()
        writer.writerows(history_data)

        st.download_button(
            label="⬇️ Download Prediction History",
            data=csv_buffer.getvalue(),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

    else:
        st.info("No predictions available yet.")


# ABOUT PROJECT PAGE
elif page == "About Project":

    st.title("ℹ️ About Project")

    st.subheader("Sign Language Recognition System")

    st.write(
        "This project uses Deep Learning and Convolutional Neural "
        "Networks (CNN) to recognize American Sign Language (ASL) "
        "alphabet and digit images."
    )

    st.divider()

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - TensorFlow
    - Keras
    - Convolutional Neural Network (CNN)
    - Streamlit
    - NumPy
    - Pillow
    """)

    st.subheader("Datasets")

    st.write("""
    - ASL Alphabet Dataset
    - Sign Language Digit Dataset
    """)

    st.subheader("Recognition Classes")

    st.write("""
    - Alphabets: A to Z (26 classes)
    - Numbers: 0 to 9 (10 classes)
    """)

    st.subheader("Main Objective")

    st.write(
        "The main objective is to provide an easy-to-use system "
        "that recognizes static hand sign images and converts "
        "recognized signs into readable text and speech."
    )

    st.caption(
        "Developed as an academic Deep Learning project."
    )
