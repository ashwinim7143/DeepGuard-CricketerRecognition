import os
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image
from deepface import DeepFace

ROOT = Path(__file__).parent
DATASET = ROOT / "dataset"
EXTS = {".jpg", ".jpeg", ".png", ".webp"}

st.set_page_config(page_title="DeepGuard | Cricketer Recognition", page_icon="🏏", layout="wide")
st.markdown("""
<style>
.stApp {background:linear-gradient(135deg,#081426,#102846 55%,#07111f);color:#f4f7fb}
h1,h2,h3 {color:#eaf5ff}
div[data-testid="stMetric"] {background:#142b45;padding:14px;border-radius:12px}
div.stButton>button {background:#0ea5e9;color:white;border:0;border-radius:9px;font-weight:700}
</style>
""", unsafe_allow_html=True)

st.title("🏏 DeepGuard")
st.subheader("AI-Based Cricketer Recognition")
st.write("Upload one cricketer's photo. The app compares it with labeled reference photos in the dataset.")

with st.sidebar:
    st.header("About")
    st.write("Face similarity prototype using DeepFace and the pretrained FaceNet512 model.")
    st.caption("Results depend on the quality and variety of reference photos.")
    st.code("dataset/\\n  Virat_Kohli/\\n    photo1.jpg\\n  Rohit_Sharma/\\n    photo1.jpg")

def get_records():
    result = []
    if DATASET.exists():
        for folder in sorted(DATASET.iterdir()):
            if folder.is_dir() and not folder.name.startswith("."):
                for p in sorted(folder.rglob("*")):
                    if p.is_file() and p.suffix.lower() in EXTS:
                        result.append((folder.name.replace("_", " "), str(p)))
    return result

@st.cache_resource(show_spinner=False)
def build_gallery(records):
    gallery, errors = [], []
    for name, path in records:
        try:
            reps = DeepFace.represent(img_path=path, model_name="Facenet512",
                                      detector_backend="opencv", enforce_detection=True)
            if reps:
                gallery.append((name, path, np.asarray(reps[0]["embedding"], dtype=np.float32)))
        except Exception as e:
            errors.append(f"{Path(path).name}: {str(e)[:120]}")
    return gallery, errors

def cosine_distance(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return 1.0 if denom == 0 else float(1 - np.dot(a, b) / denom)

records = get_records()
st.markdown("### 1. Upload a photo")
uploaded = st.file_uploader("Choose a clear photo with one visible face", type=["jpg","jpeg","png","webp"])

if not records:
    st.warning("Dataset is empty. Add player folders and reference photos inside the `dataset` folder, then upload them to GitHub.")
    st.info("Example: dataset/Virat_Kohli/virat1.jpg and dataset/Rohit_Sharma/rohit1.jpg. Use several clear photos per player.")

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    left, right = st.columns(2)
    with left:
        st.image(image, caption="Uploaded photo", use_container_width=True)
    if st.button("🔍 Recognize Cricketer", type="primary", use_container_width=True, disabled=not records):
        temp = ROOT / "_query_temp.jpg"
        with st.spinner("Analyzing face and comparing reference photos..."):
            image.save(temp, format="JPEG")
            try:
                reps = DeepFace.represent(img_path=str(temp), model_name="Facenet512",
                                          detector_backend="opencv", enforce_detection=True)
                if not reps:
                    st.error("No face detected. Try a clear, front-facing photo.")
                else:
                    query = np.asarray(reps[0]["embedding"], dtype=np.float32)
                    gallery, errors = build_gallery(tuple(records))
                    if not gallery:
                        st.error("No usable reference faces found. Check the dataset photos.")
                    else:
                        ranked = sorted(
                            [(cosine_distance(query, emb), name, path) for name, path, emb in gallery],
                            key=lambda x: x[0]
                        )
                        distance, name, match_path = ranked[0]
                        similarity = max(0, min(100, (1-distance)*100))
                        with right:
                            st.image(match_path, caption=f"Closest reference: {name}", use_container_width=True)
                        st.markdown("### 2. Recognition result")
                        st.success(f"Closest match: **{name}**")
                        st.metric("Embedding similarity (not accuracy)", f"{similarity:.1f}%")
                        if distance > 0.35:
                            st.warning("This match is uncertain. Do not treat it as confirmed identity.")
                        st.caption("Similarity is not a calibrated probability. The system can make mistakes.")
                        st.markdown("### Top 3 closest reference photos")
                        for d, n, p in ranked[:3]:
                            st.write(f"**{n}** — similarity {(1-d)*100:.1f}%")
                        if errors:
                            with st.expander("Reference photos that could not be processed"):
                                for error in errors:
                                    st.write("• " + error)
            except Exception as e:
                st.error("Could not analyze this image. Use a clear photo with one visible face.")
                st.caption(str(e)[:400])
            finally:
                temp.unlink(missing_ok=True)

st.divider()
st.write("**Project:** DeepGuard – Cricketer Recognition | **Technology:** Python, Streamlit, DeepFace, FaceNet512")
st.caption("Use only photos you have permission to use. This student-project demo should not be used for consequential identity decisions.")
