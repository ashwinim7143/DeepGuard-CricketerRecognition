# DeepGuard – Cricketer Recognition

A Streamlit prototype that compares an uploaded face with labeled reference photos using DeepFace's pretrained FaceNet512 embeddings.

## Important
- This app does **not** use `digits_cnn_model(1).keras`; that file is for digit recognition, not cricketer recognition.
- The starter project does not include a cricketer dataset or a custom trained cricketer classifier.
- You must add labeled reference photos under `dataset/` before recognition can work.
- Similarity is not a probability or guaranteed identity.

## 1. Add dataset photos
Create one folder per player and add several clear, varied, permission-cleared photos.

```text
dataset/
  Virat_Kohli/
    virat_01.jpg
    virat_02.jpg
  Rohit_Sharma/
    rohit_01.jpg
    rohit_02.jpg
  MS_Dhoni/
    dhoni_01.jpg
    dhoni_02.jpg
```

## 2. Run locally
Use Python 3.10 or 3.11.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first run may take longer because DeepFace downloads pretrained model weights.

## 3. Deploy
1. Upload these files and your `dataset/` folder to your GitHub repository.
2. Visit https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**.
4. Select your repository, branch `main`, and main file path `app.py`.
5. Deploy.

GitHub Pages only hosts static sites; it cannot run this Python AI application. Use Streamlit Community Cloud.

## Troubleshooting
- If deployment fails, open the app's **Manage app → Logs** and inspect the first dependency/import error.
- If no face is detected, use a clear, front-facing image with one visible face.
- If the dataset is empty, check that the player folders and photos were committed to GitHub.
