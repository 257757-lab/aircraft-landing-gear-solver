# ✈️ Aircraft Landing Gear Solver

Interactive Streamlit app for **Prob. C5–3** (R. C. Hibbeler, *Statics*).

## The answer in brief
- Three non-collinear wheels give stable support with determinate reactions.
- A tail wheel would hinder takeoff rotation and add weight, drag and cost.
- Side view with a tail wheel: unknowns `N_N, N_M, N_T` (3), useful equations
  `ΣFy = 0, ΣM = 0` (2) → statically indeterminate to the first degree.

## Features
Side-view free-body diagram (PNG download) · family of valid solutions ·
3D vertical-reaction solver with rank check (CSV download) · theory page

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push these files to a GitHub repository.
2. Open https://share.streamlit.io and sign in with GitHub.
3. Create an app, choose the repository and branch, set the main file to `app.py`, and deploy.
