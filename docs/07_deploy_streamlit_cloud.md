# 07 · Deploy the Dashboard on Streamlit Community Cloud

The hosted app runs **`app/dashboard.py`** from your GitHub repository.
Raw data and `models/` are git-ignored, so the app automatically falls back to the small committed **`demo/`** bundle:
the FD001 models plus the NASA FD001 test files, about 12 MB in total. You only push code; nothing needs to be downloaded at runtime.

| File | Why it exists |
|---|---|
| `demo/models/*`, `demo/data/*` | Model artifacts and the demo fleet the hosted app loads |
| `app/requirements.txt` | Slim, **pinned** dependencies for Cloud. Cloud reads the file next to the entrypoint before the root one, so PyTorch, Jupyter etc. aren't installed |
| `packages.txt` | System library `libgomp1` that LightGBM needs |
| `src/make_demo_bundle.py` | Rebuilds `demo/` and re-pins `app/requirements.txt` to your installed versions |

> **Version rule:** pickled scikit-learn and LightGBM models must be loaded with the versions that saved them.
> The committed bundle was built with **Python 3.13**, scikit-learn 1.10.0 and LightGBM 4.7.0 (see `app/requirements.txt` and `demo/README.md`).
> Choose **Python 3.13** in Streamlit's advanced settings, or rebuild the bundle with your own environment (step 2, option B).

---

## Step 1: Check it works locally from the demo bundle
```powershell
cd C:\Projects\turbofan-rul-predictive-maintenance
.\.venv\Scripts\Activate.ps1
streamlit run app/dashboard.py
```
To mimic the cloud (no `models/`, no raw data), temporarily rename `models` to `models_off`.
The sidebar should then say *"Running from the bundled demo artifacts (demo/)"*. Rename it back afterwards.

## Step 2: Decide which bundle to ship
- **Option A (simplest):** keep the committed `demo/` and `app/requirements.txt` as they are, and pick **Python 3.13** in step 5.
- **Option B (your own models):** after running `.\run_pipeline.ps1 FD001` on your PC, rebuild the bundle so the pins match your Python and packages:
  ```powershell
  python -m src.make_demo_bundle FD001
  python --version        # pick this same version in Streamlit Cloud
  ```

## Step 3: Put the project on GitHub
1. Install Git for Windows if needed (https://git-scm.com/download/win), then set your identity once:
   ```powershell
   git config --global user.name "Your Name"
   git config --global user.email "you@example.com"
   ```
2. On https://github.com/new create a repository named **`turbofan-rul-predictive-maintenance`**, **Public**, *without* a README or .gitignore (the project already has both).
3. In PowerShell:
   ```powershell
   cd C:\Projects\turbofan-rul-predictive-maintenance
   git init
   git add .
   git status          # check: no data/raw/*, no models/*.joblib, no .venv; demo/ IS included
   git commit -m "Turbofan RUL predictive maintenance: pipeline, models, dashboard, API"
   git branch -M main
   git remote add origin https://github.com/<your-username>/turbofan-rul-predictive-maintenance.git
   git push -u origin main
   ```
   Git will ask you to sign in to GitHub in the browser the first time.
4. If your repository has a different name or owner, update the "Source code & docs" link near the top of `app/dashboard.py` (search for `github.com`).

## Step 4: Connect Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in **with GitHub**. Authorise Streamlit to access your repositories.
2. Click **Create app** (top right), then **"Yup, I have an app"**.

## Step 5: Configure the app
| Field | Value |
|---|---|
| Repository | `<your-username>/turbofan-rul-predictive-maintenance` |
| Branch | `main` |
| Main file path | **`app/dashboard.py`** |
| App URL (optional) | e.g. `turbofan-rul` → `https://turbofan-rul.streamlit.app` |
| Advanced settings → Python version | **3.13** (option A) or your local version (option B) |

No secrets are needed. Click **Deploy**. The first build installs the pinned packages and takes a few minutes; you can watch the log on the right.

## Step 6: Check the live app
- All four tabs load: Fleet overview shows 100 engines (7 Critical with the bundled model).
- The sidebar says the app is running from the demo bundle.
- Upload one of your own NASA-format files in the sidebar to score a different fleet.

## Step 7: Add the live link to your portfolio
Replace `https://<your-app>.streamlit.app` in the README's "Live demo" line with your URL, then:
```powershell
git add README.md
git commit -m "Add live demo link"
git push
```
Streamlit Cloud redeploys automatically on every push to `main`.

---

## Troubleshooting
| Symptom in the Cloud log | Fix |
|---|---|
| `No matching distribution found for pandas==… / numpy==…` | Python version mismatch. Set the Python version shown in `demo/README.md` (*Settings → General*, or delete and redeploy the app) |
| `InconsistentVersionWarning` or an error unpickling a model | Packages differ from the ones that built the bundle. Use option B so pins and models match |
| `OSError: libgomp.so.1` | Make sure `packages.txt` (containing `libgomp1`) is in the repository **root** |
| `Model artifacts missing` in the app | `demo/models` wasn't pushed. Check `git status` and that `.gitignore` doesn't exclude `demo/` |
| App sleeps after inactivity | Normal on the free tier: open the link and click "wake up". The first load takes ~30 s |

The FastAPI service isn't hosted by Streamlit Cloud. Run it locally (`uvicorn app.api:app`) or with `docker compose up`. For a hosted API, the same Docker image works on Render, Railway, Fly.io or Google Cloud Run.
