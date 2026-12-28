# AI Diagnostics Agent for Dentistry

A decision-support app that analyses dental images, marks suspected findings, numbers the teeth and drafts a report that the dentist reviews and approves.

**Developed by:** Lama Ahmad Shboul
**Version:** 1.0 (December 2026)

> **Decision support only. The final diagnosis is always made by the dentist.**
> This is an educational and research project, not a medical device.

---

## What it does

| Image type | What the app detects |
| --- | --- |
| Bitewing X-ray | Caries, periapical lesions, restorations (analysed with the periapical X-ray model) |
| Periapical X-ray | Periapical lesions, caries, restorations (context only) |
| Panoramic X-ray | Caries (two models), deep caries, periapical lesions, impacted teeth, bone loss, and the FDI number of each tooth |
| Intraoral photo | Microfractures (cracks), bruxism wear, possible marginal gaps around fillings and crowns |

For every image the app:

1. Chooses the image type (or uses the one you pick).
2. Runs the YOLOv8 models trained for that type.
3. Outlines each finding with SAM 2.1 and adds FDI tooth numbers on panoramic X-rays.
4. Asks Gemini to write a structured report from the findings.
5. Lets the dentist **Accept**, **Modify** or **Reject** each finding, rewrites the report from those decisions, and saves the record.

Other features: tooth chart (odontogram), priority list, zoom viewer, explanation heatmap (Eigen-CAM), PDF export, Arabic patient summary, patient records with before/after comparison, agreement statistics, and use from a phone on the same Wi-Fi.

---

## Requirements

- Windows 10 or 11
- Python 3.12 ([python.org](https://www.python.org/downloads/windows/), "Windows installer (64-bit)") – tick **"Add Python to PATH"** while installing
- About 5 GB of free disk space (Python packages + models)
- Internet connection for the first install and for Gemini reports
- A free Gemini API key from [Google AI Studio](https://aistudio.google.com) (optional: without it the app still detects findings and uses a template report)

A GPU is not needed. The app runs on a normal laptop CPU.

---

## Quick install (PC)

1. Click **Code → Download ZIP** on this page and unzip it, for example to `Desktop\dental-app`.
2. Double-click **`setup.bat`** inside the folder. If Windows shows "Windows protected your PC", click **More info → Run anyway**.

`setup.bat` installs Python 3.12 and the Microsoft Visual C++ Redistributable by itself if they are missing (with Windows' `winget`; if that is not possible it opens the official download page), creates the Python environment, installs the packages, downloads the 9 model files from Releases (`get_models.py`) and starts the app. The first run takes about 20–30 minutes; when it finishes, the app opens at `http://localhost:8000`.

> **Antivirus note:** some antivirus programs (for example Norton) block or quarantine `setup.bat` because it installs software. The file only runs the steps listed above. If that happens, allow it once (in Norton: **More Options → Create exception**) and run `setup.bat` again, or follow the step-by-step installation below.

If you prefer to do it by hand, follow the steps below.

## Installation (PC, step by step)

### 1. Download the code

Click **Code → Download ZIP** on this GitHub page, then unzip it, for example to `Desktop\dental-app`.

### 2. Download the model files

The trained models are too large for the code folder, so they are attached to the **Releases** page of this repository.

1. Open **Releases** (right side of the GitHub page) and download every `.pt` file.
2. Put all of them **inside the `dental-app` folder**, next to `server.py`.

| File | Model |
| --- | --- |
| `best.pt` | Panoramic caries (second caries model, dental-caries set) |
| `best_perio.pt` | Periapical (lesions, caries, restorations) |
| `best_dentex.pt` | Panoramic disease (DENTEX) |
| `best_bone.pt` | Panoramic bone loss |
| `best_teeth.pt` | Tooth numbering (FDI) |
| `best_crack.pt` | Microfractures (intraoral photos) |
| `best_wear.pt` | Bruxism wear (intraoral photos) |
| `best_fc.pt` | Filling and crown locator (marginal gap check) |
| `sam2.1_t.pt` | SAM 2.1 tiny, fine-tuned (outlines) |

A missing model is skipped, and the app shows a note saying which one.

### 3. Create the Python environment

Open **Command Prompt** and run these commands one by one:

```bat
python -m venv C:\dv
C:\dv\Scripts\python.exe -m pip install --upgrade pip
cd /d "%USERPROFILE%\Desktop\dental-app"
C:\dv\Scripts\python.exe -m pip install -r requirements.txt
```

The last command downloads PyTorch and the other packages. It can take 10–20 minutes.

> The start scripts expect the environment in `C:\dv`. If you use another folder, change `C:\dv` in the `.bat` files.

### 4. Add your Gemini API key (optional)

1. Go to [aistudio.google.com](https://aistudio.google.com) → **Get API key** → **Create API key**, and copy it.
2. In Command Prompt run (paste your key instead of `YOUR_KEY`):

   ```bat
   setx GEMINI_API_KEY "YOUR_KEY"
   ```

3. Close Command Prompt. The key is used from the next start.

Never put the key inside a code file and never share it.

---

## Running the app on the PC

**Option A – start by hand:** double-click **`start_app.bat`**. Keep the black window open; the browser opens `http://localhost:8000` by itself.

**Option B – start automatically with Windows:** double-click **`install_autostart.bat`** once and restart the computer. The server then runs in the background every time Windows starts. To stop this, run `remove_autostart.bat`.

**After changing a file or a model:** double-click **`restart_server.bat`**, wait about one minute, then press **F5** in the browser.

**Install as an app:** in Chrome or Edge, open `http://localhost:8000` and click the install icon in the address bar.

---

## Running the app on a phone

The phone uses the PC as its server, so the PC must be on and the server running.

1. On the PC, double-click **`allow_phone.bat`** once and accept the Windows prompt. This opens port 8000 for your local Wi-Fi only.
2. Connect the phone to the **same Wi-Fi** as the PC.
3. In the app on the PC, open the **Open on phone** page and scan the QR code with the phone camera, or type the address shown there (for example `http://192.168.1.20:8000`).
4. Add it to the home screen:
   - **iPhone / iPad (Safari):** Share button → **Add to Home Screen**.
   - **Android (Chrome):** menu ⋮ → **Install app** or **Add to Home screen**.

---

## How to use

1. Enter a **patient code** (never a name).
2. Choose or drag in an image (PNG, JPG or DICOM). Leave the image type on **Auto** or pick it.
3. Press **Run AI Analysis**. The findings appear on the image, in the tooth chart and in the priority list, and the report is drafted.
4. Review every finding: **Accept**, **Modify** (add a note) or **Reject** (add a reason).
5. Press **Update report with my review**, then **Save Decision**.
6. Optional: **Export PDF**, **Patient summary** (Arabic), **Heatmap**, or open **Patient Records** and **Reports**.

**Privacy switch:** *Send image and crops to Gemini* (next to the analysis options) controls whether images leave the computer. When it is off, Gemini receives only the list of findings.

---

## Troubleshooting

| Problem | Fix |
| --- | --- |
| The page says the server is not running | Double-click `restart_server.bat` (or `start_app.bat`) and wait one minute |
| A new page shows "Not Found" (404) | The server is running old code: run `restart_server.bat` |
| The report says "template (LLM unavailable)" | No Gemini key, no internet, or the free quota is used up; detection still works |
| "skipped: best_xxx.pt was not found" | Download that file from Releases and put it next to `server.py` |
| The phone cannot open the app | Same Wi-Fi? `allow_phone.bat` run once? Server running on the PC? |
| `ImportError: DLL load failed while importing _C` | Install the Microsoft Visual C++ Redistributable (x64): https://aka.ms/vs/17/release/vc_redist.x64.exe, then run `start_app.bat` again |
| The browser shows "can't reach this page" | The server is still loading the models (1–3 minutes the first time). Wait for "Uvicorn running" in the black window, then press Refresh |
| `python` is not recognised | Reinstall Python with **Add Python to PATH** ticked |

---

## Project structure

```
dental-app/
├── server.py               FastAPI server (API + serves the web app)
├── agent.py                LangGraph pipeline, models, Gemini, records
├── index.html              Web app (PWA)
├── static/                 Extra app files and scripts
├── setup.bat               One-click install (environment, packages, models)
├── get_models.py           Downloads the model files (used by setup.bat)
├── requirements.txt        Python packages
├── start_app.bat           Start the server by hand
├── install_autostart.bat   Start the server with Windows
├── remove_autostart.bat    Stop starting with Windows
├── restart_server.bat      Restart the server
├── allow_phone.bat         Allow phones on the local Wi-Fi
└── *.pt                    Model files (from Releases, not in the repository)
```

Created while the app runs (kept on the PC, never uploaded): `records/` (patient records), `active_learning/` (dentist corrections for retraining), `decisions_v3.csv` (decision log).

---

## Datasets and model results

The models were trained on public datasets. The datasets are **not** included here; download them from their sources under their own licences.

| Model | Dataset | mAP50 |
| --- | --- | --- |
| Tooth numbering (FDI) | [DENTEX](https://zenodo.org/records/7812323), enumeration subset | 0.929 (test) |
| Bruxism wear | [AlphaDent](https://arxiv.org/abs/2507.22512), abrasion class | 0.827 (test) |
| Bone loss | Roboflow bone-loss dataset | 0.789 (test) |
| Panoramic caries (second model) | Roboflow dental-caries dataset (panoramic) | 0.699 (validation) |
| Filling and crown locator | AlphaDent, filling and crown classes | 0.664 (validation) |
| Panoramic disease | DENTEX, diagnosis subset | 0.621 (test) |
| Periapical | [Mendeley intraoral radiographic database](https://data.mendeley.com/datasets/znby8r7bvc) | 0.616 (test) |
| Microfractures | Zenodo Dental Crack Dataset v2 | 0.439 (test) |
| SAM 2.1 tiny (fine-tuned) | DENTEX polygons | mask IoU 0.841 (test) |

Full details are in the final project report.

---

## Privacy

- Images, records and logs stay on the PC. Only Gemini requests leave the computer, and image sending can be switched off.
- Records use a patient code, never a name.
- API keys are read from environment variables and are never stored in the code.

---

## Licence

- **Code:** MIT Licence – see [`LICENSE`](LICENSE). You may use, change and share it; keep the copyright notice.
- **Model files:** the models trained on DENTEX (`best_dentex.pt`, `best_teeth.pt`, `sam2.1_t.pt`) follow the DENTEX licence, **CC BY-NC-SA 4.0**: non-commercial use only, with credit, and shared under the same licence. Check each dataset's licence before using the other models commercially.

## Acknowledgements

The creators of DENTEX, AlphaDent, the Mendeley periapical database, the Zenodo crack dataset and the Roboflow datasets; Ultralytics, Meta (SAM 2), LangGraph, FastAPI and Google Gemini.
