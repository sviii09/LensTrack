# LensTrack: Cataract Progression Research Prototype

LensTrack turns the supplied `train/immature` and `train/mature` folders into a locally trained image-classification baseline and a small local web app. It adds a visit timeline for exploring repeated images from the same pseudonymous case.

## Run it

The Codex desktop Python runtime on this computer already includes NumPy and Pillow. Easiest: double-click `run_app.bat` in the project folder. It starts the local web app and opens a console window; leave that window open while you use LensTrack.

To launch from PowerShell, paste these two lines. This works even if PowerShell starts in `C:\Windows\System32` and avoids executable call-operator syntax:

```powershell
Set-Location -LiteralPath 'C:\Users\xxxx\xxxxx\xxxx\cataract detection'
.\run_app.bat
```

Then open <http://127.0.0.1:8501>. The batch file trains the model if the saved model file is missing. To retrain after replacing or adding images, run `train_model.py` from the project folder with your installed Python environment, then relaunch the app.

## Deploy to Vercel

This repo serves the UI from `public/index.html` and uses Vercel Python functions in `api/` for metrics and prediction. `vercel.json` sets the static output directory and bundles the model weights with the functions; `requirements.txt` supplies NumPy and Pillow. No environment variables or external model API key are required.

1. Import `sviii09/LensTrack` from GitHub in Vercel.
2. Use the repository root as the Root Directory and Framework Preset `Other`. Leave Build Command empty; `vercel.json` sets the Output Directory to `public`.
3. Leave Environment Variables empty and click **Deploy**.

Images are compressed in the browser to stay under Vercel's default request limit before being sent for inference. The image is not saved. Visit scores stay in that browser's local storage and do not sync across devices. For a shared timeline, add a database later.

## What it does

- Extracts simple grayscale histogram, spatial brightness, and color features from each image.
- Fits regularized logistic regression with NumPy; it does not download a pretrained model.
- Uses an 80/20 holdout grouped by filename source stem to reduce leakage between near-duplicate exports. Accuracy, sensitivity, specificity, and a confusion matrix are saved with the model.
- Scores a new image as an `immature` or `mature` folder pattern and plots its mature-pattern probability over dated visits for the same pseudonymous ID.
- Shows “Early-like”, “Intermediate-like”, or “Mature-like” visualization zones based only on probability cutoffs. These are not validated cataract phases, medical stages, or forecasts.
- Saves visit dates, pseudonymous IDs, predicted labels, and scores in the browser's local storage. The ID and date stay in the browser; uploaded image bytes are sent only for scoring and discarded after inference.

## Important limits

This prototype is for a research/demo workflow and is not a diagnostic tool. The supplied dataset contains only two folder labels, with no clinical grading scale, patient identifiers, or linked longitudinal visits. Therefore the model cannot learn early/mid/late clinical stages, distinguish cataract subtypes, estimate growth rate from one image, or validate progression. The timeline is descriptive: it connects independently scored visits. Use consistent imaging conditions and have an eye-care professional interpret findings.

## Research context

- DeepLensNet used longitudinal eye photographs to quantify nuclear, cortical, and posterior subcapsular cataract severity, illustrating a path toward repeatable progression measurements: [study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9038670/).
- A recent multicenter screening study discusses generalization across institutions and domain shift as practical research challenges: [study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12695777/).
- The core idea PDF supplied with this project proposes a per-visit visual feature extractor followed by an LSTM/GRU across a patient’s ordered visits. This prototype implements the visit timeline and baseline image features; it does not train an LSTM because the supplied images have no visit sequence or patient linkage.
