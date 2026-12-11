# Publishing the models and the demo

Steps to put the two trained models on Hugging Face and start the demo Space.
This takes about 30 minutes, most of it uploading. All steps were done on 11 Dec 2026; the demo is at https://huggingface.co/spaces/TamimHq/BanglaRAD.

**What goes where**

| Where | What |
|---|---|
| Model repository `TamimHq/banglarad` | the weights of `bn_head_s42` and `en_head_s42`, and the model card |
| Space `TamimHq/BanglaRAD` (static) | the demo page: `index.html`, `banglarad.js`, `README.md`; the model runs in the browser |
| GitHub (this repository) | the code; `demo/app.py` is the Gradio version (used by the Colab demo) |

## 0. Check the dataset terms (do this first)

The weights are trained on IU X-ray. Read the license on the dataset page you
used on Kaggle and on the Open-i page. If it does not allow sharing models
trained on it, stop here: keep the repository private, or share the weights
only on request.

## 1. Download the files from Kaggle

1. Open https://www.kaggle.com/code/tamimhaque1921549042/banglarad and go to
   the **Output** tab of the version that ran the 3 seeds.
2. Open `runs/bn_head_s42/` and download `best.pt`, `vocab.json`, `args.json`.
3. Do the same for `runs/en_head_s42/`.
4. On your computer, arrange them like this (each `best.pt` is about 80 MB):

```
weights/
  bn_head_s42/   best.pt  vocab.json  args.json
  en_head_s42/   best.pt  vocab.json  args.json
  README.md      (copy of hf/MODEL_CARD.md from this repository, renamed)
```

## 2. Test them on your computer (optional, about 5 minutes)

```bash
git clone https://github.com/TamimHq/BanglaRAD && cd BanglaRAD
pip install torch torchvision pandas pillow
python model/predict.py --model ../weights/bn_head_s42 --frontal some_frontal.png
```

You should see a Bengali report and a list of findings.

## 3. Create the model repository and upload

1. Sign up at https://huggingface.co (the examples assume the user name `TamimHq`).
2. **Settings → Access Tokens → Create new token**, type **Write**. Copy it.
3. Upload from a terminal:

```bash
pip install -U huggingface_hub
huggingface-cli login                       # paste the token
huggingface-cli repo create banglarad --type model
huggingface-cli upload TamimHq/banglarad ./weights .
```

Without a terminal: **New → Model**, name `banglarad`, then **Files →
Add file → Upload files** and drag the whole `weights` folder contents in, so
that the two run folders keep their names.

Check: the repository page shows the model card, and the **Files** tab has
`bn_head_s42/best.pt` and `en_head_s42/best.pt`.

## 4. Convert the models for the browser (about 5 minutes)

Hugging Face's free Spaces are **static** only (Gradio Spaces need a paid plan), so the
demo runs the model in the visitor's browser with ONNX Runtime Web.

1. Open `notebooks/export_onnx_colab.ipynb` in Colab:
   https://colab.research.google.com/github/TamimHq/BanglaRAD/blob/main/notebooks/export_onnx_colab.ipynb
2. **Runtime → Run all**. Cell 3 must end with `ALL CHECKS PASSED` (every line `5/5`).
3. Cell 4 shows a box: paste your Hugging Face token (Write) and press Enter.

Check: the model repository now has an `onnx/` folder with `bn_head_s42/` and
`en_head_s42/`, each holding `encoder_web.onnx`, `decoder_web.onnx` and `config.json`.

## 5. Create the Space

1. **New → Space**. Name `BanglaRAD`, SDK **Static**, template **Blank**, Public.
2. **Files → Add file → Upload files**, upload:
   - `web/index.html` → `index.html` (replace the existing one)
   - `web/banglarad.js` → `banglarad.js`
   - `hf/SPACE_README.md` → renamed to `README.md` (replace the existing one)
3. Open the **App** tab. A static Space starts at once.

Check: upload a chest X-ray, press **Write report**. The first time, the page downloads
the model (about 43 MB, progress bar under the button); then a report appears in a few
seconds. Later visits skip the download.

If your Hugging Face user name is not `TamimHq`, change `TamimHq/banglarad` in
`index.html` (the `BASE` line) before uploading.

## 6. Finish

- Add the Space and model links to the GitHub repository's **About** box.
- Tell me the Space URL and I will add it to the README.

## If something goes wrong

| What you see | Cause and fix |
|---|---|
| Page says `404 for https://huggingface.co/...` | Step 4 has not uploaded the `onnx/` folder, or the model repository is private or has another name. |
| Page stays at "Downloading" | A slow connection: 43 MB per language. It is saved after the first time. |
| Colab cell 3 says `A CHECK FAILED` | Do not upload; send me the output. |
| `best.pt not found` | A file was uploaded outside its run folder. It must be `bn_head_s42/best.pt`, not `best.pt` at the top. |
