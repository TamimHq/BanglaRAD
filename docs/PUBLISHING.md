# Publishing the models and the demo

Steps to put the two trained models on Hugging Face and start the demo Space.
This takes about 30 minutes, most of it uploading.

**What goes where**

| Where | What |
|---|---|
| Model repository `TamimHq/banglarad` | the weights of `bn_head_s42` and `en_head_s42`, and the model card |
| Space `TamimHq/BanglaRAD` | the demo: `app.py`, `requirements.txt`, `README.md` |
| GitHub (this repository) | the code; the Space downloads it at a fixed commit (`BANGLARAD_REF` in `app.py`) |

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

## 4. Create the Space

1. **New → Space**. Name `BanglaRAD`, SDK **Gradio**, hardware **CPU basic
   (free)**, Public.
2. **Files → Add file → Upload files**, upload these three from this repository:
   - `demo/app.py` → as `app.py`
   - `demo/requirements.txt` → as `requirements.txt`
   - `hf/SPACE_README.md` → renamed to `README.md` (replace the existing one)
3. If your Hugging Face user name is not `TamimHq`: **Settings → Variables**,
   add `BANGLARAD_HF_REPO` = `<your name>/banglarad`.
4. Wait for the build (5–10 minutes the first time; the **Logs** tab shows progress).

Check: upload a chest X-ray, press **Write report**, and a report appears in
10–30 seconds. The first report takes longer because the weights download.

## 5. Finish

- Add the Space and model links to the GitHub repository's **About** box.
- Tell me the two URLs and I will update the README links if the names differ.

## If something goes wrong

| What you see | Cause and fix |
|---|---|
| `Repository Not Found` / `404` in the Space logs | The model repository name differs, or it is private. Set `BANGLARAD_HF_REPO`, or make the model repository public (or add an `HF_TOKEN` secret to the Space). |
| `error: pathspec ... did not match` in the logs | The pinned commit is missing. Set the Space variable `BANGLARAD_REF` = `main`. |
| `best.pt not found` | A file was uploaded outside its run folder. It must be `bn_head_s42/best.pt`, not `best.pt` at the top. |
| Space shows "Runtime error" after a while idle | Free Spaces sleep. Open the page and it restarts. |
