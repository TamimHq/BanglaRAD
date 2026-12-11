"""
BanglaRAD demo: a chest X-ray in, a Bengali or English report out.

Runs as a Hugging Face Space or locally:

  pip install -r demo/requirements.txt
  python demo/app.py                       # weights from the Hugging Face model repo
  BANGLARAD_MODEL_DIR=/path/to/runs python demo/app.py   # weights from local run folders

Where things come from
  code     this repository: used in place when app.py sits inside a checkout;
           otherwise (a Space) cloned from GitHub at BANGLARAD_REF
  weights  BANGLARAD_MODEL_DIR/<run>/ if set, otherwise the Hugging Face model
           repo BANGLARAD_HF_REPO, folders bn_head_s42/ and en_head_s42/
"""
import os
import subprocess
import sys

GITHUB = "https://github.com/TamimHq/BanglaRAD.git"
# code version the published weights were made with (a commit, tag or branch)
REF = os.environ.get("BANGLARAD_REF", "1be3658")
HF_REPO = os.environ.get("BANGLARAD_HF_REPO", "TamimHq/banglarad")
RUNS = {"বাংলা (Bengali)": "bn_head_s42", "English": "en_head_s42"}

HERE = os.path.dirname(os.path.abspath(__file__))


def _code_dir():
    """Folder holding model/ and data/: the checkout this file sits in, or a clone."""
    repo = os.path.dirname(HERE)
    if os.path.isfile(os.path.join(repo, "model", "predict.py")):
        return repo
    clone = os.path.join(HERE, "banglarad_code")
    if not os.path.isdir(clone):
        subprocess.run(["git", "clone", "-q", GITHUB, clone], check=True)
        subprocess.run(["git", "-C", clone, "checkout", "-q", REF], check=True)
    return clone


sys.path.insert(0, os.path.join(_code_dir(), "model"))
import predict as pr  # noqa: E402

_bundles = {}


def _run_dir(run):
    local = os.environ.get("BANGLARAD_MODEL_DIR")
    if local:
        return os.path.join(local, run)
    from huggingface_hub import hf_hub_download
    for f in ("best.pt", "vocab.json", "args.json"):
        path = hf_hub_download(HF_REPO, f"{run}/{f}")
    return os.path.dirname(path)


def get_bundle(language):
    run = RUNS[language]
    if run not in _bundles:
        _bundles[run] = pr.load(_run_dir(run), "cpu")
    return _bundles[run]


def run(frontal, lateral, language):
    """Gradio handler: (report text, findings table rows)."""
    if frontal is None:
        return "Upload a frontal chest X-ray first.", []
    r = pr.predict(get_bundle(language), frontal, lateral)
    stated = set(r["findings_in_report"])
    probs = r["finding_probabilities"] or {}
    names = list(probs) or sorted(stated)
    rows = [[n.replace("_", " "), "yes" if n in stated else "",
             f"{probs[n]:.2f}" if n in probs else ""] for n in names]
    return r["report"], rows


ABOUT = f"""
**BanglaRAD** writes the Findings section of a chest X-ray report in Bengali or English.
It was trained on the IU X-ray collection (about 2,200 training studies) with a
two-view DenseNet-121 encoder, a Transformer decoder and a finding head.
[Code and results on GitHub](https://github.com/TamimHq/BanglaRAD).

⚠️ {pr.DISCLAIMER} The model was trained on a small dataset from one US hospital network,
so it writes a report for any image, including images that are not chest X-rays.
"""


def build_ui():
    import gradio as gr
    with gr.Blocks(title="BanglaRAD") as ui:
        gr.Markdown("# BanglaRAD: chest X-ray report generation in Bengali")
        gr.Markdown(ABOUT)
        with gr.Row():
            with gr.Column():
                frontal = gr.Image(type="pil", label="Frontal view (PA/AP)", image_mode="L")
                lateral = gr.Image(type="pil", label="Lateral view (optional)", image_mode="L")
                language = gr.Radio(list(RUNS), value=list(RUNS)[0], label="Report language")
                go = gr.Button("Write report", variant="primary")
            with gr.Column():
                report = gr.Textbox(label="Generated findings", lines=6)
                table = gr.Dataframe(headers=["finding", "stated in report", "finding-head probability"],
                                     label="Findings", interactive=False)
                gr.Markdown("*Without a lateral view the frontal image is used for both views "
                            "(as in the few training studies that had none); "
                            "reports are expected to be better with both views.*")
        go.click(run, [frontal, lateral, language], [report, table])
    return ui


if __name__ == "__main__":
    build_ui().launch()
