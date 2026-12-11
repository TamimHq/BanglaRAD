"""
Offline test for model/predict.py: train a tiny model on fake images, then
predict on new images (bright -> cardiomegaly, dark -> normal).

Run:  python tests/test_predict.py
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "..", "model")
sys.path.insert(0, HERE)
sys.path.insert(0, MODEL)

from test_stage_a import check, make_fake_corpus, run_train  # noqa: E402


def main():
    d = tempfile.mkdtemp()
    make_fake_corpus(d, n=48)
    p, out = run_train(d, "en", ["--epochs", "25", "--patience", "25", "--min-epochs", "1",
                                 "--lr-enc", "3e-3", "--lr-dec", "3e-3", "--dropout", "0",
                                 "--label-smoothing", "0", "--finding-head",
                                 "--out", os.path.join(d, "run")])
    check("tiny model trained", p.returncode == 0)
    import predict as pr
    rng = np.random.default_rng(1)
    bright = os.path.join(d, "bright.png")
    Image.fromarray((rng.integers(0, 60, (80, 80)) + 150).astype(np.uint8)).save(bright)
    dark = os.path.join(d, "dark.png")
    Image.fromarray(rng.integers(0, 60, (80, 80)).astype(np.uint8)).save(dark)

    b = pr.load(os.path.join(d, "run"), "cpu")
    check("bundle knows language and head", b.lang == "en" and b.has_head)
    r1 = pr.predict(b, bright)
    r2 = pr.predict(b, dark, lateral=dark)
    print(r1["report"], "|", r2["report"])
    check("report is readable text", r1["report"][:1].isupper() and r1["report"].endswith("."))
    check("bright image -> cardiomegaly in report", "cardiomegaly" in r1["findings_in_report"])
    check("dark image -> no cardiomegaly", "cardiomegaly" not in r2["findings_in_report"])
    probs = r1["finding_probabilities"]
    check("head gives 14 probabilities", probs is not None and len(probs) == 14)
    check("head: cardiomegaly higher for the bright image",
          probs["cardiomegaly"] > r2["finding_probabilities"]["cardiomegaly"])
    check("PIL and array inputs work",
          pr.predict(b, Image.open(bright))["report"] == r1["report"]
          and pr.predict(b, np.asarray(Image.open(bright)))["report"] == r1["report"])
    check("readable Bengali", pr.readable("ফুসফুস পরিষ্কার । ইফিউশন নেই ।", "bn")
          == "ফুসফুস পরিষ্কার। ইফিউশন নেই।")

    cli = subprocess.run([sys.executable, os.path.join(MODEL, "predict.py"), "--model",
                          os.path.join(d, "run"), "--frontal", bright, "--json"],
                         capture_output=True, text=True)
    check("command line works", cli.returncode == 0 and
          json.loads(cli.stdout)["report"] == r1["report"])
    # the demo app, with weights from a local folder (as BANGLARAD_MODEL_DIR)
    import shutil
    shutil.copytree(os.path.join(d, "run"), os.path.join(d, "runs", "en_head_s42"))
    os.environ["BANGLARAD_MODEL_DIR"] = os.path.join(d, "runs")
    sys.path.insert(0, os.path.join(HERE, "..", "demo"))
    import app
    rep, rows = app.run(Image.open(bright), None, "English")
    check("demo writes the same report", rep == r1["report"])
    check("demo table: 14 rows, cardiomegaly stated",
          len(rows) == 14 and ["cardiomegaly", "yes"] == [x for x in rows if x[0] == "cardiomegaly"][0][:2])
    check("demo asks for an image when none is given", app.run(None, None, "English")[1] == [])
    try:
        import gradio  # noqa: F401
        check("demo interface builds", app.build_ui() is not None)
    except ImportError:
        print("(gradio not installed: interface build skipped)")

    os.remove(os.path.join(d, "run", "vocab.json"))
    try:
        pr.load(os.path.join(d, "run"), "cpu")
        check("missing vocab is reported", False)
    except FileNotFoundError:
        check("missing vocab is reported", True)
    print("\nall predict tests passed")


if __name__ == "__main__":
    main()
