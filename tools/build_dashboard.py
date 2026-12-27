"""Rebuild the offline dashboard using local exports or the bundled sample."""
import json
from pathlib import Path
from html.parser import HTMLParser

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PAGE = OUT / "index.html"
CLASSES = "NSVFQ"


def read_json(path):
    return json.loads((OUT / path).read_text(encoding="utf-8"))


def sample_beats():
    import pandas as pd

    signals = pd.read_csv(ROOT / "data/ecg/raw/mitbih_test.csv", header=None)
    examples = {}
    for folder in ("ecg", "ecg_ns"):
        rows = pd.read_csv(OUT / folder / "predictions.csv", keep_default_na=False)
        assert len(signals) == len(rows)
        for label in CLASSES:
            for correct in (False, True):
                subset = rows[(rows.actual == label) & ((rows.prediction == label) == correct)]
                chosen = subset.sample(min(20, len(subset)), random_state=42)
                group = []
                for row in chosen.itertuples():
                    score = row.decision_score if folder == "ecg_ns" else getattr(row, row.prediction)
                    assert CLASSES[int(signals.iloc[row.row, -1])] == label
                    # Only the displayed examples travel with the offline page.
                    trace = signals.iloc[row.row, :187].round(5).tolist()
                    group.append([row.row, row.prediction, round(score * 100, 1), trace])
                examples[folder + label + str(int(correct))] = group
    return examples


class SampleReader(HTMLParser):
    def handle_starttag(self, tag, attrs):
        self.reading = tag == "script" and dict(attrs).get("id") == "study"

    def handle_data(self, data):
        if getattr(self, "reading", False):
            self.study = json.loads(data)
            self.reading = False


def build():
    study = {key: read_json(f"{key}/metrics.json") for key in ("ecg", "ecg_ns", "mri")}
    study["history"] = read_json("mri/history.json")
    sources = [ROOT / "data/ecg/raw/mitbih_test.csv", OUT / "ecg/predictions.csv",
               OUT / "ecg_ns/predictions.csv"]
    if all(path.exists() for path in sources):
        study["examples"] = sample_beats()
    elif PAGE.exists():
        reader = SampleReader()
        reader.feed(PAGE.read_text(encoding="utf-8"))
        for key in ("ecg", "ecg_ns"):
            if study[key] != reader.study[key]:
                raise ValueError("Changed metrics require both prediction CSVs and test data.")
        study["examples"] = reader.study["examples"]
    else:
        raise FileNotFoundError("Restore results/index.html or supply the three source CSVs.")

    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    payload = json.dumps(study, separators=(",", ":")).replace("<", r"\u003c")
    PAGE.write_text(template.replace("__STUDY__", payload), encoding="utf-8")


if __name__ == "__main__":
    build()

