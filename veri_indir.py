import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/winvoker/turkish-sentiment-analysis-dataset/resolve/main/"

if __name__ == "__main__":
    hedef = Path("data/duygu")
    hedef.mkdir(parents=True, exist_ok=True)
    for ad in ["train.csv", "test.csv"]:
        if not (hedef / ad).exists():
            print("indiriliyor", ad, flush=True)
            urllib.request.urlretrieve(URL + ad, hedef / ad)
