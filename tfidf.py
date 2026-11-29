import argparse
import json
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline, make_union

from veri import kucult, oku

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--en_fazla", type=int, default=0, help="berturk ile ayni alt kumeyi denemek icin")
    p.add_argument("--ek", default="", help="cikti dosyalarinin sonuna eklenir")
    a = p.parse_args()
    egitim, dogrulama, test, ortak = oku()
    if a.en_fazla:
        egitim = egitim.sample(n=min(a.en_fazla, len(egitim)), random_state=0)
    print(len(egitim), len(dogrulama), len(test), "testten atilan ortak:", ortak, flush=True)

    # kelime ve harf ngramlarini birlikte kullaniyorum, harf ngramlari ekleri yakaliyor (begenmedim, guzel degil)
    vektor = make_union(
        TfidfVectorizer(preprocessor=kucult, ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=300000),
        TfidfVectorizer(preprocessor=kucult, analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=300000),
    )
    Xe = vektor.fit_transform(egitim["text"])
    Xd = vektor.transform(dogrulama["text"])

    en_iyi = None
    for c in [1, 4, 16]:
        lr = LogisticRegression(C=c, max_iter=2000).fit(Xe, egitim["y"])
        f1 = f1_score(dogrulama["y"], lr.predict(Xd), average="macro")
        print("C", c, "dogrulama f1", round(f1, 4), flush=True)
        if en_iyi is None or f1 > en_iyi[0]:
            en_iyi = (f1, c, lr)

    _, c, lr = en_iyi
    m = make_pipeline(vektor, lr)
    t = time.time()
    p = m.predict(test["text"])
    sure = (time.time() - t) / len(test) * 1000
    sonuc = {
        "C": c,
        "dogruluk": round(accuracy_score(test["y"], p), 4),
        "makro_f1": round(f1_score(test["y"], p, average="macro"), 4),
        "ornek_basina_ms": round(sure, 3),
        "egitim": len(egitim), "dogrulama": len(dogrulama), "test": len(test), "testten_atilan_ortak": ortak,
    }
    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/tfidf%s.json" % a.ek).write_text(json.dumps(sonuc, indent=2), encoding="utf-8")
    test.assign(tfidf=p, tfidf_olasilik=m.predict_proba(test["text"])[:, 1]).to_csv("sonuclar/tahmin_tfidf%s.csv" % a.ek, index=False)
    print(json.dumps(sonuc), flush=True)
