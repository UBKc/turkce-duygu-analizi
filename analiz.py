import json
import re
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from veri import kucult

# kaba bir kural: "degil" ya da fiilde olumsuzluk eki (begenmedim, calismiyor, almaz gibi)
OLUMSUZ = re.compile(r"\bdeğil|\b\w+(?:m[ıiuü]yor|mad[ıi]|med[iı]|maz\b|mez\b)")
AMA = re.compile(r"\b(?:ama|fakat|ancak|lakin)\b")


def f1(df, sutun):
    return round(f1_score(df["y"], df[sutun], average="macro"), 4) if df["y"].nunique() > 1 else None


if __name__ == "__main__":
    t = pd.read_csv("sonuclar/tahmin_tfidf.csv")
    b = pd.read_csv("sonuclar/tahmin_berturk.csv")
    df = t.merge(b[["text", "berturk", "berturk_olasilik"]], on="text")
    metin = df["text"].map(kucult)
    gruplar = {"tumu": df}
    for k, g in df.groupby("dataset"):
        gruplar["kaynak_" + k] = g
    gruplar["olumsuzluk_eki_var"] = df[metin.str.contains(OLUMSUZ)]
    gruplar["ama_fakat_var"] = df[metin.str.contains(AMA)]
    gruplar["kisa_5_kelime_alti"] = df[df["text"].str.split().str.len() < 5]

    sonuc = {}
    for ad, g in gruplar.items():
        sonuc[ad] = {"adet": len(g), "olumsuz_orani": round(1 - g["y"].mean(), 3),
                     "tfidf_f1": f1(g, "tfidf"), "berturk_f1": f1(g, "berturk")}
    for ad, s in sonuc.items():
        print(ad, s)

    # ikisinin ayristigi ornekleri elle bakmak icin kaydediyorum
    sadece_bert = df[(df["berturk"] == df["y"]) & (df["tfidf"] != df["y"])]
    sadece_tfidf = df[(df["tfidf"] == df["y"]) & (df["berturk"] != df["y"])]
    ikisi_yanlis = df[(df["tfidf"] != df["y"]) & (df["berturk"] != df["y"])]
    print("sadece berturk dogru", len(sadece_bert), "sadece tfidf dogru", len(sadece_tfidf), "ikisi de yanlis", len(ikisi_yanlis))
    # berturk'un kazandigi olumsuz yorumlarin kacinda acik bir olumsuzluk eki yok
    olumsuz = sadece_bert[sadece_bert["y"] == 0]
    sonuc["ayrisma"] = {"sadece_berturk_dogru": len(sadece_bert), "sadece_tfidf_dogru": len(sadece_tfidf), "ikisi_de_yanlis": len(ikisi_yanlis),
                        "sadece_berturk_olumsuz": len(olumsuz), "olumsuzluk_eki_yok": int((~olumsuz["text"].map(kucult).str.contains(OLUMSUZ)).sum())}
    Path("sonuclar/analiz.json").write_text(json.dumps(sonuc, indent=2, ensure_ascii=False), encoding="utf-8")
    with open("sonuclar/ayrisan_ornekler.txt", "w", encoding="utf-8") as f:
        for ad, g in [("sadece berturk dogru", sadece_bert), ("sadece tfidf dogru", sadece_tfidf), ("ikisi de yanlis", ikisi_yanlis)]:
            f.write("## %s (%d)\n" % (ad, len(g)))
            for _, r in g[g["text"].str.len() < 160].sample(min(25, len(g)), random_state=0).iterrows():
                f.write("[%s] %s\n" % ("olumlu" if r["y"] else "olumsuz", r["text"]))
            f.write("\n")

    kayip = Path("sonuclar/kayip.npy")
    if kayip.exists():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        k = np.load(kayip)
        # 200 adimlik hareketli ortalama, tek tek adimlar cok gurultulu
        o = np.convolve(k, np.ones(200) / 200, mode="valid")
        plt.figure(figsize=(6, 3))
        plt.plot(np.arange(len(o)) + 200, o)
        plt.xlabel("adim (batch 16)")
        plt.ylabel("egitim kaybi")
        plt.title("BERTurk ince ayar")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("sonuclar/kayip_grafigi.png", dpi=120)
