import pandas as pd

ETIKET = {"Negative": 0, "Positive": 1}


def kucult(metin):
    # python lower() turkcede I harfini i yapiyor, once elle duzeltiyorum
    return metin.replace("I", "ı").replace("İ", "i").lower()


def oku(klasor="data/duygu"):
    egitim = pd.read_csv(klasor + "/train.csv")
    test = pd.read_csv(klasor + "/test.csv")
    sonuc = []
    for df in [egitim, test]:
        # notr ornekler vikipediden alinmis, gercek yorum degil, onlari cikariyorum
        df = df[df["label"].isin(ETIKET)].copy()
        df["text"] = df["text"].astype(str).str.strip()
        df = df[df["text"].str.len() > 0].drop_duplicates("text")
        df["y"] = df["label"].map(ETIKET)
        sonuc.append(df.reset_index(drop=True))
    egitim, test = sonuc
    # ayni yorum hem egitimde hem testte varsa testten atiyorum, yoksa sonuc sisirilmis olur
    ortak = test["text"].isin(set(egitim["text"]))
    test = test[~ortak].reset_index(drop=True)
    dogrulama = egitim.sample(frac=0.05, random_state=0)
    egitim = egitim.drop(dogrulama.index).reset_index(drop=True)
    return egitim, dogrulama.reset_index(drop=True), test, int(ortak.sum())
