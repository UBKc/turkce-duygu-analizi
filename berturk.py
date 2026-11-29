import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from veri import oku


def parcalar(df, tok, uzunluk, batch, karistir, seed=0):
    sira = np.random.default_rng(seed).permutation(len(df)) if karistir else np.arange(len(df))
    for i in range(0, len(df), batch):
        alt = df.iloc[sira[i:i + batch]]
        g = tok(list(alt["text"]), truncation=True, max_length=uzunluk, padding=True, return_tensors="pt")
        yield g, torch.tensor(alt["y"].values)


@torch.no_grad()
def tahmin(model, df, tok, uzunluk, cihaz):
    model.eval()
    olasilik = []
    for g, _ in parcalar(df, tok, uzunluk, 64, False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=cihaz == "cuda"):
            cikti = model(**{k: v.to(cihaz) for k, v in g.items()}).logits
        olasilik.append(torch.softmax(cikti.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(olasilik)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="dbmdz/bert-base-turkish-cased")
    p.add_argument("--uzunluk", type=int, default=128)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--epoch", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--en_fazla", type=int, default=0, help="egitimde kullanilacak en fazla ornek")
    p.add_argument("--sure_dk", type=float, default=0, help="egitim bu kadar dakikayi gecerse durur")
    p.add_argument("--deneme", action="store_true")
    p.add_argument("--kayit", default="model/berturk_duygu")
    a = p.parse_args()

    torch.manual_seed(0)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    egitim, dogrulama, test, ortak = oku()
    if a.en_fazla:
        egitim = egitim.sample(n=min(a.en_fazla, len(egitim)), random_state=0)
    if a.deneme:
        dogrulama, test = dogrulama.head(200), test.head(200)
    print(len(egitim), len(dogrulama), len(test), flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2).to(cihaz)
    adim = a.epoch * ((len(egitim) + a.batch - 1) // a.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    # ilk %6 adimda lr yavasca artiyor, sonra lineer dusuyor
    plan = get_linear_schedule_with_warmup(opt, int(0.06 * adim), adim)
    olcek = torch.amp.GradScaler("cuda", enabled=cihaz == "cuda")

    t0 = time.time()
    sayac = 0
    kayip_log = []
    en_iyi = -1
    durdu = False
    for e in range(a.epoch):
        model.train()
        for g, y in parcalar(egitim, tok, a.uzunluk, a.batch, True, seed=e):
            with torch.autocast("cuda", dtype=torch.float16, enabled=cihaz == "cuda"):
                kayip = model(**{k: v.to(cihaz) for k, v in g.items()}, labels=y.to(cihaz)).loss
            opt.zero_grad(set_to_none=True)
            olcek.scale(kayip).backward()
            olcek.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            olcek.step(opt)
            olcek.update()
            plan.step()
            sayac += 1
            kayip_log.append(kayip.item())
            if sayac % 200 == 0:
                print("adim %d/%d kayip %.4f sure %.0f sn" % (sayac, adim, np.mean(kayip_log[-200:]), time.time() - t0), flush=True)
            # 4 gb kartta egitim uzarsa yarida kesip o ana kadarki modeli degerlendiriyorum
            if a.sure_dk and time.time() - t0 > a.sure_dk * 60:
                durdu = True
                print("sure doldu, adim", sayac, flush=True)
                break
        pdog = tahmin(model, dogrulama, tok, a.uzunluk, cihaz)
        f1 = f1_score(dogrulama["y"], pdog > 0.5, average="macro")
        print("epoch", e + 1, "dogrulama f1", round(f1, 4), flush=True)
        if f1 > en_iyi:
            en_iyi = f1
            Path(a.kayit).mkdir(parents=True, exist_ok=True)
            model.save_pretrained(a.kayit)
            tok.save_pretrained(a.kayit)
        if durdu:
            break
    egitim_sn = time.time() - t0

    model = AutoModelForSequenceClassification.from_pretrained(a.kayit).to(cihaz)
    t = time.time()
    pt = tahmin(model, test, tok, a.uzunluk, cihaz)
    sure = (time.time() - t) / len(test) * 1000
    sonuc = {
        "dogruluk": round(accuracy_score(test["y"], pt > 0.5), 4),
        "makro_f1": round(f1_score(test["y"], pt > 0.5, average="macro"), 4),
        "dogrulama_f1": round(en_iyi, 4),
        "egitim_dk": round(egitim_sn / 60, 1),
        "ornek_basina_ms": round(sure, 3),
        "adim": sayac, "planlanan_adim": adim, "gorulen_ornek": min(sayac * a.batch, a.epoch * len(egitim)), "batch": a.batch, "uzunluk": a.uzunluk, "lr": a.lr, "epoch": a.epoch,
        "egitim": len(egitim), "test": len(test),
        "cihaz": torch.cuda.get_device_name(0) if cihaz == "cuda" else "cpu",
    }
    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/berturk.json").write_text(json.dumps(sonuc, indent=2), encoding="utf-8")
    np.save("sonuclar/kayip.npy", np.array(kayip_log, np.float32))
    test.assign(berturk=(pt > 0.5).astype(int), berturk_olasilik=pt).to_csv("sonuclar/tahmin_berturk.csv", index=False)
    print(json.dumps(sonuc), flush=True)
