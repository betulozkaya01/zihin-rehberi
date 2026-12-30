import math
import re
from pathlib import Path

# İki vektör arasındaki anlamsal benzerliği hesaplar (0 ile 1 arası)
def kosinus_benzerligi(v1: list[float], v2: list[float]) -> float:
    carpim = sum(a * b for a, b in zip(v1, v2))
    boy1 = math.sqrt(sum(a * a for a in v1))
    boy2 = math.sqrt(sum(b * b for b in v2))
    if boy1 == 0 or boy2 == 0:
        return 0.0
    return carpim / (boy1 * boy2)

# bilgi_tabani klasöründeki tüm .txt dosyalarını parçalara böler
def parcalari_yukle(klasor_yolu: str = "bilgi_tabani") -> list[dict]:
    parcalar = []
    klasor = Path(klasor_yolu)
    if not klasor.exists():
        return parcalar
    for dosya in klasor.glob("*.txt"):
        icerik = dosya.read_text(encoding="utf-8")
        for bolum in icerik.split("\n\n"):
            temiz = bolum.strip()
            if temiz:
                parcalar.append({"kaynak": dosya.name, "metin": temiz})
    return parcalar

# Her parça için embedding (anlam vektörü) üretir
def embedding_olustur(client, parcalar: list[dict]) -> list[dict]:
    for parca in parcalar:
        try:
            sonuc = client.models.embed_content(
                model="gemini-embedding-001",
                contents=parca["metin"],
            )
            parca["vektor"] = sonuc.embeddings[0].values
        except Exception:
            parca["vektor"] = None
    return parcalar

# Anlamsal arama (API geçici hata verirse kelime eşleşmesine düşer)
def anlamsal_bilgi_bul(client, mesaj: str, parcalar: list[dict], en_fazla: int = 2) -> str:
    if not parcalar:
        return ""

    # Önce anlam vektörü ile dene
    try:
        sorgu_vektor = client.models.embed_content(
            model="gemini-embedding-001",
            contents=mesaj,
        ).embeddings[0].values

        puanli = []
        for p in parcalar:
            if p.get("vektor"):
                benzerlik = kosinus_benzerligi(sorgu_vektor, p["vektor"])
                puanli.append((benzerlik, p["metin"]))

        if puanli:
            puanli.sort(key=lambda x: x[0], reverse=True)
            secilenler = [metin for skor, metin in puanli[:en_fazla] if skor > 0.35]
            return "\n\n".join(secilenler)
    except Exception:
        pass

    # Yedek: kelime eşleştirme
    mesaj_kelimeleri = set(re.findall(r"\w+", mesaj.lower()))
    puanli = []
    for p in parcalar:
        parca_kelimeleri = set(re.findall(r"\w+", p["metin"].lower()))
        ortak = len(mesaj_kelimeleri & parca_kelimeleri)
        if ortak > 0:
            puanli.append((ortak, p["metin"]))
    puanli.sort(key=lambda x: x[0], reverse=True)
    return "\n\n".join(metin for _, metin in puanli[:en_fazla])