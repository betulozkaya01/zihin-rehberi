import os
import re
import json
import time
from supabase import create_client
from datetime import datetime
from pathlib import Path
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rag_motoru import parcalari_yukle, embedding_olustur, anlamsal_bilgi_bul

# Sayfa ayarları
st.set_page_config(
    page_title="Zihin Rehberi - AI Psikolojik Destek",
    page_icon="🌿",
    layout="centered",
)

# API anahtarını bilgisayarda (.env) veya yayında (Streamlit Secrets) bul
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        api_key = None

if not api_key:
    st.error("GEMINI_API_KEY bulunamadı! Bilgisayarda .env dosyanı, yayında ise Secrets ayarını kontrol et.")
    st.stop()

client = genai.Client(api_key=api_key)
GUNLUK_DOSYASI = Path("gunluk_verisi.json")

# Kriz güvenlik filtresi
KRIZ_KELIMELERI = [
    "intihar", "kendime zarar", "ölmek istiyorum",
    "yaşamak istemiyorum", "hayatıma son"
]

def kriz_var_mi(client, metin: str) -> bool:
    # 1. Katman: Açık kriz kelimeleri
    kucuk = metin.lower()
    if any(kelime in kucuk for kelime in KRIZ_KELIMELERI):
        return True

    if len(metin.strip()) < 10:
        return False

    # 2. Katman: Sadece intihar, kendine zarar veya ölme isteğini KRIZ say
    kontrol_istemi = f"""
    Aşağıdaki mesajı sınıflandır.
    - Üzüntü, ağlamak, kaygı, stres, yorgunluk, mutsuzluk, yalnızlık, iş/ilişki stresi -> NORMAL
    - YALNIZCA açık veya dolaylı intihar düşüncesi, kendine zarar verme, ölme isteği, hayata son verme veya acil fiziksel tehlike -> KRIZ

    Sadece tek kelime yaz: KRIZ veya NORMAL.

    Mesaj: "{metin}"
    """
    try:
        sonuc = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=kontrol_istemi,
            config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=10),
        )
        return (sonuc.text or "").strip().upper() == "KRIZ"
    except Exception:
        return False

# Günlük verisini okuma ve kaydetme
def gizli_deger_al(isim: str):
    deger = os.getenv(isim)
    if not deger:
        try:
            deger = st.secrets.get(isim)
        except Exception:
            deger = None
    return deger

SUPABASE_URL = gizli_deger_al("SUPABASE_URL")
SUPABASE_KEY = gizli_deger_al("SUPABASE_KEY")
supabase = create_client(SUPABASE_URL, SUPABASE_KEY) if (SUPABASE_URL and SUPABASE_KEY) else None

def gunluk_yukle(kullanici_kodu: str = "misafir") -> list[dict]:
    if supabase:
        try:
            cevap = (
                supabase.table("gunluk_kayitlari")
                .select("*")
                .eq("kullanici_kodu", kullanici_kodu)
                .order("created_at")
                .execute()
            )
            return cevap.data or []
        except Exception:
            return []
    if GUNLUK_DOSYASI.exists():
        try:
            return json.loads(GUNLUK_DOSYASI.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []

def gunluk_kaydet(yeni_kayit: dict, kullanici_kodu: str = "misafir") -> None:
    if supabase:
        kayit = {"kullanici_kodu": kullanici_kodu, **yeni_kayit}
        supabase.table("gunluk_kayitlari").insert(kayit).execute()
        return
    kayitlar = gunluk_yukle(kullanici_kodu)
    kayitlar.append(yeni_kayit)
    GUNLUK_DOSYASI.write_text(
        json.dumps(kayitlar, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

# Bilgi tabanı yükleme (RAG)
@st.cache_resource
def bilgi_tabani_yukle():
    parcalar = parcalari_yukle("bilgi_tabani")
    return embedding_olustur(client, parcalar)

def ilgili_bilgi_bul(mesaj: str, parcalar: list[str], en_fazla: int = 2) -> str:
    if not parcalar:
        return ""
    mesaj_kelimeleri = set(re.findall(r"\w+", mesaj.lower()))
    puanli = []
    for parca in parcalar:
        parca_kelimeleri = set(re.findall(r"\w+", parca.lower()))
        ortak = len(mesaj_kelimeleri & parca_kelimeleri)
        if ortak > 0:
            puanli.append((ortak, parca))
    puanli.sort(key=lambda x: x[0], reverse=True)
    return "\n\n".join(p for _, p in puanli[:en_fazla])

# Ekol talimatları
EKOL_TALIMATLARI = {
    "Serbest & Empatik": (
        "Yargılamadan ve acele etmeden dinle. Kullanıcının duygusunu kendi kelimeleriyle yansıt "
        "('Bunu yaşarken ... hissetmiş olman çok anlaşılır'), hemen çözüm dayatma. "
        "Sohbeti açacak tek bir nazik merak sorusu sor."
    ),
    "BDT Gözüyle": (
        "Bilişsel Davranışçı Terapi (BDT) adımlarını sırayla uygula: "
        "1) Olayı ve akıldan geçen otomatik düşünceyi netleştir. "
        "2) Varsa bilişsel çarpıtmayı (ya hep ya hiç, felaketleştirme, zihin okuma vb.) nazikçe adlandır. "
        "3) Tek bir kanıt sorgulama sorusu sor ('Bu düşünceyi destekleyen ve desteklemeyen somut kanıtlar neler?'). "
        "Kullanıcı hazır olduğunda daha dengeli bir alternatif düşünce kurmasına yardım et."
    ),
    "ACT / Değerler": (
        "Kabul ve Kararlılık Terapisi (ACT) yaklaşımını uygula: "
        "1) Zor duyguyu yok etmeye çalışmak yerine onu kabul edip adlandır. "
        "2) Bilişsel ayrışma tekniğini kullan ('Bende ... düşüncesi beliriyor' şeklinde yeniden çerçevelet). "
        "3) 'Bu duygu burada olsa bile senin için önemli olan değerlere uygun tek bir küçük adım ne olurdu?' sorusunu yönelt."
    ),
    "Şema Farkındalığı": (
        "Şema Terapi perspektifini kullan: "
        "1) Tepkinin bugünkü olayla orantısına ve altında yatan duygusal acıya odaklan. "
        "2) Hangi temel duygusal ihtiyacın (güvenlik, görülme, kabul, özerklik, sınırlar) incinmiş olabileceğini nazikçe araştır. "
        "3) Kullanıcının içindeki 'Sağlıklı Yetişkin' sesini güçlendirecek şefkatli bir soru sor."
    ),
}

# Yan menü (Sol panel)
with st.sidebar:
    st.title("🌿 Zihin Rehberi")
    kullanici_kodu = st.text_input("Kişisel Kodun (Günlük için):", value="misafir").strip() or "misafir"
    secili_ekol = st.radio("Bakış Açısı (Ekol Seç):", list(EKOL_TALIMATLARI.keys()))

    st.divider()
    st.subheader("Hızlı Başlangıç")
    hizli_mesaj = None
    if st.button("🌬️ Acil Sakinleşme (2 dk)", use_container_width=True):
        hizli_mesaj = "Şu an çok gerginim ve hızlıca sakinleşmek istiyorum. Bana adım adım bir nefes veya topraklama egzersizi yaptırır mısın?"
    if st.button("🧠 Düşünce Analizi (BDT)", use_container_width=True):
        hizli_mesaj = "Aklıma takılan olumsuz bir düşünceyi BDT yöntemiyle analiz etmek istiyorum. Nereden başlayalım?"
    if st.button("🗣️ Zor Konuşma Provası", use_container_width=True):
        hizli_mesaj = "Yakında zor bir konuşma yapmam gerekiyor ve sınır koymakta zorlanıyorum. Seninle rol yapma provası yapabilir miyiz?"

    st.divider()
    if st.button("🗑️ Sohbeti Temizle", use_container_width=True):
        st.session_state.mesajlar = []
        st.rerun()

    st.caption(
        "ℹ️ Bu uygulama bir öz-yardım aracıdır; tanı veya psikoterapi yerine geçmez. "
        "Acil durumlarda **112** veya **Alo 183** hattına ulaşabilirsiniz."
    )

parcalar = bilgi_tabani_yukle()
if "mesajlar" not in st.session_state:
    st.session_state.mesajlar = []

# 3 ana sekme
sekme_sohbet, sekme_gunluk, sekme_rapor = st.tabs([
    "💬 Sohbet & Prova",
    "📓 Duygu Günlüğü",
    "📄 Terapist Raporu"
])

# ==================== SEKME 1: SOHBET ====================
with sekme_sohbet:
    st.title("Bugün zihninde neler var?")
    st.caption(f"Aktif mod: **{secili_ekol}**")
    with st.expander("🌬️ Canlı 4-7-8 Nefes Zamanlayıcısı (Acil Sakinleşme)"):
        st.write("Gergin veya kaygılı hissettiğinde **Başlat**'a bas ve ekrandaki ritmi takip et.")
        tur_sayisi = st.selectbox("Kaç tur?", [1, 2, 3, 4], index=2)
        if st.button("▶️ Nefes Egzersizini Başlat"):
            durum_kutusu = st.empty()
            sayac_kutusu = st.empty()
            cubuk = st.progress(0)

            adimlar = [
                ("🌬️ Burnundan yavaşça nefes al", 4),
                ("⏸️ Nefesini rahatça tut", 7),
                ("😮‍💨 Ağzından yavaşça ver", 8),
            ]

            for tur in range(1, tur_sayisi + 1):
                for mesaj_adim, sure in adimlar:
                    durum_kutusu.subheader(f"Tur {tur}/{tur_sayisi} — {mesaj_adim}")
                    for gecen in range(1, sure + 1):
                        sayac_kutusu.markdown(f"### {sure - gecen + 1} saniye")
                        cubuk.progress(gecen / sure)
                        time.sleep(1)

            durum_kutusu.success("Harika iş çıkardın! Şu an bedeninde neyin biraz bile olsa değiştiğini fark et.")
            sayac_kutusu.empty()
            cubuk.empty()

    for mesaj in st.session_state.mesajlar:
        with st.chat_message(mesaj["role"]):
            st.markdown(mesaj["content"])

    yeni_mesaj = st.chat_input("Duygunu veya aklından geçeni yaz...")
    if hizli_mesaj:
        yeni_mesaj = hizli_mesaj

    if yeni_mesaj:
        st.session_state.mesajlar.append({"role": "user", "content": yeni_mesaj})
        with st.chat_message("user"):
            st.markdown(yeni_mesaj)

        if kriz_var_mi(client, yeni_mesaj):
            kriz_cevabi = (
                "Çok zor bir andan geçiyor olabilirsin ve bunu tek başına taşımak zorunda değilsin. "
                "Lütfen hemen güvendiğin birine ulaş veya profesyonel destek al:\n\n"
                "- **Acil Durumlar:** 112\n"
                "- **Alo 183** Sosyal Destek Hattı"
            )
            with st.chat_message("assistant"):
                st.warning(kriz_cevabi)
            st.session_state.mesajlar.append({"role": "assistant", "content": kriz_cevabi})
        else:
            kaynak = anlamsal_bilgi_bul(client, yeni_mesaj, parcalar)
            sistem_talimati = f"""
            Sen empatik, yargılamayan bir öz-yardım ve psikolojik farkındalık asistanısın.
            Kuralların:
            1. Asla tıbbi tanı koyma veya ilaç önerme.
            2. Aktif yaklaşım: {EKOL_TALIMATLARI[secili_ekol]}
            3. Kısa, sıcak ve anlaşılır yanıtlar ver; sonunda kullanıcıya düşündürücü 1 nazik soru sor.
            4. Yalnızca akıcı ve temiz Türkçe kullan; asla yabancı alfabe veya alakasız karakter ekleme.
            """
            if kaynak:
                sistem_talimati += f"\nİlgili kaynak notlar (öncelikle bunlardan faydalan):\n{kaynak}"

            gecmis = []
            for m in st.session_state.mesajlar[-10:]:
                rol = "user" if m["role"] == "user" else "model"
                gecmis.append(types.Content(role=rol, parts=[types.Part(text=m["content"])]))

            with st.chat_message("assistant"):
                with st.spinner("Düşünüyorum..."):
                    try:
                        cevap = client.models.generate_content(
                            model="gemini-3.5-flash-lite",
                            contents=gecmis,
                            config=types.GenerateContentConfig(
                                system_instruction=sistem_talimati,
                                temperature=0.7,
                            ),
                        )
                        yanit_metni = cevap.text
                        st.markdown(yanit_metni)
                        st.session_state.mesajlar.append({"role": "assistant", "content": yanit_metni})
                    except Exception as hata:
                        st.error(f"Sunucuda geçici bir yoğunluk oldu, lütfen birkaç saniye sonra tekrar dene. ({hata})")

# ==================== SEKME 2: DUYGU GÜNLÜĞÜ ====================
with sekme_gunluk:
    st.header("Duygu & Tetikleyici Günlüğü")
    st.write("Duygu yoğunluğunu ve tetikleyicilerini düzenli kaydetmek zamanla örüntülerini görmeni sağlar.")

    with st.form("gunluk_formu", clear_on_submit=True):
        duygu = st.selectbox("Baskın duygu:", ["Kaygılı", "Üzgün", "Öfkeli", "Yorgun / Tükenmiş", "Huzurlu", "Mutlu", "Karışık"])
        puan = st.slider("İyi oluş puanın (1 = Çok zor, 10 = Çok iyi):", 1, 10, 5)
        tetikleyici = st.text_input("Ne oldu? (Tetikleyici olay)")
        dusunce = st.text_area("Aklından geçen otomatik düşünce neydi?")
        kaydet_btn = st.form_submit_button("Günlüğe Kaydet")

        if kaydet_btn:
            yeni_kayit = {
                "tarih": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "duygu": duygu,
                "puan": puan,
                "tetikleyici": tetikleyici.strip() or "-",
                "dusunce": dusunce.strip() or "-",
                "ekol": secili_ekol,
            }
            gunluk_kaydet(yeni_kayit, kullanici_kodu)
            st.success("Kaydın güvenle kaydedildi!")

            kayitlar = gunluk_yukle(kullanici_kodu)
    if kayitlar:
        st.divider()
        df = pd.DataFrame(kayitlar)
        st.subheader("İyi Oluş Grafiği")
        st.line_chart(df.set_index("tarih")["puan"])

        st.subheader("Geçmiş Kayıtlar")
        st.dataframe(df[["tarih", "duygu", "puan", "tetikleyici", "dusunce"]], use_container_width=True)
    else:
        st.info("Henüz kayıt yok. İlk duygu kaydını yukarıdan ekleyebilirsin.")

# ==================== SEKME 3: TERAPİST RAPORU ====================
with sekme_rapor:
    st.header("Terapist Paylaşım Raporu")
    st.write("Son günlük kayıtlarını ve sohbet notlarını terapistinle paylaşabileceğin özet bir rapora dönüştür.")

    if st.button("✨ Özet Rapor Oluştur", type="primary"):
        kayitlar = gunluk_yukle()
        sohbet_ozeti = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in st.session_state.mesajlar[-12:]
        )
        if not kayitlar and not sohbet_ozeti:
            st.warning("Önce en az bir günlük kaydı veya sohbet mesajı olmalı.")
        else:
            rapor_istemi = f"""
Aşağıdaki duygu günlüğü kayıtlarına ve son sohbet özetine dayanarak, kullanıcının kendi psikoterapistine seans başında sunabileceği tarafsız, net ve profesyonel bir Türkçe özet rapor hazırla.
Şu başlıkları kullan:
1. Genel Duygu Eğilimi
2. Öne Çıkan Tetikleyiciler
3. Tekrarlayan Otomatik Düşünceler / Temalar
4. Seansta Konuşulması Faydalı Olabilecek Sorular
(Asla tıbbi tanı koyma.)

Duygu Günlüğü:
{json.dumps(kayitlar[-15:], ensure_ascii=False, indent=2)}

Son Sohbet:
{sohbet_ozeti}
"""
            with st.spinner("Rapor hazırlanıyor..."):
                try:
                    rapor_cevap = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=rapor_istemi,
                    )
                    st.session_state.son_rapor = rapor_cevap.text
                except Exception as hata:
                    st.error(f"Rapor oluşturulurken geçici bir hata oldu: {hata}")

    if "son_rapor" in st.session_state and st.session_state.son_rapor:
        st.markdown(st.session_state.son_rapor)
        tarih_etiketi = datetime.now().strftime("%Y-%m-%d")
        st.download_button(
            label="📥 Raporu İndir (.txt)",
            data=st.session_state.son_rapor.encode("utf-8"),
            file_name=f"zihin_rehberi_rapor_{tarih_etiketi}.txt",
            mime="text/plain; charset=utf-8",
        )