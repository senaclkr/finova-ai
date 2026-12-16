import os
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.getenv("FINOVA_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Finova AI — Finansal Karar Destek",
    page_icon="📊",
    layout="wide",
)

KALEM_ETIKETLERI = {
    "donen_varliklar": "Dönen Varlıklar",
    "kisa_vadeli_yukumlulukler": "Kısa Vadeli Yükümlülükler",
    "uzun_vadeli_yukumlulukler": "Uzun Vadeli Yükümlülükler",
    "toplam_yukumlulukler": "Toplam Yükümlülükler",
    "ozkaynaklar": "Özkaynaklar",
    "hasilat": "Hasılat (Net Satışlar)",
    "brut_kar": "Brüt Kâr (Zarar)",
    "net_donem_kari": "Net Dönem Kârı (Zararı)",
}

EXAMPLE_QUESTIONS = [
    "Likidite, kârlılık ve borçluluk oranlarını yönetici özeti şeklinde yorumla.",
    "Dipnotlarda şirketin finansal borçları, kredileri veya teminat/ipotek durumu hakkında ne bilgi var?",
    "Dipnotlarda belirtilen davalar, vergi riskleri veya karşılıklar nelerdir?",
]


def format_tl(val: Optional[float]) -> str:
    if val is None:
        return "Veri Yok"
    formatted = f"{val:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{formatted} TL"


def format_ratio(val: Optional[float], suffix: str = "") -> str:
    if val is None:
        return "—"
    formatted = f"{val:.2f}".replace(".", ",")
    return f"{formatted}{suffix}"


def fetch_health() -> Optional[Dict[str, Any]]:
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=4)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


def fetch_state() -> Optional[Dict[str, Any]]:
    try:
        resp = requests.get(f"{API_BASE_URL}/state", timeout=4)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


def send_question(question: str) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner("Finova AI finansal verileri ve dipnotları analiz ediyor..."):
        try:
            resp = requests.post(
                f"{API_BASE_URL}/ask",
                json={"question": question, "top_k": 8},
                timeout=90,
            )
            if resp.status_code == 200:
                data = resp.json()
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": data.get("answer", ""),
                        "masked_question": data.get("masked_question", ""),
                        "sources": data.get("sources", []),
                    }
                )
            else:
                detail = resp.json().get("detail", resp.text)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": f"⚠️ Hata ({resp.status_code}): {detail}",
                        "sources": [],
                    }
                )
        except Exception as exc:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": f"⚠️ Backend sunucusuna ulaşılamadı: {exc}",
                    "sources": [],
                }
            )


if "messages" not in st.session_state:
    st.session_state.messages = []

if "financial_data" not in st.session_state:
    state = fetch_state()
    st.session_state.financial_data = state.get("financial_data") if state else None


# --- SOL MENÜ (SIDEBAR) ---
with st.sidebar:
    st.title("📊 Finova AI")
    st.caption("Üretim Ölçekli KOBİ'ler için Deterministik + RAG Finansal Asistan")
    st.divider()

    st.subheader("1. Belge Yükleme")
    excel_file = st.file_uploader(
        "Finansal Tablo (KAP .xls / .xlsx)",
        type=["xls", "xlsx"],
        key="excel_uploader",
    )
    pdf_file = st.file_uploader(
        "Finansal Dipnotlar (.pdf)",
        type=["pdf"],
        key="pdf_uploader",
    )
    company_names_input = st.text_input(
        "Maskelenecek Şirket İsimleri (virgülle ayırın)",
        value="Bantaş, BNTAS, Bandırma Ambalaj",
        help="LLM'e gönderilmeden önce bu isimler [SIRKET_ADI] olarak maskelenir.",
    )

    if st.button("Belgeleri İşle ve Analiz Et", type="primary", use_container_width=True):
        if excel_file is None and pdf_file is None:
            st.warning("Lütfen en az bir Excel veya PDF dosyası seçin.")
        else:
            files: Dict[str, Any] = {}
            if excel_file is not None:
                files["excel_file"] = (excel_file.name, excel_file.getvalue())
            if pdf_file is not None:
                files["pdf_file"] = (pdf_file.name, pdf_file.getvalue())

            with st.spinner("Belgeler işleniyor, maskeleniyor ve indeksleniyor..."):
                try:
                    resp = requests.post(
                        f"{API_BASE_URL}/upload",
                        files=files,
                        data={"company_names": company_names_input},
                        timeout=120,
                    )
                    if resp.status_code == 200:
                        result = resp.json()
                        if result.get("financial_data") is not None:
                            st.session_state.financial_data = result["financial_data"]
                        st.success(
                            f"Belgeler başarıyla işlendi! ({result.get('indexed_chunks', 0)} dipnot parçası indekslendi)"
                        )
                    else:
                        detail = resp.json().get("detail", resp.text)
                        st.error(f"Yükleme hatası: {detail}")
                except Exception as exc:
                    st.error(f"Sunucu bağlantı hatası: {exc}")

    st.divider()
    st.subheader("2. Sistem Durumu (/health)")
    health = fetch_health()
    if health is None:
        st.error("🔴 FastAPI sunucusu çevrimdışı")
        st.caption(f"Adres: {API_BASE_URL}")
    else:
        fin_ok = health.get("financial_loaded", False)
        chunks = health.get("indexed_chunks", 0)
        mongo_ok = health.get("mongo_connected", False)
        mongo_error = health.get("mongo_error")
        gemini_ok = health.get("gemini_api_key_set", False)

        st.markdown(f"- **Finansal Tablo:** {'🟢 Yüklü' if fin_ok else '⚪ Yüklenmedi'}")
        if health.get("excel_file"):
            st.caption(f"  ↳ `{health['excel_file']}`")
        st.markdown(f"- **İndeksli Dipnot:** {'🟢' if chunks > 0 else '⚪'} **{chunks}** parça")
        if health.get("pdf_file"):
            st.caption(f"  ↳ `{health['pdf_file']}`")
        if mongo_ok:
            st.markdown("- **Depolama:** 🟢 MongoDB Atlas (Bağlı)")
        else:
            st.markdown("- **Depolama:** 🟡 Yerel Önbellek (rag_cache.json)")
            if mongo_error:
                st.caption(f"  ↳ MongoDB hatası: `{mongo_error}`")
        st.markdown(
            f"- **Gemini API Anahtarı:** {'🟢 Tanımlı' if gemini_ok else '🔴 Eksik (.env kontrol edin)'}"
        )

    if st.button("Sohbeti Temizle", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --- ANA EKRAN ÜST KISIM: KPI KARTLARI VE HAM KALEMLER ---
st.header("Finansal Karar Destek Paneli")

financial_data = st.session_state.get("financial_data")
ratios = financial_data.get("finansal_oranlar", {}) if financial_data else {}
kalemler = financial_data.get("kalemler_tl", {}) if financial_data else {}

kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
with kpi_col1:
    st.metric("Cari Oran", format_ratio(ratios.get("cari_oran"), "x"))
with kpi_col2:
    st.metric("Brüt Kâr Marjı", format_ratio(ratios.get("brut_kar_marji_yuzde"), "%"))
with kpi_col3:
    st.metric("Net Kâr Marjı", format_ratio(ratios.get("net_kar_marji_yuzde"), "%"))
with kpi_col4:
    st.metric("Borç / Özsermaye", format_ratio(ratios.get("borc_ozsermaye_orani"), "x"))

with st.expander("📋 Ham Bilanço ve Gelir Tablosu Kalemleri (TL)", expanded=False):
    if kalemler:
        rows = [
            {"Kalem": KALEM_ETIKETLERI.get(k, k), "Tutar (TL)": format_tl(v)}
            for k, v in kalemler.items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("Henüz finansal tablo yüklenmedi. Sol menüden KAP .xls/.xlsx dosyası yükleyin.")

st.divider()

# --- ANA EKRAN ALT KISIM: ÖRNEK SORULAR VE SOHBET ---
st.subheader("Finova AI Asistanı")

st.caption("Hızlı test için örnek sorulardan birine tıklayın:")
q_cols = st.columns(3)
for idx, sample_q in enumerate(EXAMPLE_QUESTIONS):
    with q_cols[idx]:
        if st.button(sample_q, key=f"sample_q_{idx}", use_container_width=True):
            send_question(sample_q)
            st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            sources: List[Dict[str, Any]] = msg.get("sources", [])
            masked_q = msg.get("masked_question", "")
            if sources or masked_q:
                with st.expander(f"🔎 Kullanılan Dipnot Parçaları ({len(sources)} kaynak)"):
                    if masked_q:
                        st.caption(f"Maskelenmiş Soru: `{masked_q}`")
                    if sources:
                        for i, src in enumerate(sources, start=1):
                            page = src.get("page", "?")
                            score = src.get("score", 0)
                            note_title = src.get("note_title", "")
                            title_suffix = f" — {note_title}" if note_title else ""
                            st.markdown(f"**{i}. Sayfa {page}{title_suffix}** _(Skor: {score})_")
                            st.write(src.get("text", ""))
                            if i < len(sources):
                                st.divider()
                    else:
                        st.info("Bu yanıt için eşleşen PDF dipnot parçası bulunamadı.")

user_input = st.chat_input("Finansal tablolar veya dipnotlar hakkında bir soru sorun...")
if user_input:
    send_question(user_input)
    st.rerun()

