import re
import json
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
import pandas as pd


def normalize_tr(text: str) -> str:
    """Türkçe karakterleri, gizli HTML boşluklarını ve satır sonlarını temizler."""
    if not isinstance(text, str):
        return ""
    text = text.replace("\xa0", " ").replace("\n", " ").replace("\r", " ")
    text = text.replace("İ", "i").replace("I", "i").replace("ı", "i").lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text).strip()


def parse_tr_number(val: Any) -> Optional[float]:
    """KAP tablolarındaki '1.250.430' veya '(45.200)' formatındaki sayıları float'a çevirir."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).replace("\xa0", " ").strip()
    if not s or s in {"-", "--", "nan", "None", "NaN"}:
        return None

    is_negative = False
    if s.startswith("(") and s.endswith(")"):
        is_negative = True
        s = s[1:-1].strip()
    elif s.startswith("-"):
        is_negative = True
        s = s[1:].strip()

    s = re.sub(r"[^\d.,]", "", s)
    if not s:
        return None

    if "." in s and "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif "." in s:
        parts = s.split(".")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3):
            s = s.replace(".", "")
    elif "," in s:
        s = s.replace(",", ".")

    try:
        num = float(s)
        return -num if is_negative else num
    except ValueError:
        return None


def load_financial_tables(file_path: str) -> List[pd.DataFrame]:
    """KAP .xls (HTML tabanlı) veya standart .xlsx dosyalarındaki tüm tabloları okur."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dosya bulunamadı: {file_path}")

    for enc in ("utf-8", "windows-1254", "iso-8859-9"):
        try:
            tables = pd.read_html(str(path), encoding=enc)
            if tables:
                return tables
        except Exception:
            continue

    try:
        sheets = pd.read_excel(str(path), sheet_name=None)
        return list(sheets.values())
    except Exception as exc:
        raise ValueError(f"Finansal tablo okunamadı ({path.name}): {exc}") from exc


def find_dipnot_columns(df: pd.DataFrame) -> Set[int]:
    """Tablodaki 'Dipnot' referans sütunlarının indekslerini bulur."""
    dipnot_cols: Set[int] = set()
    for col_idx, col_name in enumerate(df.columns):
        if "dipnot" in normalize_tr(str(col_name)):
            dipnot_cols.add(col_idx)

    for _, row in df.head(8).iterrows():
        for col_idx, val in enumerate(row.values):
            if "dipnot" in normalize_tr(str(val)):
                dipnot_cols.add(col_idx)

    return dipnot_cols


def extract_metric(tables: List[pd.DataFrame], target_keywords: List[str]) -> Optional[float]:
    """Anahtar kelimeleri öncelik sırasıyla arar, Dipnot sütununu atlayıp Cari Dönem tutarını döner."""
    norm_targets = [normalize_tr(k) for k in target_keywords]

    for target in norm_targets:
        for df in tables:
            if df.empty or df.shape[1] < 2:
                continue

            dipnot_cols = find_dipnot_columns(df)

            for _, row in df.iterrows():
                row_values = list(row.values)
                label_col_idx = None

                for idx in range(min(6, len(row_values))):
                    if idx in dipnot_cols:
                        continue
                    cell_norm = normalize_tr(str(row_values[idx]))
                    if not cell_norm:
                        continue
                    if target == cell_norm or target in cell_norm:
                        label_col_idx = idx
                        break

                if label_col_idx is not None:
                    candidates: List[float] = []
                    for col_idx in range(label_col_idx + 1, len(row_values)):
                        if col_idx in dipnot_cols:
                            continue
                        num = parse_tr_number(row_values[col_idx])
                        if num is not None:
                            candidates.append(num)

                    if not candidates:
                        continue

                    if len(candidates) >= 2 and abs(candidates[0]) < 100 and abs(candidates[1]) >= 1000:
                        return candidates[1]

                    return candidates[0]

    return None


def calculate_financial_ratios(file_path: str) -> Dict[str, Any]:
    """KAP finansal tablosundan temel kalemleri çeker ve deterministik oranları hesaplar."""
    tables = load_financial_tables(file_path)

    metrics = {
        "donen_varliklar": extract_metric(
            tables, ["toplam donen varliklar", "donen varliklar toplami", "donen varliklar"]
        ),
        "kisa_vadeli_yukumlulukler": extract_metric(
            tables, ["toplam kisa vadeli yukumlulukler", "kisa vadeli yukumlulukler toplami", "kisa vadeli yukumlulukler"]
        ),
        "uzun_vadeli_yukumlulukler": extract_metric(
            tables, ["toplam uzun vadeli yukumlulukler", "uzun vadeli yukumlulukler toplami", "uzun vadeli yukumlulukler"]
        ),
        "toplam_yukumlulukler": extract_metric(
            tables, ["toplam yukumlulukler", "yukumlulukler toplami"]
        ),
        "ozkaynaklar": extract_metric(
            tables, ["toplam ozkaynaklar", "ozkaynaklar toplami", "ozkaynaklar"]
        ),
        "hasilat": extract_metric(
            tables, ["hasilat", "satis gelirleri", "brut satislar", "net satislar"]
        ),
        "brut_kar": extract_metric(
            tables, ["brut kar (zarar)", "ticari faaliyetlerden brut kar (zarar)", "brut kar"]
        ),
        "net_donem_kari": extract_metric(
            tables,
            [
                "donem kari (zarari)",
                "net donem kari (zarari)",
                "donem net kari (zarari)",
                "surdurulen faaliyetler donem kari (zarari)",
                "ana ortaklik paylari",
            ],
        ),
    }

    if metrics["toplam_yukumlulukler"] is None:
        kv = metrics["kisa_vadeli_yukumlulukler"]
        uv = metrics["uzun_vadeli_yukumlulukler"]
        if kv is not None and uv is not None:
            metrics["toplam_yukumlulukler"] = kv + uv

    ratios: Dict[str, Optional[float]] = {}

    if metrics["donen_varliklar"] is not None and metrics["kisa_vadeli_yukumlulukler"]:
        ratios["cari_oran"] = round(
            metrics["donen_varliklar"] / metrics["kisa_vadeli_yukumlulukler"], 2
        )
    else:
        ratios["cari_oran"] = None

    if metrics["brut_kar"] is not None and metrics["hasilat"]:
        ratios["brut_kar_marji_yuzde"] = round(
            (metrics["brut_kar"] / metrics["hasilat"]) * 100, 2
        )
    else:
        ratios["brut_kar_marji_yuzde"] = None

    if metrics["net_donem_kari"] is not None and metrics["hasilat"]:
        ratios["net_kar_marji_yuzde"] = round(
            (metrics["net_donem_kari"] / metrics["hasilat"]) * 100, 2
        )
    else:
        ratios["net_kar_marji_yuzde"] = None

    if metrics["toplam_yukumlulukler"] is not None and metrics["ozkaynaklar"]:
        ratios["borc_ozsermaye_orani"] = round(
            metrics["toplam_yukumlulukler"] / metrics["ozkaynaklar"], 2
        )
    else:
        ratios["borc_ozsermaye_orani"] = None

    return {
        "status": "success",
        "kalemler_tl": metrics,
        "finansal_oranlar": ratios,
    }


def anonymize_text(text: str, company_names: Optional[List[str]] = None) -> str:
    """LLM API'sine gönderilmeden önce şirket unvanı, VKN ve IBAN bilgilerini maskeler."""
    masked = text
    if company_names:
        for name in company_names:
            if name.strip():
                masked = re.sub(re.escape(name), "[SIRKET_ADI]", masked, flags=re.IGNORECASE)

    masked = re.sub(
        r"\b[A-ZÇĞİÖŞÜ][A-ZÇĞİÖŞÜa-zçğıöşü0-9 \t\.\-&]{2,80}[ \t]+(?:SANAYİ VE TİCARET[ \t]+)?(?:ANONİM ŞİRKETİ|LİMİTED ŞİRKETİ|A\.Ş\.|LTD\.[ \t]*ŞTİ\.|SANAYİ VE TİCARET(?:[ \t]+A\.Ş\.)?)(?:[ \t]+VE BAĞLI ORTAKLIĞI)?",
        "[SIRKET_ADI]",
        masked,
        flags=re.IGNORECASE,
    )
    masked = re.sub(r"\bTR\d{2}(?:\s?\d{4}){5}\s?\d{2}\b", "[IBAN_GIZLI]", masked)
    masked = re.sub(r"\b\d{10,11}\b", "[VKN_TCKN_GIZLI]", masked)
    return masked


if __name__ == "__main__":
    sample_file = Path("/Users/senanurceliker/Downloads/2026-Tum Donemler-2/BNTAS_1689107_2026_3.xls")
    result = calculate_financial_ratios(str(sample_file))
    print(json.dumps(result, ensure_ascii=False, indent=2))

