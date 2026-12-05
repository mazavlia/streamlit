# -*- coding: utf-8 -*-
"""
streamlit_app.py
Веб-приложение рекомендательной системы вакансий. Версия 7.10 (Final).

Ключевые изменения относительно v7.9:
    1. Формат работы (🏠 job_format_norm) добавлен во ВСЕ карточки:
       - выдача поиска;
       - рекомендации (внутри expander);
       - target-вакансия на темно-зеленом фоне.
    2. Фон target-вакансии слегка осветлён для лучшей контрастности текста.
"""

import re
from pathlib import Path
from urllib.parse import urlparse
from html import escape

import streamlit as st
import pandas as pd
import numpy as np
import faiss
import streamlit.components.v1 as components


BASE_DIR = Path(__file__).resolve().parent


def resolve_data_dir() -> Path:
    for candidate in [BASE_DIR / "data", Path("/app/data"), Path("/opt/airflow/data")]:
        if candidate.exists():
            return candidate
    return BASE_DIR / "data"


DATA_DIR = resolve_data_dir()

SEARCH_MULTIPLIER = 5
K_DEFAULT = 10
MIN_SIMILARITY = 0.5
SKILL_WEIGHT = 0.2
COSINE_WEIGHT = 0.8
LEVEL_PENALTY_LOOSE = 0.05
DESC_PREVIEW_LEN = 300


DOMAIN_MAPPING = {
    "careerspace.app": "careerspace", "getmatch.ru": "getmatch",
    "career.habr.com": "habr", "habr.com": "habr", "rabota.ru": "rabota",
    "remote-job.ru": "remote-job", "superjob.ru": "superjob",
    "trudvsem.ru": "trudvsem", "vseti.app": "vseti", "yandex.ru": "yandex",
    "career.yandex.ru": "yandex", "zarplata.ru": "zarplata",
    "hh.ru": "hh", "careerist.ru": "careerist", "team.vk.company": "vk",
    "rabota.sber.ru": "sber", "tinkoff.ru": "tinkoff", "russiandrone.ru": "rusdrone",
}

FORMAT_MAPPING = {
    "удалённо": "Удаленно", "удаленно": "Удаленно", "remote": "Удаленно",
    "дистанцион": "Удаленно", "гибрид": "Гибрид", "hybrid": "Гибрид",
    "офис": "Офис", "office": "Офис", "полный рабочий день": "Офис",
}

SPEC_FULL = {
    "DE": "Инженер данных (Data Engineer)", "DA": "Аналитик данных (Data Analyst)",
    "DS": "Data Scientist", "DEV": "DevOps инженер", "QA": "Инженер по тестированию",
    "Front": "Фронтенд-разработчик", "Back": "Бэкенд-разработчик",
    "Full": "Fullstack-разработчик", "SA": "Системный аналитик",
    "BA": "Бизнес-аналитик", "ProjM": "Менеджер проектов",
    "DMS": "Цифровой маркетолог", "UXUI": "UI/UX дизайнер",
    "1C_Dev": "Разработчик 1C", "1C_Spec": "Специалист 1C",
    "UAS": "Специалист по БАС/БПЛА",
    "OTHER_TECH": "Прочие технические специалисты",
    "UNKNOWN": "Не определено",
}


CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    #MainMenu {visibility: hidden;} footer {visibility: hidden;}
    .stApp { --primary-color: #10b981 !important; background-color: #ffffff; }
    section[data-testid="stSidebar"] {
        background-color: #f7fdf9 !important; border-right: 1px solid #d1fae5 !important;
    }

    /* ===== ЕДИНАЯ КАРТОЧКА ВАКАНСИИ ===== */
    .unified-vacancy-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #10b981;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
        box-shadow: 0 2px 8px rgba(0,0,0,.05);
        transition: all .2s ease;
    }
    .unified-vacancy-card:hover {
        border-color: #a7f3d0;
        box-shadow: 0 4px 14px rgba(16,185,129,.12);
    }
    
    .vacancy-title-row {
        display: flex; justify-content: space-between; align-items: flex-start;
        gap: 12px; margin-bottom: 12px;
    }
    .vacancy-title {
        font-size: 1.1rem; font-weight: 600; color: #1e293b;
        line-height: 1.4; margin: 0; flex: 1;
    }
    .exp-badge-inline {
        display: inline-block; padding: 4px 12px; border-radius: 12px;
        font-size: .72rem; font-weight: 600; text-transform: uppercase;
        letter-spacing: .3px; white-space: nowrap;
    }
    .exp-Junior { background-color: #fef3c7; color: #92400e; }
    .exp-Middle { background-color: #dbeafe; color: #1e40af; }
    .exp-Senior { background-color: #ede9fe; color: #5b21b6; }
    .exp-Неизвестно { background-color: #f1f5f9; color: #64748b; }

    .vacancy-meta {
        display: flex; flex-wrap: wrap; gap: 14px;
        font-size: .85rem; color: #64748b; margin-bottom: 12px;
    }
    .vacancy-meta span { display: inline-flex; align-items: center; gap: 5px; }
    
    .spec-tag {
        display: inline-block; background-color: #ecfdf5; color: #059669;
        padding: 4px 12px; border-radius: 20px;
        font-size: .75rem; font-weight: 500; margin-bottom: 12px;
    }

    .chips-container {
        display: flex; flex-wrap: wrap; gap: 6px;
        margin: 8px 0 14px 0; padding: 0;
    }
    .skill-chip {
        display: inline-flex; align-items: center;
        background-color: #ecfdf5; color: #065f46;
        border: 1px solid #a7f3d0; border-radius: 16px;
        padding: 4px 12px; font-size: .78rem; font-weight: 500;
        white-space: nowrap; transition: all .15s ease;
    }
    .chip-label {
        font-size: .8rem; font-weight: 600; color: #065f46;
        margin: 10px 0 6px 0;
    }

    .desc-box {
        background-color: #f7fdf9; border: 1px solid #d1fae5;
        border-left: 3px solid #10b981; border-radius: 8px;
        padding: 10px 14px; font-size: .85rem; color: #475569;
        line-height: 1.55; margin: 10px 0 14px 0;
    }

    .card-divider {
        height: 1px; background: linear-gradient(to right, transparent, #e2e8f0, transparent);
        margin: 14px 0 12px 0;
    }
    
    /* ===== ЦЕЛЕВАЯ КАРТОЧКА В РЕКОМЕНДАЦИЯХ (чуть светлее) ===== */
    .target-vacancy-card {
        background: linear-gradient(135deg, #047857 0%, #34d399 100%);
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 15px rgba(4, 120, 87, .2);
        position: relative;
    }
    .target-header {
        color: #ffffff;
        font-size: 1.15rem;
        font-weight: 700;
        margin: 0 0 14px 0;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .target-original-link {
        color: #d1fae5 !important;
        text-decoration: underline;
        font-size: .85rem;
        font-weight: 500;
        margin-bottom: 16px;
        display: inline-block;
    }
    .target-original-link:hover {
        color: #ffffff !important;
    }
    .target-vacancy-card .vacancy-title {
        color: #ffffff;
    }
    .target-vacancy-card .vacancy-meta {
        color: #ecfdf5;
    }
    .target-vacancy-card .spec-tag {
        background-color: rgba(255, 255, 255, .18);
        color: #ffffff;
        border: 1px solid rgba(255, 255, 255, .35);
    }
    .target-vacancy-card .chip-label {
        color: #d1fae5;
    }
    .target-vacancy-card .skill-chip {
        background-color: rgba(255, 255, 255, .14);
        color: #ffffff;
        border-color: rgba(255, 255, 255, .28);
    }
    .target-vacancy-card .skill-chip:hover {
        background-color: rgba(255, 255, 255, .22);
        border-color: #ffffff;
    }
    .target-vacancy-card .desc-box {
        background-color: rgba(255, 255, 255, .12);
        border-color: rgba(255, 255, 255, .22);
        border-left-color: #a7f3d0;
        color: #ffffff;
    }
    .target-vacancy-card .card-divider {
        background: rgba(255, 255, 255, .25);
    }
    .target-btn-open {
        display: inline-flex; align-items: center; gap: 6px;
        background-color: #ffffff !important;
        color: #047857 !important;
        border: 1px solid #ffffff !important;
        border-radius: 8px !important;
        padding: 8px 18px !important;
        font-weight: 600 !important;
        cursor: pointer; transition: all .2s ease;
        text-decoration: none !important;
        font-size: .85rem;
    }
    .target-btn-open:hover {
        background-color: #ecfdf5 !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(0,0,0,.2);
    }
    
    #recommendations { scroll-margin-top: 90px; }
    div[data-testid="stExpander"] { border: 1px solid #e2e8f0 !important; border-radius: 10px !important; margin-bottom: 10px !important; }
    div[data-testid="stExpander"] summary { background-color: #f8fafc; border-radius: 10px !important; }
    div.stButton > button[kind="primary"] { background-color: #10b981 !important; color: #ffffff !important; border: 1px solid #10b981 !important; }
    div.stButton > button[kind="primary"]:hover { background-color: #059669 !important; }
    div.stButton > button { background-color: #ffffff !important; color: #059669 !important; border: 1px solid #a7f3d0 !important; border-radius: 8px !important; font-weight: 600 !important; }
    div.stButton > button:hover { background-color: #ecfdf5 !important; border-color: #10b981 !important; }
    .vacancy-count-badge {
        display: inline-flex; align-items: center; gap: 6px;
        background-color: #ecfdf5; color: #065f46;
        padding: 6px 16px; border-radius: 20px;
        font-weight: 600; font-size: .9rem; margin-bottom: 16px;
    }
    .dev-footer { margin-top: 60px; padding: 30px 0; border-top: 1px solid #e2e8f0; text-align: center; color: #64748b; font-size: .9rem; }
    .dev-footer a { color: #059669; text-decoration: none; font-weight: 500; margin: 0 10px; }
    .dev-footer a:hover { color: #065f46; text-decoration: underline; }
    .dev-name { font-size: 1rem; font-weight: 600; color: #334155; margin-bottom: 10px; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


SCROLL_COMPONENT_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"></head>
<body style="margin:0;padding:0;">
<script>
function sendValue(type,value){window.parent.postMessage(Object.assign({isStreamlitMessage:true,type:type},value),"*");}
function onRender(event){var d=event.data;if(!d||d.type!=="streamlit:render")return;
var args=d.args||{},targetId=args.target_id||"recommendations",token=args.token||0;
function doScroll(){try{var el=window.parent.document.getElementById(targetId);
if(el){el.scrollIntoView({behavior:"smooth",block:"start"});return true;}}catch(e){}return false;}
var attempts=0,timer=setInterval(function(){attempts++;if(doScroll()||attempts>12)clearInterval(timer);},150);
sendValue("streamlit:setComponentValue",{value:token,dataType:"json"});}
window.addEventListener("message",onRender);
sendValue("streamlit:componentReady",{apiVersion:1});sendValue("streamlit:setFrameHeight",{height:0});
</script></body></html>
"""


@st.cache_resource
def get_scroll_component():
    comp_dir = BASE_DIR / "_scroll_component"
    try:
        comp_dir.mkdir(parents=True, exist_ok=True)
        idx_file = comp_dir / "index.html"
        if not idx_file.exists() or idx_file.read_text(encoding="utf-8") != SCROLL_COMPONENT_HTML:
            idx_file.write_text(SCROLL_COMPONENT_HTML, encoding="utf-8")
        return components.declare_component("job_scroll_to", path=str(comp_dir))
    except Exception:
        return None


_scroll_component = get_scroll_component()


def scroll_to_recommendations(scroll_token: int):
    if _scroll_component is not None:
        _scroll_component(target_id="recommendations", token=int(scroll_token),
                          key=f"scroll_comp_{int(scroll_token)}", default=0)


@st.cache_resource(show_spinner="Загрузка данных...")
def load_resources():
    try:
        parquet_path = DATA_DIR / "vacancies_ready" / "vacancies_latest.parquet"
        index_path = DATA_DIR / "recommendation" / "index.faiss"
        emb_path = DATA_DIR / "recommendation" / "embeddings.npy"

        df = pd.read_parquet(parquet_path)
        
        def clean_fmt(val):
            if not isinstance(val, str): return "Не указано"
            text = val.strip()
            brace_pos = text.find('{')
            if brace_pos != -1: text = text[:brace_pos].strip("; ").strip()
            low = text.lower()
            if any(kw in low for kw in ['удаленно', 'удалённо', 'remote']): return "Удаленно"
            if any(kw in low for kw in ['гибрид', 'hybrid']): return "Гибрид"
            if any(kw in low for kw in ['офис', 'office', 'полный рабочий день']): return "Офис"
            if 'вахта' in low: return "Вахта"
            if 'неполный' in low or 'part-time' in low: return "Неполный день"
            if 'стажировк' in low: return "Стажировка"
            if 'сменный' in low or 'shift' in low: return "Сменный график"
            if 'гибкий' in low or 'flexible' in low: return "Гибкий график"
            if 'релокац' in low or 'relocation' in low: return "Релокация"
            return "Не указано"
            
        df["job_format_norm"] = df["job_format"].apply(clean_fmt)
        
        required_cols = ["city_clean", "skills_clean", "short_description", 
                         "exp_level", "speciality_full", "source_vac", "exp_from"]
        for col in required_cols:
            if col not in df.columns:
                df[col] = "" if col in ("skills_clean", "short_description", "speciality_full", "source_vac") else "Не указано"
        
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        if df["vacancy_id"].duplicated().any():
            df = df.drop_duplicates(subset="vacancy_id").reset_index(drop=True)

        index = faiss.read_index(str(index_path))
        embeddings = np.load(emb_path)
        faiss.normalize_L2(embeddings)

        if len(df) != embeddings.shape[0]:
            st.error(f"❌ Рассинхрон: витрина {len(df)}, эмбеддингов {embeddings.shape[0]}. Пересоберите индекс.")
            st.stop()
        return df, index, embeddings
    except FileNotFoundError as e:
        st.error(f"❌ Файл не найден: {e}")
        st.code("""
data/
├── vacancies_ready/vacancies_latest.parquet
└── recommendation/{index.faiss, embeddings.npy}
        """)
        st.stop()
    except Exception as e:
        st.error(f"❌ Ошибка загрузки: {e}")
        st.stop()


df, index, embeddings = load_resources()


def safe_text(value):
    if pd.isna(value): return ""
    return escape(str(value))


def normalize_city(city):
    if not isinstance(city, str): return "Не указано"
    first_part = city.split(",")[0].strip()
    first_part = re.sub(r"^(г|пос|д|деревня|село)\s+", "", first_part)
    first_part = first_part.replace(";", "; ")
    return first_part or "Не указано"


def fix_url(url):
    if isinstance(url, str) and "remote-job.ru" in url:
        return url.replace("https://", "http://")
    return url


def get_domain(url):
    try:
        domain = urlparse(url).netloc
        if domain.startswith("www."): domain = domain[4:]
        if domain in DOMAIN_MAPPING: return DOMAIN_MAPPING[domain]
        for known, short in DOMAIN_MAPPING.items():
            if domain.endswith(known): return short
        parts = domain.split(".")
        if len(parts) >= 2 and parts[-2] in ["careerist", "hh", "habr", "yandex", "superjob"]:
            return parts[-2]
        return parts[0]
    except Exception:
        return "link"


def format_salary(row):
    sf, st_ = row.get("salary_from"), row.get("salary_to")
    cur = row.get("currency_id") or "₽"
    symbol = "₽" if str(cur).lower() in ("rub", "ruble", "рубль", "руб") else str(cur)
    if pd.notna(sf) and pd.notna(st_):
        return f"{int(sf):,} – {int(st_):,} {symbol}".replace(",", " ")
    if pd.notna(sf):
        return f"от {int(sf):,} {symbol}".replace(",", " ")
    return "Зарплата не указана"


def format_exp(value):
    if pd.isna(value): return "Не указан"
    v = int(value) if value == int(value) else value
    if v == 0: return "Без опыта"
    if v == 1: return "1 год"
    if 2 <= v <= 4: return f"{v} года"
    return f"{v} лет"


def classify_experience_level(exp_years):
    if pd.isna(exp_years): return "Неизвестно"
    v = float(exp_years)
    if v <= 1: return "Junior"
    elif v <= 3: return "Middle"
    return "Senior"


def build_skill_chips_html(skills_str, max_chips=10):
    if not isinstance(skills_str, str) or not skills_str.strip():
        return ""
    skills_list = [s.strip() for s in skills_str.split(",") if s.strip()]
    visible = skills_list[:max_chips]
    extra_count = len(skills_list) - max_chips
    
    chips_html = '<div class="chips-container">'
    for skill in visible:
        clean_skill = skill.strip().capitalize()
        escaped_skill = escape(clean_skill)
        chips_html += f'<span class="skill-chip">{escaped_skill}</span>'
    if extra_count > 0:
        chips_html += f'<span class="skill-chip" style="background:#f1f5f9;color:#64748b;border-color:#cbd5e1">+{extra_count} ещё</span>'
    chips_html += '</div>'
    return chips_html


def parse_skills_set(skills_str):
    if not isinstance(skills_str, str) or not skills_str.strip(): return set()
    parts = [s.strip().lower() for s in skills_str.split(",")]
    return {p for p in parts if p and p not in ("nan", "none", "")}


def jaccard_similarity(set_a, set_b):
    if not set_a or not set_b: return 0.0
    inter = len(set_a & set_b); union = len(set_a | set_b)
    return inter / union if union > 0 else 0.0


def get_similar_vacancies_multi_level(vacancy_id, df, index, embeddings,
                                       k=K_DEFAULT, same_speciality=True, use_exp_filter=True):
    try:
        idx = df[df["vacancy_id"] == vacancy_id].index[0]
    except IndexError:
        return pd.DataFrame()

    query_row = df.iloc[idx]
    query_tag = query_row["speciality_tag"]
    query_exp = query_row.get("exp_level", "Неизвестно")
    query_skills = parse_skills_set(query_row.get("skills_clean", ""))

    query_vec = embeddings[idx:idx + 1].copy()
    faiss.normalize_L2(query_vec)
    search_k = min(k * SEARCH_MULTIPLIER, len(df))
    D, I = index.search(query_vec, search_k)

    candidates, seen = [], set()
    for j, raw_sim in zip(I[0], D[0]):
        if j == idx or j < 0 or j in seen or raw_sim < MIN_SIMILARITY: continue
        row_j = df.iloc[j]
        cand_tag = row_j["speciality_tag"]
        cand_exp = row_j.get("exp_level", "Неизвестно")

        if query_tag in ("DE", "DA", "DS") and cand_tag in ("OTHER_TECH", "UNKNOWN"):
            continue
        
        if same_speciality and use_exp_filter and cand_tag == query_tag and cand_exp == query_exp:
            level = "A"
        elif same_speciality and cand_tag == query_tag:
            level = "B"
        elif not same_speciality:
            level = "ANY"
        else:
            continue

        cand_skills = parse_skills_set(row_j.get("skills_clean", ""))
        jac = jaccard_similarity(query_skills, cand_skills)
        penalty = 0.0 if level in ("A", "ANY") else LEVEL_PENALTY_LOOSE
        final_score = COSINE_WEIGHT * raw_sim + SKILL_WEIGHT * jac - penalty

        candidates.append({
            "vacancy_name": row_j["vacancy_name"],
            "company": row_j["company"],
            "city_clean": row_j.get("city_clean", "Не указано"),
            "speciality_full": row_j.get("speciality_full", ""),
            "skills_clean": row_j.get("skills_clean", ""),
            "short_description": row_j.get("short_description", ""),
            "salary_from": row_j.get("salary_from"),
            "salary_to": row_j.get("salary_to"),
            "currency_id": row_j.get("currency_id"),
            "url": fix_url(row_j["vacancy_url"]),
            "similarity": float(raw_sim),
            "final_score": float(final_score),
            "jaccard": float(jac),
            "level": level,
            "exp_level": cand_exp,
            "exp_from": row_j.get("exp_from"),
            "job_format_norm": row_j.get("job_format_norm", "Не указано"),
            "source_vac": row_j.get("source_vac", "unknown"),
            "vacancy_url": row_j["vacancy_url"],
        })
        seen.add(int(j))

    candidates.sort(key=lambda x: x["final_score"], reverse=True)
    return pd.DataFrame(candidates[:k])


def render_unified_card(row_data):
    """
    Универсальная функция рендеринга содержимого карточки вакансии.
    Возвращает HTML строку ВНУТРИ контейнера (.unified-vacancy-card или .target-vacancy-card).
    """
    salary_text = format_salary(row_data)
    exp_text = format_exp(row_data.get("exp_from"))
    exp_lvl = row_data.get("exp_level", "Неизвестно")
    src_short = row_data.get("source_vac", "unknown")
    fmt_display = row_data.get("job_format_norm", "Не указано")
    
    short_desc = str(row_data.get("short_description", "")).strip()
    title = str(row_data.get("vacancy_name", "")).strip()
    
    desc_block_html = ""
    if short_desc:
        cleaned_desc = short_desc
        if title and cleaned_desc.startswith(title):
            cleaned_desc = cleaned_desc[len(title):].strip(".:, -—")
        
        truncated = cleaned_desc[:DESC_PREVIEW_LEN]
        if len(cleaned_desc) > DESC_PREVIEW_LEN:
            truncated = truncated.rsplit(' ', 1)[0] + '…'
        
        if truncated:
            desc_block_html = (
                '<div class="chip-label">📝 Краткое описание</div>'
                f'<div class="desc-box">{safe_text(truncated)}</div>'
            )

    chips_html = build_skill_chips_html(row_data.get("skills_clean", ""), max_chips=10)
    chips_block = (
        '<div class="chip-label">🛠️ Ключевые навыки</div>' + chips_html
    ) if chips_html else ''

    badge_class = f"exp-{escape(exp_lvl)}"
    
    card_inner_html = (
        '<div class="vacancy-title-row">'
        f'<h3 class="vacancy-title">{safe_text(row_data["vacancy_name"])}</h3>'
        f'<span class="exp-badge-inline {badge_class}">{escape(exp_lvl)}</span>'
        '</div>'
        '<div class="vacancy-meta">'
        f'<span>🏢 {safe_text(row_data.get("company", ""))}</span>'
        f'<span>📍 {safe_text(row_data.get("city_clean", "Не указано"))}</span>'
        f'<span>💰 {safe_text(salary_text)}</span>'
        f'<span>📅 Опыт: {safe_text(exp_text)}</span>'
        f'<span>🏠 {safe_text(fmt_display)}</span>'
        f'<span>🌐 {safe_text(src_short)}</span>'
        '</div>'
        f'<span class="spec-tag">{safe_text(row_data.get("speciality_full", ""))}</span>'
        + chips_block
        + desc_block_html
    )
    
    return card_inner_html


# ---- Нормализация данных ----
df["speciality_full"] = df["speciality_tag"].map(SPEC_FULL).fillna("Не указано")
df["city_clean"] = df["towns"].apply(normalize_city)
if "exp_level" not in df.columns:
    df["exp_level"] = df["exp_from"].apply(classify_experience_level)
else:
    df["exp_level"] = df["exp_level"].replace({"Unknown": "Неизвестно"})
if "skills_clean" not in df.columns:
    df["skills_clean"] = ""
if "short_description" not in df.columns:
    df["short_description"] = ""

for key, default in [("selected_vacancy_id", None), ("selected_vacancy_name", None),
                     ("show_recommendations", False), ("current_page", 1),
                     ("prev_filter_key", None), ("scroll_token", 0), ("do_scroll", False)]:
    if key not in st.session_state:
        st.session_state[key] = default

st.set_page_config(page_title="Job Recommendation System", page_icon="💼",
                   layout="wide", initial_sidebar_state="expanded")

with st.sidebar:
    st.header("🎛️ Фильтры")
    cities = sorted([c for c in df["city_clean"].dropna().unique() if c and c != "Не указано"])
    selected_cities = st.multiselect("🏙️ Город", options=cities, default=[])
    
    specs = sorted([s for s in df["speciality_full"].dropna().unique() if s and s != "Не указано"])
    selected_specs = st.multiselect("💼 Специализация", options=specs, default=[])
    
    formats = sorted([f for f in df["job_format_norm"].dropna().unique() if f and f != "Не указано"])
    selected_formats = st.multiselect("📍 Формат работы", options=formats, default=[])
    
    sources = sorted([s for s in df["source_vac"].dropna().unique() if s and s != "unknown"])
    selected_sources = st.multiselect("🌐 Источник", options=sources, default=[])
    
    min_sal = int(df["salary_from"].min()) if not df["salary_from"].isna().all() else 0
    max_sal = int(df["salary_from"].max()) if not df["salary_from"].isna().all() else 500000
    if max_sal <= min_sal: max_sal = min_sal + 10000
    salary_range = st.slider("💰 Зарплата (от, ₽)", min_sal, max_sal, (min_sal, max_sal), step=10000)
    
    min_exp = int(df["exp_from"].min()) if not df["exp_from"].isna().all() else 0
    max_exp = int(df["exp_from"].max()) if not df["exp_from"].isna().all() else 15
    if max_exp <= min_exp: max_exp = min_exp + 1
    exp_range = st.slider("📅 Опыт (лет)", min_exp, max_exp, (min_exp, max_exp))
    
    st.divider()
    same_speciality = st.checkbox("Только та же специализация", value=True)
    use_exp_filter = st.checkbox("Строго тот же уровень опыта", value=True)
    st.divider()
    if st.button("♻️ Сбросить фильтры", use_container_width=True):
        for key in ["selected_vacancy_id", "selected_vacancy_name", "show_recommendations",
                    "current_page", "prev_filter_key", "do_scroll"]:
            st.session_state.pop(key, None)
        st.rerun()

st.markdown(f'<div class="vacancy-count-badge">📊 Вакансий в базе: {len(df):,}</div>'.replace(",", " "),
            unsafe_allow_html=True)
st.title("🔍 Поиск вакансий и рекомендации")

search_col, limit_col = st.columns([4, 1])
with search_col:
    search_query = st.text_input("Поиск", placeholder="Например: Data Engineer Python", label_visibility="collapsed")
with limit_col:
    result_limit = st.number_input("На странице", min_value=10, max_value=100, value=50, step=10, label_visibility="collapsed")

filtered = df.copy()
if selected_cities: filtered = filtered[filtered["city_clean"].isin(selected_cities)]
if selected_specs: filtered = filtered[filtered["speciality_full"].isin(selected_specs)]
if selected_formats: filtered = filtered[filtered["job_format_norm"].isin(selected_formats)]
if selected_sources: filtered = filtered[filtered["source_vac"].isin(selected_sources)]
filtered = filtered[(filtered["salary_from"].isna()) | ((filtered["salary_from"] >= salary_range[0]) & (filtered["salary_from"] <= salary_range[1]))]
filtered = filtered[(filtered["exp_from"].isna()) | ((filtered["exp_from"] >= exp_range[0]) & (filtered["exp_from"] <= exp_range[1]))]

if search_query:
    mask = (
        filtered["vacancy_name"].str.contains(search_query, case=False, na=False, regex=False)
        | filtered["description_clean"].str.contains(search_query, case=False, na=False, regex=False)
        | filtered["skills_clean"].str.contains(search_query, case=False, na=False, regex=False)
    )
    filtered = filtered[mask]

filter_key = (tuple(selected_cities), tuple(selected_specs), tuple(selected_formats),
              tuple(selected_sources), salary_range, exp_range, search_query, result_limit)
if st.session_state.prev_filter_key != filter_key:
    st.session_state.current_page = 1
    st.session_state.prev_filter_key = filter_key

total_vacancies = len(filtered)
total_pages = max(1, (total_vacancies + result_limit - 1) // result_limit)
st.session_state.current_page = min(max(1, st.session_state.current_page), total_pages)
start_idx = (st.session_state.current_page - 1) * result_limit
end_idx = start_idx + result_limit
st.caption(f"Найдено **{total_vacancies}** вакансий · страница **{st.session_state.current_page}** из **{total_pages}**")
display_df = filtered.iloc[start_idx:end_idx].copy()

# ============================================================
# РЕНДЕРИНГ ОСНОВНОГО СПИСКА ВАКАНСИЙ
# ============================================================
for _, row in display_df.iterrows():
    vid = row["vacancy_id"]
    
    inner_html = render_unified_card(row)
    full_card_html = (
        f'<div class="unified-vacancy-card">{inner_html}'
        '<div class="card-divider"></div></div>'
    )
    st.markdown(full_card_html, unsafe_allow_html=True)
    
    col1, col2, _ = st.columns([2, 2, 6])
    with col1:
        if st.button("🔍 Найти похожие", key=f"btn_main_{vid}", type="primary", use_container_width=True):
            st.session_state.selected_vacancy_id = vid
            st.session_state.selected_vacancy_name = row["vacancy_name"]
            st.session_state.show_recommendations = True
            st.session_state.do_scroll = True
            st.session_state.scroll_token += 1
            st.rerun()
    with col2:
        url = fix_url(row["vacancy_url"])
        domain = get_domain(row["vacancy_url"])
        st.link_button(f"🔗 Открыть на {domain}", url, use_container_width=True)
    
    st.markdown("<br>", unsafe_allow_html=True)

if total_pages > 1:
    st.markdown("---")
    pg_first, pg_prev, pg_info, pg_next, pg_last = st.columns([1, 1, 2, 1, 1])
    with pg_first:
        if st.button("⏮️ В начало", use_container_width=True, disabled=st.session_state.current_page <= 1, key="pg_first_btn"):
            st.session_state.current_page = 1; st.rerun()
    with pg_prev:
        if st.button("⬅️ Назад", use_container_width=True, disabled=st.session_state.current_page <= 1, key="pg_prev_btn"):
            st.session_state.current_page -= 1; st.rerun()
    with pg_info:
        st.markdown(f"<div style='text-align:center;padding:8px 0;color:#64748b;font-weight:600;'>Страница {st.session_state.current_page} из {total_pages}</div>", unsafe_allow_html=True)
    with pg_next:
        if st.button("Дальше ➡️", use_container_width=True, disabled=st.session_state.current_page >= total_pages, key="pg_next_btn"):
            st.session_state.current_page += 1; st.rerun()
    with pg_last:
        if st.button("В конец ⏭️", use_container_width=True, disabled=st.session_state.current_page >= total_pages, key="pg_last_btn"):
            st.session_state.current_page = total_pages; st.rerun()

st.markdown('<div id="recommendations"></div>', unsafe_allow_html=True)

# ============================================================
# РЕНДЕРИНГ РЕКОМЕНДАЦИЙ (с единой целевой карточкой)
# ============================================================
if st.session_state.show_recommendations and st.session_state.selected_vacancy_id is not None:
    orig_row_series = df[df["vacancy_id"] == st.session_state.selected_vacancy_id]
    
    if not orig_row_series.empty:
        orig_row = orig_row_series.iloc[0]
        orig_url = fix_url(orig_row["vacancy_url"])
        orig_domain = get_domain(orig_row["vacancy_url"])
        
        # === ЕДИНАЯ ЦЕЛЕВАЯ КАРТОЧКА НА ТЕМНО-ЗЕЛЕНОМ ФОНЕ ===
        target_inner_html = render_unified_card(orig_row)
        
        target_card_html = (
            '<div class="target-vacancy-card">'
            '<h3 class="target-header">🎯 Рекомендации для этой вакансии:</h3>'
            f'<a href="{escape(str(orig_url), quote=True)}" target="_blank" rel="noopener noreferrer" class="target-original-link">Открыть оригинал: {safe_text(orig_domain)} ↗</a>'
            + target_inner_html
            + '<div class="card-divider"></div>'
            f'<a href="{escape(str(orig_url), quote=True)}" target="_blank" rel="noopener noreferrer" class="target-btn-open">🔗 Открыть на {safe_text(orig_domain)}</a>'
            '</div>'
        )
        st.markdown(target_card_html, unsafe_allow_html=True)
        
        similar_df = get_similar_vacancies_multi_level(
            st.session_state.selected_vacancy_id, df, index, embeddings,
            k=K_DEFAULT, same_speciality=same_speciality, use_exp_filter=use_exp_filter,
        )
        
        if similar_df.empty:
            note_parts = []
            if same_speciality: note_parts.append("той же специализации")
            if use_exp_filter: note_parts.append("того же уровня опыта")
            note = " с ".join(note_parts) if note_parts else ""
            st.warning(f"😕 Не найдено похожих вакансий с косинусным сходством ≥ {MIN_SIMILARITY}{(' (' + note + ')') if note else ''}. Попробуйте снять галочки в сайдбаре.")
        else:
            st.info(f"✅ Найдено {len(similar_df)} подходящих вариантов:")
            for _, rec in similar_df.iterrows():
                pct = rec["similarity"] * 100
                lvl_badge = rec["level"]
                lvl_icon = {"A": "✅", "B": "🔶", "ANY": "ℹ️"}.get(lvl_badge, "❓")
                lvl_label = {"A": "точное совпадение", "B": "только специализация", "ANY": "без фильтра"}.get(lvl_badge, "?")
                
                header_text = f"{lvl_icon} {rec['vacancy_name']} — сходство {pct:.0f}% · {lvl_label}"
                
                with st.expander(header_text, expanded=False):
                    inner_html = render_unified_card(rec)
                    full_rec_html = (
                        f'<div class="unified-vacancy-card" style="border-left-width:3px;">'
                        f'{inner_html}'
                        '</div>'
                    )
                    st.markdown(full_rec_html, unsafe_allow_html=True)
                    
                    rec_domain = get_domain(rec["url"])
                    st.link_button(f"🔗 Открыть на {rec_domain}", rec["url"])
    else:
        st.error("❌ Исходная вакансия не найдена в базе.")

else:
    st.info("💡 Нажмите **«🔍 Найти похожие»** у любой вакансии, чтобы получить семантические рекомендации.")

# ============================================================
# СКРОЛЛ К РЕКОМЕНДАЦИЯМ
# ============================================================
if st.session_state.get("do_scroll", False):
    scroll_to_recommendations(st.session_state.scroll_token)
    st.session_state.do_scroll = False

st.markdown("""
    <div class="dev-footer">
        <div class="dev-name">Разработчик: Запорожец Марина</div>
        <div>
            <a href="https://max.ru/u/f9LHodD0cOLziuslKtMTsE43Ykdzom04OM-ZgERVzJ9VB1X3fOqY-qrHzoE" target="_blank" rel="noopener noreferrer">💬 MAX</a>
            <a href="https://github.com/mazavlia" target="_blank" rel="noopener noreferrer">🐙 GitHub: mazavlia</a>
            <a href="https://mazavlia.github.io/" target="_blank" rel="noopener noreferrer">🌐 Портфолио</a>
        </div>
        <div style="margin-top:12px;font-size:.8rem;color:#94a3b8;">© 2026 Job Recommendation System</div>
    </div>""", unsafe_allow_html=True)