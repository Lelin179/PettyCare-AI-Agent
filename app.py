"""PettyCare Analytics web UI. Run: streamlit run app.py

Place next to the working ai_agent.py and its existing data/config files.

"""

import json

from pathlib import Path

import contextlib

import importlib

import io
import traceback

import os

import re

from html import unescape

from urllib.parse import urlparse, parse_qsl, urlencode, urlunparse



import streamlit as st

import streamlit.components.v1 as components
import threading

AI_CAPTURE_LOCK = threading.RLock()



st.set_page_config(page_title="PettyCare | Analytics & AI", page_icon="Logo.png", layout="wide", initial_sidebar_state="expanded")



st.markdown("""

<style>

.stApp {

    background: #F8F3EB;

    color: #4E382C;

}



[data-testid="stSidebar"] {

    background: #4E382C;

}



[data-testid="stSidebar"] * {

    color: #FFF8EE !important;

}



/* Chữ trong ô nhập liệu sidebar */

[data-testid="stSidebar"] input,

[data-testid="stSidebar"] textarea {

    color: #4E382C !important;

    background-color: #FFFDF9 !important;

}



/* Chữ trong menu chọn */

[data-testid="stSidebar"] [data-baseweb="select"] * {

    color: #4E382C !important;

}



/* Nút mở rộng Cấu hình Publish to web */

[data-testid="stSidebar"] [data-testid="stExpander"] summary {

    background-color: #795548 !important;

    border-radius: 8px;

}



[data-testid="stSidebar"] [data-testid="stExpander"] summary * {

    color: #FFFFFF !important;

}



/* Nút bấm trong sidebar */

[data-testid="stSidebar"] .stButton > button {

    background-color: #795548 !important;

    border: 1px solid #795548 !important;

    border-radius: 8px;

}



/* Chữ và icon trong nút */

[data-testid="stSidebar"] .stButton > button * {

    color: #FFFFFF !important;

}



/* Khi di chuột vào nút */

[data-testid="stSidebar"] .stButton > button:hover {

    background-color: #5D4037 !important;

    border-color: #5D4037 !important;

}



/* Khi nhấn nút */

[data-testid="stSidebar"] .stButton > button:active {

    background-color: #3E2723 !important;

}



.block-container {

    max-width: 1440px;

    padding-top: 1.6rem;

}



.hero {

    background: linear-gradient(115deg, #B88A67, #E8D5BD);

    padding: 27px 30px;

    border-radius: 19px;

    color: #4E382C;

    margin-bottom: 20px;

}



.hero h1 {

    font-size: 2rem;

    margin: 0 0 5px 0;

    color: #4E382C;

}



.hero p {

    margin: 0;

    color: #654B3B;

}



.small-heading {

    font-weight: 750;

    font-size: 1.04rem;

    color: #795548;

    margin-bottom: 8px;

}



.insight-card {

    background: #FFFDF9;

    border: 1px solid #E8D5BD;

    border-radius: 15px;

    padding: 20px 22px;

    margin: 12px 0;

    box-shadow: 0 2px 10px #4E382C12;

}



.insight-card h3 {

    margin: 0 0 12px;

    font-size: 1.16rem;

    color: #795548;

}



.insight-card p {

    margin: 8px 0;

    line-height: 1.55;

    color: #654B3B;

}



.tag {

    font-size: .78rem;

    font-weight: 750;

    color: #A6754D;

    letter-spacing: .05em;

    text-transform: uppercase;

}



[data-testid="stChatMessage"] {

    background: #FFFDF9;

    border: 1px solid #E8D5BD;

    border-radius: 14px;

}



/* Nền ô chọn năm */

.stSelectbox .react-aria-ComboBox [role="group"] {

    background: #FFFFFF !important;

    background-color: #FFFFFF !important;

    border: 1px solid #D8C3AD !important;

    border-radius: 8px !important;

    opacity: 1 !important;

}



/* Chữ trong ô chọn năm */

.stSelectbox .react-aria-ComboBox input {

    background: transparent !important;

    color: #4E382C !important;

    -webkit-text-fill-color: #4E382C !important;

    opacity: 1 !important;

}



/* Mũi tên dropdown */

.stSelectbox .react-aria-ComboBox button {

    color: #795548 !important;

    opacity: 1 !important;

}





/* Khung chứa iframe Power BI */

[data-testid="stIFrame"] {

    background: #FFFFFF !important;

    padding: 12px;

    border-radius: 15px;

    border: 1px solid #E8D5BD;

}

</style>

""", unsafe_allow_html=True)



DEFAULT_PUBLIC_URL = "https://app.powerbi.com/view?r=eyJrIjoiZmNkM2U5YmEtM2NiZC00YjRmLTliOWMtMWY0NmY3N2MxNmIxIiwidCI6ImQzY2I0MTllLTlmMGItNDVkMi05NGI1LTE1Yjg4NDFiNjlmYiIsImMiOjEwfQ%3D%3D"



DASHBOARD_NAMES = ["Overall Business Performance", "Product Performance", "Marketing Performance", "Platform Costs"]

ICONS = ["📊", "📦", "📣", "💳"]





def get_agent():

    """Import only on demand; preserves the user's existing AI implementation."""

    return importlib.import_module("ai_agent")





def run_capture(fn, *args, **kwargs):
    output = io.StringIO()

    with AI_CAPTURE_LOCK:
        with contextlib.redirect_stdout(output):
            result = fn(*args, **kwargs)

    return result, output.getvalue()





def clean_public_embed(value):

    """Accept a Power BI Publish-to-web URL or iframe code, not arbitrary HTML."""

    value = (value or "").strip()

    match = re.search(r"<iframe\b[^>]*\bsrc\s*=\s*['\"]([^'\"]+)", value, flags=re.I)

    if match:

        value = unescape(match.group(1))

    parsed = urlparse(value)

    if parsed.scheme != "https" or parsed.hostname != "app.powerbi.com":

        return None

    if not parsed.path.startswith("/view"):

        return None

    return value





PAGE_IDS = [

    "a3062686c591a630469d",

    "174ef6808aecfa3a73e8",

    "b050025d33f3d1f7bb91",

    "88393097aa2fb05c720a",

]





def dashboard_page_url(base_url, page_name):

    parts = urlparse(base_url)

    params = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)

              if k.lower() != "pagename"]

    params.append(("pageName", page_name))

    return urlunparse(parts._replace(query=urlencode(params)))





INSIGHTS_FILE = Path(__file__).resolve().parent / "insights_cache.json"
INSIGHTS_DEBUG_FILE = Path(__file__).resolve().parent / "insights_last_run_debug.txt"





def ensure_insights(year, force=False):

    """Lưu và tái sử dụng AI Insights theo từng năm."""



    year_key = str(year)



    # Cache trong phiên Streamlit

    cache = st.session_state.setdefault("insights_by_year", {})



    # 1. Đọc cache JSON đã lưu trên máy

    if INSIGHTS_FILE.exists():

        try:

            saved_cache = json.loads(

                INSIGHTS_FILE.read_text(encoding="utf-8")

            )



            if isinstance(saved_cache, dict):

                for key, value in saved_cache.items():

                    if key not in cache:

                        cache[key] = value



        except (json.JSONDecodeError, OSError):

            pass



    # 2. Nếu đã có insights và không yêu cầu cập nhật

    if not force and year_key in cache:

        result = cache[year_key]



        if "parsed" in result:

            result["parsed"] = {

                int(k): v

                for k, v in result["parsed"].items()

            }



        return result

    # 3. Gọi AI để tạo insights mới

    agent = get_agent()



    try:
        _, raw = run_capture(
            agent.generate_role_insights,
            None if year_key == "Select all" else int(year_key)
        )
    except Exception:
        INSIGHTS_DEBUG_FILE.write_text(traceback.format_exc(), encoding="utf-8")
        raise

    INSIGHTS_DEBUG_FILE.write_text(raw, encoding="utf-8")
    print(f"[PettyCare] Đã lưu nhật ký: {INSIGHTS_DEBUG_FILE}", flush=True)
    parsed = extract_insights(raw)
    if len(parsed) != 4:
        raise ValueError(f"AI chỉ trả về {len(parsed)}/4 mục. Xem insights_last_run_debug.txt.")
    fallback_names = [DASHBOARD_NAMES[i - 1] for i, item in parsed.items()
                      if fields_from_body(item["body"])["fallback"]]
    if fallback_names:
        raise ValueError("AI vẫn trả KPI dự phòng ở: " + ", ".join(fallback_names)
                         + ". Xem insights_last_run_debug.txt; không lưu kết quả dự phòng mới.")

    # 4. Lưu kết quả mới vào cache

    cache[year_key] = {

        "raw": raw,

        "parsed": parsed

    }



    # 5. Ghi xuống file JSON

    INSIGHTS_FILE.write_text(

        json.dumps(cache, ensure_ascii=False, indent=2),

        encoding="utf-8"

    )



    return cache[year_key]





def extract_insights(raw):

    """Parse the existing V28 human-readable console output; no extra LLM call."""

    sections = re.split(r"={8,}\s*INSIGHT\s+(\d)/4:\s*(.*?)\s*={8,}", raw)

    found = {}

    for i in range(1, len(sections), 3):

        if i + 2 >= len(sections):

            break

        index, title, body = int(sections[i]), sections[i+1].strip(), sections[i+2]

        found[index] = {"dashboard": title, "body": body.strip()}

    return found





def fields_from_body(body):

    names = {

        "finding": r"PHÁT HIỆN AI CHỌN:\s*(.*)",

        "analysis": r"PHÂN TÍCH:\s*(.*)",

        "conclusion": r"NHẬN ĐỊNH SƠ BỘ AI:\s*(.*)",

        "recommendation": r"GỢI Ý KIỂM TRA AI:\s*(.*)",

    }

    fields = {}

    for key, pattern in names.items():

        match = re.search(pattern, body)

        fields[key] = match.group(1).strip() if match else ""

    fields["fallback"] = "PHÂN TÍCH KPI DỰ PHÒNG" in body

    return fields





def insight_ui(index, parsed):

    if not parsed:

        st.info("Chưa có kết quả cho nhóm này.")

        return

    data = fields_from_body(parsed["body"])

    st.markdown(f"### {ICONS[index-1]} {DASHBOARD_NAMES[index-1]}")

    if data["fallback"]:

        st.warning("Đây là kết quả KPI dự phòng, không phải insight do AI chọn.")

        st.text(parsed["body"])

        return

    if not data["finding"]:

        st.text(parsed["body"])

        return

    st.markdown(f"**🔎 Phát hiện:** {data['finding']}")

    if data["analysis"]: st.markdown(f"**📈 Phân tích:** {data['analysis']}")

    if data["conclusion"]: st.markdown(f"**💡 Nhận định sơ bộ:** {data['conclusion']}")

    if data["recommendation"]: st.markdown(f"**🧭 Gợi ý kiểm tra:** {data['recommendation']}")

    evidence = re.findall(r"^\s*BẰNG CHỨNG THÁNG:\s*(.*)$", parsed["body"], flags=re.M)

    if evidence:

        with st.expander("Xem dẫn chứng theo tháng"):

            for item in evidence:

                st.write("• " + item)





with st.sidebar:

    with st.container():

        col1, col2 = st.columns([1, 4], vertical_alignment="center")



    with col1:

        st.image("Logo.png", width=55)



    with col2:

        st.markdown(

            '<h2 style="font-size: 28px; margin: 0;">PettyCare</h2>',

            unsafe_allow_html=True

        )

    st.caption("Multi-platform Analytics")

    st.divider()

    st.markdown("**Dữ liệu:** Shopee · TikTok Shop")

    st.markdown("**Phạm vi:** 4 cửa hàng")

    st.markdown("**Phân tích:** 4 dashboard")

    st.divider()

    st.caption("Website demo kết nối backend AI và Power BI hiện có.")

    with st.expander("Cấu hình Publish to web"):

        embed_input = st.text_area("Dán URL hoặc mã iframe", value=st.session_state.get("embed_input", os.getenv("POWERBI_PUBLIC_URL", DEFAULT_PUBLIC_URL)), height=110, help="Chỉ dùng mã Publish to web (public), không phải link báo cáo riêng tư.")

        if st.button("Lưu liên kết", use_container_width=True):

            valid = clean_public_embed(embed_input)

            if valid:

                st.session_state["embed_input"] = embed_input

                st.success("Đã lưu trong phiên trình duyệt.")

            else:

                st.error("Cần URL Publish to web có dạng https://app.powerbi.com/view?... ")



import base64



with open("Logo.png", "rb") as f:

    logo_base64 = base64.b64encode(f.read()).decode()



# Viết HTML liền mạch để Markdown không diễn giải thụt lề thành code block.
hero_html = (
    '<div class="hero">'
    '<div style="display:flex;align-items:center;gap:15px;">'
    f'<img src="data:image/png;base64,{logo_base64}" '
    'style="width:65px;height:65px;object-fit:contain;">'
    '<div><h1>PettyCare Analytics</h1>'
    '<p>Phân tích hiệu quả kinh doanh đa sàn • Power BI Dashboard • AI Insights • AI Chatbot</p>'
    '</div></div></div>'
)
st.markdown(hero_html, unsafe_allow_html=True)


tab_dashboard, tab_insights, tab_chat = st.tabs(["📊 Dashboard", "✨ AI Insights", "💬 AI Chatbot"])



with tab_dashboard:

    st.subheader("Power BI Dashboard & AI Insights")

    selected = st.radio("Chọn dashboard", DASHBOARD_NAMES, horizontal=True, key="active_dashboard")

    idx = DASHBOARD_NAMES.index(selected)

    year = st.selectbox("Năm phân tích AI Insights", [2026, 2025, "Select all"], key="dashboard_insight_year", help='Chọn 2025, 2026 hoặc Select all để phân tích toàn bộ các năm trong dữ liệu. Chỉ áp dụng cho AI Insights. Không thay đổi năm hoặc bộ lọc trên báo cáo Power BI. Để xem báo cáo theo năm, vui lòng sử dụng bộ lọc Year trực tiếp trong Power BI.')

    left, right = st.columns([3, 1], gap="medium")

    with left:

        url = clean_public_embed(st.session_state.get("embed_input", os.getenv("POWERBI_PUBLIC_URL", DEFAULT_PUBLIC_URL)))

        if url:

            components.iframe(dashboard_page_url(url, PAGE_IDS[idx]), height=780, scrolling=True)

        else:

            st.info("Dán URL Publish to web ở thanh bên trái để hiển thị Power BI.")

    with right:

        st.markdown(f"#### ✨ AI Insights — {selected}")

        refresh = st.button("🔄 Cập nhật Insights", key="refresh_dashboard_insights",

                            use_container_width=True,

                            help="Chạy lại AI cho cả 4 dashboard; sẽ tiêu tốn API quota.")

        try:

            with st.spinner("Đang tạo insights lần đầu..." if not refresh else "Đang cập nhật insights..."):

                entry = ensure_insights(year, force=refresh)

            insight_ui(idx + 1, entry["parsed"].get(idx + 1))

            st.caption("Insights được lưu trong phiên theo năm. Đổi dashboard không gọi AI lại.")

        except Exception as exc:

            st.error(f"Chưa tạo được AI Insights: {exc}")

            st.caption("Có thể thử lại bằng nút Cập nhật Insights.")



with tab_insights:

    st.subheader("AI Insights của 4 dashboard")

    st.caption("Các kết quả được dùng chung với tab Dashboard; chuyển dashboard không gọi AI thêm.")

    year_all = st.selectbox("Năm phân tích AI Insights", [2026, 2025, "Select all"], key="all_insights_year", help='Chọn 2025, 2026 hoặc Select all để phân tích toàn bộ các năm trong dữ liệu. Chỉ áp dụng cho AI Insights. Không thay đổi năm hoặc bộ lọc trên báo cáo Power BI. Để xem báo cáo theo năm, vui lòng sử dụng bộ lọc Year trực tiếp trong Power BI.')

    refresh_all = st.button("🔄 Cập nhật toàn bộ Insights", key="refresh_all_insights")

    try:

        with st.spinner("Đang tải hoặc tạo insights..."):

            entry_all = ensure_insights(year_all, force=refresh_all)

        for i in range(1, 5):

            with st.container(border=True):

                insight_ui(i, entry_all["parsed"].get(i))

        with st.expander("Nhật ký xử lý"):

            st.code(entry_all["raw"], language="text")

        st.download_button("Tải kết quả dạng TXT", entry_all["raw"],

                           file_name=f"pettycare_insights_{year_all}.txt")

    except Exception as exc:

        st.error(f"Chưa tạo được AI Insights: {exc}")
        if INSIGHTS_DEBUG_FILE.exists():
            debug_text = INSIGHTS_DEBUG_FILE.read_text(encoding="utf-8")
            with st.expander("Xem nhật ký tạo Insights", expanded=True):
                st.code(debug_text[-18000:], language="text")
            st.download_button("Tải nhật ký Insights", debug_text,
                               file_name="insights_last_run_debug.txt")



with tab_chat:
    st.subheader("PettyCare AI Chatbot")
    st.caption("Hỏi bằng tiếng Việt; chatbot dùng backend ai_agent.py để tạo DAX, truy vấn Power BI và phân tích.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Đặt ô nhập TRƯỚC phần kết quả và lịch sử; st.form không tự ghim xuống đáy.
    with st.form("pettycare_question_form", clear_on_submit=True):
        question = st.text_input(
            "Nhập câu hỏi",
            placeholder="Ví dụ: Chi phí Marketing tăng có đi kèm với doanh số tăng không?",
        )
        submitted = st.form_submit_button("Gửi câu hỏi", use_container_width=True)

    if submitted and question.strip():
        question = question.strip()
        st.session_state.chat_history.append({"role": "user", "content": question})
        try:
            with st.spinner("Đang truy vấn dữ liệu và phân tích..."):
                agent = get_agent()
                previous_history = st.session_state.chat_history[:-1]
                answer, logs = run_capture(agent.ask, question, previous_history)
            st.session_state.chat_history.append({
                "role": "assistant", "content": str(answer), "logs": logs
            })
        except Exception as exc:
            st.session_state.chat_history.append({
                "role": "assistant", "content": f"Không thể trả lời: {exc}", "error": True
            })

    # Chỉ hiển thị câu trả lời gần nhất, luôn nằm dưới ô nhập.
    history = st.session_state.chat_history
    if history:
        latest_answer = next((m for m in reversed(history) if m["role"] == "assistant"), None)
        if latest_answer:
            st.markdown("#### Câu trả lời gần nhất")
            if latest_answer.get("error"):
                st.error(latest_answer["content"])
            else:
                with st.chat_message("assistant"):
                    st.markdown(latest_answer["content"])
                    if latest_answer.get("logs"):
                        with st.expander("Chi tiết xử lý"):
                            st.code(latest_answer["logs"], language="text")

        # Ẩn lịch sử theo mặc định; chỉ hiển thị khi người dùng mở.
        with st.expander("🕘 Xem lịch sử hội thoại", expanded=False):
            for msg in history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    if msg.get("logs"):
                        with st.expander("Chi tiết xử lý"):
                            st.code(msg["logs"], language="text")

            if st.button("Xóa lịch sử hội thoại", key="clear_chat_history"):
                st.session_state.chat_history = []
                st.rerun()
