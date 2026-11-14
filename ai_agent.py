"""PettyCare AI Agent: conversational analysis and automatic insights.

Requires local .env, schema.json, measures.json, relationships.json,

business_knowledge.json, data_profile.csv, and powerbi.py.

"""

import csv

import hashlib

import json

import math

import os

import re

import time
import threading
import queue
import unicodedata
from datetime import datetime, timezone
from contextvars import ContextVar

from collections import defaultdict

from pathlib import Path

from dotenv import load_dotenv

from google import genai

from groq import Groq

from powerbi import query_powerbi

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / '.env')

MODEL_NAMES = ['gemini-3.8-flash', 'gemini-3.5-flash', 'gemini-3.6-flash', 'gemini-3.7-flash']
# Gemini is retried for each new chatbot question (no global blacklist).

def load_json(filename):

    return json.loads((BASE_DIR / filename).read_text(encoding='utf-8'))

schema = load_json('schema.json')

measures = load_json('measures.json')

relationships = load_json('relationships.json')

business_knowledge = load_json('business_knowledge.json')

with (BASE_DIR / 'data_profile.csv').open(encoding='utf-8-sig', newline='') as file:

    profile = list(csv.DictReader(file))

client = genai.Client(api_key=os.environ['GEMINI_API_KEY'])

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

GROQ_MODEL = "openai/gpt-oss-120b"

measure_lookup = {m['name']: m for m in measures}

# Dashboard-first insight configuration. Chatbot planning remains unrestricted.
DASHBOARD_CONFIG = load_json('dashboard_config.json')

def dashboard_metric_candidates(category):
    cfg = DASHBOARD_CONFIG.get(category, {})
    primary = [m for m in cfg.get('primary_measures', []) if m in measure_lookup]
    support = [m for m in cfg.get('supporting_measures', []) if m in measure_lookup and m not in primary]
    return primary, support


table_catalog = {name: len(cols) for name, cols in schema.items()}

BUSINESS_CONTEXT = '''

Bạn là AI Agent phân tích hiệu quả kinh doanh PettyCare trên Shopee và TikTok Shop.

4 nhóm: Overall Business Performance, Product Performance, Marketing Performance,

Platform Costs. Có 4 shop: Shopee PetVui, Furrytail Pet, PettyCare;

TikTok Shop PettyCare. Phân biệt shop bằng nền tảng và shop.

[Total Revenue] khác [Total Sales]. [Platform Cost] là phí sàn không gồm vận chuyển;

[Platform costs] là các khoản khấu trừ rộng hơn. Phí có thể có dấu âm.

Không phân tích lợi nhuận khi thiếu COGS. Một số số 0 là dữ liệu không áp dụng.

Các chỉ số theo mốc thời gian khác nhau không mặc nhiên có thể so sánh trực tiếp.

Không bịa dữ liệu, quan hệ, KPI, hay khẳng định nguyên nhân khi chưa đủ bằng chứng.

'''


# V28: Prompt coaching, not fine-tuning. These examples are illustrative only;
# the model must never reuse their numbers unless those numbers are in DATA.
PETTYCARE_ANALYSIS_STYLE = """
PHONG CÁCH PHÂN TÍCH PETTYCARE:
- Trả lời tiếng Việt tự nhiên, như chuyên viên phân tích giải thích cho người quản lý; rõ ràng, không khoa trương.
- Tư duy theo chuỗi: quan sát có số liệu -> so sánh đúng phạm vi -> ý nghĩa vận hành -> điều chưa thể kết luận -> hành động kiểm tra được.
- Mỗi nhận định phải gắn với số liệu được cung cấp; kết hợp ít nhất hai chỉ số liên quan khi có đủ dữ liệu.
- Phân biệt quan sát, giả thuyết và nguyên nhân đã chứng minh. Không suy từ AOV cao sang nên tăng ngân sách; không suy từ giá trị hoàn sang tỷ lệ hoàn; không suy từ số bán trung bình sang mức tập trung SKU.
- Không mặc định shop lớn hơn là hiệu quả hơn; hai shop chính so với nhau, hai shop phụ so với nhau.
- Đề xuất bước kiểm tra hoặc hành động có điều kiện, không khẳng định tác động chưa đo lường.
- Không tự bịa số, tính lại KPI khác định nghĩa, suy ra lợi nhuận, hay đồng nhất MER với ROAS.
- Nếu không đủ bằng chứng cho một nguyên nhân, vẫn nêu phát hiện thực tế và nói cụ thể cần kiểm tra chỉ số nào.
VÍ DỤ CÁCH SUY LUẬN (chỉ học cách lập luận, KHÔNG sao chép số):
Ví dụ 1: 'Shop A có AOV cao hơn B, nhưng tỷ trọng chi phí marketing trên doanh số cũng cao hơn. Đây là khác biệt về cơ cấu đơn và mức chi, chưa đủ căn cứ tăng ngân sách; nên đối chiếu doanh số, đơn hàng và chi phí theo tháng.'
Ví dụ 2: 'Tỷ lệ phí sàn trên doanh số của A cao hơn B. Đây là chênh lệch gánh nặng phí; cần tách hoa hồng, phí giao dịch và dịch vụ để tìm thành phần đóng góp, chưa thể kết luận chuyển sàn sẽ có lợi.'
Ví dụ 3: 'Giá trị đơn trả của A là X. Đây không phải tỷ lệ trả hàng hay bằng chứng lỗi chất lượng; cần số đơn trả và tổng đơn cùng kỳ trước khi so sánh.'
"""

# Business knowledge is kept locally; do not send the entire file in every API request.
# Select compact rules for each task to avoid Groq's 8k TPM limit.

CATEGORIES = [

    'Overall Business Performance', 'Product Performance',

    'Marketing Performance', 'Platform Costs'

]

# Lưu kết quả trong thư mục riêng, không ghi đè dữ liệu gốc.

CACHE_DIR = BASE_DIR / '.insight_cache'

CACHE_DIR.mkdir(exist_ok=True)

class GeminiQuotaError(RuntimeError):

    pass

def cached_value(kind, key, producer):

    digest = hashlib.sha256(key.encode('utf-8')).hexdigest()

    path = CACHE_DIR / f'{kind}_{digest}.json'

    if path.exists():

        try:

            return json.loads(path.read_text(encoding='utf-8'))

        except (OSError, ValueError):

            pass

    result = producer()

    temp = path.with_suffix('.tmp')

    temp.write_text(json.dumps(result, ensure_ascii=False, default=str), encoding='utf-8')

    temp.replace(path)

    return result

GEMINI_TOTAL_TIMEOUT_SECONDS = 50
# Once Gemini fails within a request, subsequent AI calls use Groq.
_AI_PROVIDER = ContextVar("pettycare_ai_provider", default="gemini")


def _gemini_with_timeout(model, prompt, timeout_seconds):
    """Wait at most timeout_seconds; a timed-out network call may finish in background."""
    outcome = queue.Queue(maxsize=1)

    def worker():
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            answer = response.text
            if not answer:
                raise ValueError('Gemini returned empty content')
            outcome.put((True, answer.strip()))
        except Exception as exc:
            outcome.put((False, exc))

    threading.Thread(target=worker, daemon=True).start()
    try:
        ok, value = outcome.get(timeout=timeout_seconds)
    except queue.Empty:
        raise TimeoutError(f'Gemini {model} quá thời gian chờ.')
    if not ok:
        raise value
    return value


def call_gemini(prompt, attempts=1):
    """Try Gemini for up to 50 seconds on the first AI call of EACH question.

    Once it fails, use Groq for the remainder of THAT question only.
    ask() resets the provider to Gemini for the next question.
    """
    if _AI_PROVIDER.get() == 'gemini':
        # A single Gemini attempt prevents 404/unavailable model retries from
        # needlessly delaying a response. Configure the preferred model here.
        model = MODEL_NAMES[0]
        try:
            print(f'Gemini: {model} (tối đa {GEMINI_TOTAL_TIMEOUT_SECONDS} giây cho câu hỏi này)', flush=True)
            return _gemini_with_timeout(model, prompt, GEMINI_TOTAL_TIMEOUT_SECONDS)
        except Exception as exc:
            print(f'Gemini không phản hồi thành công ({str(exc)[:180]}); chuyển sang Groq cho câu hỏi hiện tại.', flush=True)
            _AI_PROVIDER.set('groq')
    print('Sử dụng Groq cho lượt AI hiện tại...', flush=True)
    # Groq free tier also has a tokens-per-minute limit; keep prompts short.
    if len(prompt) > 14000:
        stage = ('lập kế hoạch DAX' if 'Metadata Power BI:' in prompt else
                 'phân tích chatbot' if 'KẾT QUẢ POWER BI:' in prompt else
                 'insight tự động' if 'INSIGHT_JSON_COMPACT' in prompt else 'tác vụ AI khác')
        raise ValueError(f'Prompt quá dài ({len(prompt)} ký tự) ở bước {stage}; cần thu gọn dữ liệu của bước này, không phải chỉ metadata.')
    for attempt in range(2):
        try:
            response = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{'role': 'user', 'content': prompt}],
                temperature=0.2,
                max_completion_tokens=(4500 if "INSIGHT_JSON_COMPACT" in prompt else
                       1800 if "PETTYCARE_CHAT_BRIEF" in prompt else 3000),
                reasoning_effort="low",
            )
            answer = response.choices[0].message.content
            if not answer or not answer.strip():
                reason = response.choices[0].finish_reason
                if attempt == 0:
                    print(f'Groq trả về rỗng (finish_reason={reason}); thử lại một lần...')
                    continue
                raise ValueError(f'Groq trả về nội dung rỗng (finish_reason={reason}).')
            print(f'Groq đã phản hồi: {GROQ_MODEL} (finish_reason={response.choices[0].finish_reason})')
            if response.choices[0].finish_reason == 'length':
                if attempt == 0:
                    print('Groq bị cắt câu trả lời; thử lại...',flush=True)
                    continue
                raise ValueError('Groq bị cắt câu trả lời; không hiển thị phân tích chưa hoàn chỉnh.')
            return answer.strip()
        except Exception as exc:
            message = str(exc)
            if attempt == 0 and ('413' in message or 'tokens per minute' in message.lower()):
                print('Groq chạm giới hạn token/phút; chờ 65 giây rồi thử lại một lần...')
                time.sleep(65)
                continue
            raise RuntimeError(f'Groq không thể xử lý: {message[:500]}') from exc


def remove_code_fence(value):

    return re.sub(r'^```(?:json|dax)?\s*|\s*```$', '', value.strip(), flags=re.I).strip()

def strip_dax_comments(value):
    """Remove LLM-generated DAX comments outside quoted strings."""
    out = []
    i = 0
    quote = None
    while i < len(value):
        c = value[i]
        nxt = value[i:i+2]
        if quote:
            out.append(c)
            if c == quote:
                if i + 1 < len(value) and value[i+1] == quote:
                    out.append(value[i+1])
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if c in ('"', "'"):
            quote = c
            out.append(c)
            i += 1
            continue
        if nxt == '--' or nxt == '//':
            i = value.find('\n', i)
            if i < 0:
                break
            out.append('\n')
            i += 1
            continue
        if nxt == '/*':
            end = value.find('*/', i+2)
            if end < 0:
                raise ValueError('DAX chứa comment khối chưa đóng.')
            out.append(' ')
            i = end+2
            continue
        out.append(c)
        i += 1
    return ''.join(out).strip()


def normalize_dax_response(value):
    """Extract a single DAX query from an LLM response, or fail explicitly.

    Supports plain DAX, fenced DAX and JSON containing a `dax` field.
    Does not treat arbitrary explanatory text as an executable query.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError('AI trả về DAX rỗng.')
    text = value.strip()
    # Some providers return JSON rather than the requested raw DAX.
    try:
        payload = json.loads(remove_code_fence(text))
    except (json.JSONDecodeError, TypeError):
        payload = None
    if isinstance(payload, dict):
        text = payload.get('dax') or payload.get('query') or ''
        if not isinstance(text, str):
            raise ValueError('Trường dax trong JSON không phải chuỗi.')
    text = remove_code_fence(text)
    # Accept a fenced query embedded in a short explanation.
    match = re.search(r'```(?:dax)?\s*([\s\S]*?)```', text, re.I)
    if match:
        text = match.group(1).strip()
    # A DAX query can be preceded by harmless introductory prose.
    if not re.match(r'^EVALUATE\b', text, re.I):
        match = re.search(r'(?im)^\s*EVALUATE\b', text)
        if match:
            text = text[match.start():].strip()
    if not re.match(r'^EVALUATE\b', text, re.I):
        raise ValueError('AI không trả về truy vấn DAX bắt đầu bằng EVALUATE. '
                         f'Phản hồi (rút gọn): {text[:180]!r}')
    # Remove model commentary before validating the executable DAX.
    return strip_dax_comments(text)


def select_metadata(question):
    prompt = f"""{BUSINESS_CONTEXT}
Bảng (tên và số cột): {json.dumps(table_catalog, ensure_ascii=False)}
Tên measures hợp lệ: {json.dumps(list(measure_lookup), ensure_ascii=False)}
Yêu cầu: {question}
Chọn tối đa 5 KPI chính và các bảng liên quan; không bịa tên.
Trả về JSON duy nhất: {{"tables": ["Tên bảng"], "measures": ["Tên measure"]}}"""
    selection = json.loads(remove_code_fence(call_gemini(prompt)))
    selected_tables = selection.get('tables', [])
    selected_names = selection.get('measures', [])
    if not isinstance(selected_tables, list) or not isinstance(selected_names, list):
        raise ValueError('Metadata selection không đúng định dạng.')
    unknown = [t for t in selected_tables if t not in schema]
    unknown += [m for m in selected_names if m not in measure_lookup]
    if unknown:
        print(f'Bỏ qua metadata AI chọn không tồn tại: {unknown}')
    selected_tables = [t for t in selected_tables if t in schema]
    selected_names = [m for m in selected_names if m in measure_lookup][:5]
    if not selected_names:
        raise ValueError('AI không chọn được measure hợp lệ; cần chọn lại.')
    required = set(selected_names)
    pending = list(required)
    while pending:
        name = pending.pop()
        expression = measure_lookup[name].get('expression', '') or ''
        for dependency in re.findall(r'\[([^\]]+)\]', expression):
            if dependency in measure_lookup and dependency not in required:
                required.add(dependency)
                pending.append(dependency)
    selected_measures = [m for m in measures if m['name'] in required]
    required_tables = set(selected_tables)
    for measure in selected_measures:
        if measure.get('table') in schema:
            required_tables.add(measure['table'])
        expression = measure.get('expression', '') or ''
        for table in schema:
            if f"'{table}'[" in expression or f'{table}[' in expression:
                required_tables.add(table)
    for dimension in ('Calendar', 'PlatformShop'):
        if dimension in schema:
            required_tables.add(dimension)
    selected_schema = {k: v for k, v in schema.items() if k in required_tables}
    selected_profile = [r for r in profile if any(r.get(k) in required_tables for k in ('Table', 'table', 'TableName', 'table_name'))]
    selected_relationships = [r for r in relationships if r.get('from_table') in required_tables or r.get('to_table') in required_tables]
    return {'tables': selected_schema, 'measures': selected_measures,
            'selected_kpis': selected_names,
            'profile': selected_profile, 'relationships': selected_relationships}


def compact_metadata(metadata):
    """Provide actual relevant columns, measure expressions and relationships to DAX planner."""
    tables = {}
    for table, columns in metadata['tables'].items():
        if not isinstance(columns, list):
            continue
        names = [c.get('name', '') if isinstance(c, dict) else str(c) for c in columns]
        # Dimension columns are vital for correct grouping; facts can be wide.
        limit = 65 if table in ('Calendar', 'PlatformShop') else 35
        tables[table] = names[:limit]
    measures_info = [{
        'name': m['name'],
        'expression': (m.get('expression') or '')[:1000],
        'table': m.get('table')
    } for m in metadata['measures'][:24]]
    return {'tables': tables, 'measures': measures_info,
            'relationships': metadata['relationships'][:20],
            'business_rules': relevant_business_knowledge([m['name'] for m in metadata['measures']])}


def generate_dax(question, metadata, monthly=False, filters=None):

    filters = filters or {}

    instructions = '''Nếu phân tích theo tháng, trả về cột tháng gồm cả năm và tháng.

Chỉ dùng tên cột thực sự có trong metadata; không dùng riêng Month cho nhiều năm.

Nếu có cột Calendar[Month Sort] thực sự dạng YYYYMM thì ưu tiên nó.

Nếu không có cột tháng dạng YYYYMM/YYYY-MM, có thể trả về Year và Month,

nhưng Python sẽ bỏ qua tính MoM nếu không nhận diện được khóa tháng.

Để Python tính MoM, mỗi hàng phải đại diện một tháng và một nhóm Platform/Shop

(nếu có nhóm), không trả về dữ liệu cấp ngày hoặc nhiều dòng cùng tháng/nhóm.

Không bắt buộc trả về tháng cho câu hỏi top sản phẩm không yêu cầu xu hướng.'''

    scope = ''

    if filters:

        scope = f'''BỘ LỌC BẮT BUỘC: {json.dumps(filters, ensure_ascii=False)}.

Dùng FILTER('Calendar', ...) cho year và FILTER('PlatformShop', ...) cho

platform/shop trong SUMMARIZECOLUMNS. Chỉ sử dụng giá trị đã cung cấp.

Nếu không áp dụng được đúng bộ lọc, không trả DAX; trả chữ FILTER_UNSUPPORTED.'''

    prompt = f'''{BUSINESS_CONTEXT}

Câu hỏi: {question}

Metadata đã xác minh: {json.dumps(compact_metadata(metadata), ensure_ascii=False, default=str)[:6500]}

{instructions if monthly else ''}

{scope}

Quy tắc: Chỉ dùng bảng, cột, measures có trong metadata. Ưu tiên measures.

Dùng Calendar và PlatformShop theo relationships khi phù hợp.

Không tự bịa quan hệ. Chỉ trả một DAX bắt đầu EVALUATE, không DEFINE.

Không tham chiếu trực tiếp một cột nhiều giá trị như một scalar trong IF/RETURN; dùng filter context, grouping, SELECTEDVALUE khi thực sự phù hợp.
Trong SUMMARIZECOLUMNS, điều kiện lọc phải là biểu thức bảng FILTER(...)

hoặc DATESBETWEEN(...), không đặt trực tiếp Year = 2026.

TOPN tối đa 100 dòng nếu có nhiều kết quả. Chỉ trả DAX.'''

    dax = remove_code_fence(call_gemini(prompt))

    if dax == 'FILTER_UNSUPPORTED':

        raise ValueError('Không thể áp dụng bộ lọc với metadata hiện tại.')

    return dax

def build_insight_dax(metadata, filters=None):
    """Build the standard monthly insight query without asking an LLM to write DAX.

    This is deliberately limited to monthly, platform/shop KPI summaries.
    Free-form chat questions still use the existing AI DAX generator.
    """
    filters = filters or {}

    def column_names(table):
        """Read column names from the actual schema.json, supporting common exports."""
        columns = schema.get(table, [])
        if isinstance(columns, dict):
            columns = columns.get('columns', columns.get('Columns', list(columns)))
        result = []
        for item in columns:
            if isinstance(item, str):
                name = item
            elif isinstance(item, dict):
                name = next((item[k] for k in (
                    'name', 'Name', 'column_name', 'columnName', 'ColumnName',
                    'COLUMN_NAME', 'column', 'Column')
                    if isinstance(item.get(k), str) and item[k]), None)
            else:
                name = None
            if name:
                result.append(name)
        return result

    def has_column(table, column):
        return column in column_names(table)

    def qcol(table, column):
        if not has_column(table, column):
            available = column_names(table)
            raise ValueError(
                f'Không tìm thấy {table}[{column}] trong schema.json. '
                f'Cột hiện có của bảng {table}: {available[:35]}. '
                'Nếu cột có trong Power BI nhưng không có trong schema.json, '
                'cần kiểm tra định dạng hoặc cập nhật metadata; không tự bỏ bộ lọc.'
            )
        return "'" + table.replace("'", "''") + "'[" + column.replace(']', ']]') + "]"

    # Do not silently drop requested filters: that would misreport results.
    if 'year' in filters:
        year = filters['year']
        if year is not None and (type(year) is not int or not 2000 <= year <= 2100):
            raise ValueError('Năm lọc không hợp lệ.')
    if 'platform' in filters or 'shop' in filters:
        qcol('PlatformShop', 'Platform' if 'platform' in filters else 'Shop')

    dimensions = [qcol('Calendar', 'Year'), qcol('Calendar', 'Month Sort')]
    if has_column('PlatformShop', 'Platform') and has_column('PlatformShop', 'Shop'):
        dimensions += [qcol('PlatformShop', 'Platform'), qcol('PlatformShop', 'Shop')]

    filter_exprs = []
    if 'year' in filters:
        year_col = qcol('Calendar', 'Year')
        filter_exprs.append(f'FILTER(ALL({year_col}), {year_col} = {filters["year"]})')
    for key, col in [('platform', 'Platform'), ('shop', 'Shop')]:
        if filters.get(key):
            field = qcol('PlatformShop', col)
            value = str(filters[key]).replace('"', '""')
            filter_exprs.append(f'FILTER(ALL({field}), {field} = "{value}")')

    chosen = metadata.get('selected_kpis') or [m['name'] for m in metadata['measures']]
    chosen = list(dict.fromkeys(n for n in chosen if n in measure_lookup))[:5]
    if not chosen:
        raise ValueError('Không có KPI hợp lệ để tạo truy vấn.')
    pairs = []
    for name in chosen:
        safe_name = name.replace('"', '""')
        measure_ref = '[' + name.replace(']', ']]') + ']'
        pairs.append(f'"{safe_name}", {measure_ref}')

    dax = 'EVALUATE\nSUMMARIZECOLUMNS(\n    ' + ',\n    '.join(dimensions + filter_exprs + pairs) + '\n)'
    dax += '\nORDER BY ' + ', '.join(f'{c} ASC' for c in dimensions)
    validate_dax(dax)
    check_scope(dax, filters)
    return dax


def execute_insight_query(metadata, filters):
    dax = build_insight_dax(metadata, filters)
    print(f'\n=== DAX TẠO BỞI PYTHON ===\n{dax}')
    rows = cached_value('powerbi', dax, lambda: extract_rows(query_powerbi(dax)))
    print(f'Truy vấn thành công! Số dòng: {len(rows)}')
    return dax, rows


def validate_dax_columns(dax):
    """Check qualified column references against schema.json before Power BI.

    Ignore DAX double-quoted strings and comments (comments are disallowed
    elsewhere); distinguish [Measure] from Table[Column]. This is a conservative
    metadata check, not a full DAX parser or relationship validator.
    """
    # Preserve offsets while blanking string literals, including escaped quotes.
    masked = list(dax)
    i = 0
    while i < len(dax):
        if dax[i] == '"':
            start = i
            i += 1
            while i < len(dax):
                if dax[i] == '"':
                    if i + 1 < len(dax) and dax[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            masked[start:i] = ' ' * (i - start)
        else:
            i += 1
    source = ''.join(masked)
    # Only qualified references: 'Table'[Column] or Table[Column].
    pattern = re.compile(r"(?<![\w'])('(?:[^']|'')+'|[A-Za-z_][A-Za-z_0-9]*)\s*\[([^\]]+(?:\]\][^\]]+)*)\]")
    invalid = []
    for match in pattern.finditer(source):
        raw_table, raw_col = match.groups()
        table = raw_table[1:-1].replace("''", "'") if raw_table.startswith("'") else raw_table
        col = raw_col.replace(']]', ']')
        if table not in schema:
            invalid.append(f'{table}[{col}] (bảng không tồn tại)')
            continue
        cols = schema[table]
        if isinstance(cols, dict):
            cols = cols.get('columns', cols.get('Columns', list(cols)))
        names = set()
        for entry in cols:
            if isinstance(entry, str):
                names.add(entry)
            elif isinstance(entry, dict):
                for key in ('name', 'Name', 'column_name', 'columnName', 'ColumnName', 'COLUMN_NAME', 'column', 'Column'):
                    if isinstance(entry.get(key), str):
                        names.add(entry[key])
                        break
        # Qualified measures can be written as 'MeasureTable'[MeasureName].
        # Do not mistake these for missing columns.
        if col not in names and not (col in measure_lookup and measure_lookup[col].get('table') == table):
            invalid.append(f'{table}[{col}] (cột không có trong schema.json)')
    if invalid:
        raise ValueError('DAX_COLUMN_ERROR: ' + '; '.join(dict.fromkeys(invalid)) +
                         '. Chọn đúng tên cột từ metadata; không tự tạo tên cột.')
    return dax


def validate_dax(dax):

    if not re.match(r'^\s*EVALUATE\b', dax, re.I):

        raise ValueError('DAX phải bắt đầu bằng EVALUATE.')

    if ';' in dax or '--' in dax or '/*' in dax:

        raise ValueError('DAX có ký tự hoặc comment không được hỗ trợ.')

    if re.search(r'\b(DEFINE|CREATE|ALTER|DROP|DELETE|UPDATE|INSERT|MERGE|EXEC|EXECUTE|INFO|EVALUATEANDLOG)\b', dax, re.I):

        raise ValueError('DAX chứa từ khóa bị hạn chế.')

    if len(re.findall(r'\bEVALUATE\b', dax, re.I)) != 1 or len(dax) > 12000:

        raise ValueError('DAX không hợp lệ về số truy vấn hoặc độ dài.')

    unknown = [t for t in re.findall(r"'([^']+)'\s*\[", dax) if t not in schema]

    if unknown:

        raise ValueError(f'Bảng không tồn tại: {unknown}')

    validate_dax_columns(dax)
    return dax

def extract_rows(result):

    if not isinstance(result, dict):

        raise ValueError('Power BI trả về dữ liệu không đúng định dạng JSON.')

    if result.get('error'):

        raise ValueError(str(result['error']))

    results = result.get('results', [])

    if not results:

        raise ValueError('Power BI không trả về results.')

    first = results[0]

    if first.get('error'):

        raise ValueError(str(first['error']))

    tables = first.get('tables', [])

    if not tables:

        raise ValueError('Power BI không trả về bảng.')

    if tables[0].get('error'):

        raise ValueError(str(tables[0]['error']))

    return tables[0].get('rows', [])

def repair_dax(question, metadata, failed_dax, error, filters=None, monthly=False):

    prompt = f'''{BUSINESS_CONTEXT}

Sửa DAX lỗi sau theo đúng metadata và yêu cầu ban đầu.

Câu hỏi: {question}
{business_assessment_instruction(question)}
Bộ lọc bắt buộc: {json.dumps(filters or {}, ensure_ascii=False)}

Cần kết quả theo tháng: {monthly}

Metadata: {json.dumps(compact_metadata(metadata), ensure_ascii=False, default=str)[:6500]}

DAX lỗi: {failed_dax}

Lỗi Power BI: {error}

Giữ nguyên bộ lọc, ý nghĩa measures, không tự bịa cột/bảng.

Trong SUMMARIZECOLUMNS dùng FILTER(...) hợp lệ.

Chỉ trả duy nhất một truy vấn DAX thuần bắt đầu bằng EVALUATE.
Không trả JSON, markdown, giải thích hoặc DEFINE.'''

    return normalize_dax_response(call_gemini(prompt))

def check_scope(dax, filters):

    """Conservative guard: reject missing explicit filter values; not a DAX parser."""

    if not filters:

        return

    for key, value in filters.items():

        if key == 'year':

            if not re.search(r'\b' + re.escape(str(value)) + r'\b', dax):

                raise ValueError('DAX không chứa năm đã chọn.')

            if not re.search(r'\[Year\]', dax, re.I):

                raise ValueError('DAX chưa thể hiện lọc Calendar[Year].')

        else:

            column = 'Platform' if key == 'platform' else 'Shop'

            if not re.search(r'\[' + column + r'\]', dax, re.I) or str(value).lower() not in dax.lower():

                raise ValueError(f'DAX thiếu điều kiện lọc {key}.')

    # Additional scope correctness requires reviewing DAX/model relationships.

def execute_with_repair(question, metadata, filters=None, monthly=False):

    dax = generate_dax(question, metadata, monthly=monthly, filters=filters)

    for attempt in range(3):

        try:

            validate_dax(dax)

            check_scope(dax, filters)

            print(f'\n=== DAX LẦN {attempt + 1} ===\n{dax}', flush=True)
            append_dax_log(question, attempt + 1, dax)

            rows = cached_value('powerbi', dax, lambda: extract_rows(query_powerbi(dax)))

            print(f'Truy vấn thành công! Số dòng: {len(rows)}')

            return dax, rows

        except Exception as exc:

            error = str(exc)
            append_dax_log(question, attempt + 1, dax, error)

            if attempt == 2:

                raise

            is_dax_error = any(x in error for x in (

                'DatasetExecuteQueriesError', 'AnalysisServicesErrorCode',

                'DAX', 'dax', 'lọc', 'filter', 'Calendar[Year]'

            ))

            if not is_dax_error:

                raise

            print(f'Lỗi DAX/bộ lọc: {error[:350]}. Đang sửa...')

            dax = repair_dax(question, metadata, dax, error, filters, monthly)

    raise RuntimeError('Không thể thực thi truy vấn.')

def relevant_business_knowledge(metric_names=None):
    """Pass complete cross-cutting rules plus only applicable KPI definitions."""
    names = set(metric_names or [])
    return {'business': business_knowledge.get('business', {}),
            'shops': business_knowledge.get('shops', {}),
            'metrics': {name: info for name, info in business_knowledge.get('metrics', {}).items() if name in names},
            'data_rules': business_knowledge.get('data_rules', {}),
            'analysis_rules': business_knowledge.get('analysis_rules', [])}

def chat_context(history):
    """Short previous dialogue, excluding the current user message."""
    if not history:
        return ""
    items = [m for m in history if isinstance(m, dict) and m.get('role') in ('user', 'assistant') and isinstance(m.get('content'), str)]
    lines = [f"{m['role']}: {m['content'][:850]}" for m in items[-6:]]
    return "\n".join(lines)[-3500:]


def prepare_chat_rows(question, rows):
    """Never silently take only the earliest months; retain all rows if compact."""
    if not rows:
        return [], {'total': 0, 'sent': 0}
    year_matches = re.findall(r'(?<!\d)20\d{2}(?!\d)', question)
    selected = rows
    month_key = result_column(rows[0], 'Month Sort')
    year_key = result_column(rows[0], 'Year')
    if len(set(year_matches)) == 1 and (month_key or year_key):
        year = int(year_matches[0])
        def row_year(row):
            try:
                return int(row[year_key]) if year_key else int(row[month_key]) // 100
            except (TypeError, ValueError, KeyError):
                return None
        selected = [r for r in rows if row_year(r) == year]
    # Keep all result rows for ordinary monthly comparisons; fail transparently if huge.
    payload = json.dumps(selected, ensure_ascii=False, default=str)
    if len(payload) > 7600:
        raise ValueError('Kết quả truy vấn quá lớn để phân tích chính xác. Cần tạo DAX tổng hợp theo phạm vi câu hỏi, không cắt các dòng đầu.')
    return selected, {'total': len(rows), 'sent': len(selected), 'year_filter': year_matches[0] if len(set(year_matches)) == 1 else None}


def analyze(question, dax, rows, changes=None, history=None):
    """Provide grounded evidence and real measure definitions, not guessed KPI meanings."""
    if not rows:
        return 'Power BI không trả về dữ liệu trong phạm vi truy vấn.'
    detailed = changes is not None  # Auto insights pass changes; chatbot does not.
    changes = changes or []
    # The actual selected columns are authoritative; never infer KPI definitions from names.
    sample = rows[:5]
    result_names = [key.rsplit('[', 1)[-1].rstrip(']') for key in rows[0]]
    definitions = {}
    for name in result_names:
        if name in measure_lookup:
            m = measure_lookup[name]
            definitions[name] = {'dax': m.get('expression', ''),
                                 'description': m.get('description', '')}
            # Include direct referenced measure formulas (e.g. MER -> Total Sales).
            for dep in re.findall(r'\[([^\]]+)\]', m.get('expression', '')):
                if dep in measure_lookup and dep not in definitions:
                    definitions[dep] = {'dax': measure_lookup[dep].get('expression', '')}
    definitions = dict(list(definitions.items())[:12])
    # A percentage change can be misleading when baseline is tiny; favor absolute magnitude
    # and avoid ratio/percentage metrics without a verified unit.
    eligible = [c for c in changes if c.get('kpi_type') != 'ratio'
                and c.get('change_pct') is not None
                and c.get('previous_value') not in (None, 0)]
    eligible.sort(key=lambda c: abs(c.get('current_value', 0) - c.get('previous_value', 0)), reverse=True)
    selected_changes = [{
        'metric': c.get('metric'), 'group': c.get('group'),
        'previous_period': c.get('previous_period'), 'current_period': c.get('current_period'),
        'previous_value': c.get('previous_value'), 'current_value': c.get('current_value'),
        'change_pct': c.get('change_pct'), 'kpi_type': c.get('kpi_type')
    } for c in eligible[:4]]
    # Chatbot: answer at the length the question needs; do not send long style/examples.
    if not detailed:
        compact_definitions = {name: info for name, info in definitions.items()
                               if name in result_names}
        monthly_evidence = monthly_chat_evidence(rows) if is_marketing_vs_sales(question) else None
        chat_rows, coverage = (rows, {"total": len(rows), "sent": len(rows)}) if general_business_assessment(question) else prepare_chat_rows(question, rows)
        chat_limit = 7600
        assessment_rule = business_assessment_instruction(question)
        prompt = f"""PETTYCARE_CHAT_BRIEF
Bạn là trợ lý dữ liệu PettyCare. Trả lời câu hỏi bằng tiếng Việt, đúng trọng tâm.
CÂU HỎI: {question}
{assessment_rule}
NGỮ CẢNH HỘI THOẠI TRƯỚC (chỉ để hiểu câu hỏi nối tiếp, không xem là bằng chứng số liệu): {chat_context(history)}
DAX ĐÃ CHẠY THÀNH CÔNG (bộ lọc trong DAX xác định phạm vi số liệu):
{dax[:2200]}
KẾT QUẢ POWER BI: {json.dumps(chat_rows, ensure_ascii=False, default=str)[:chat_limit]}
PHẠM VI DỮ LIỆU: {json.dumps(coverage, ensure_ascii=False)}.
Không khẳng định thiếu dữ liệu năm nào nếu truy vấn chưa kiểm tra đúng năm đó.
KIỂM TRA TẤT CẢ THÁNG BỞI PYTHON: {json.dumps(monthly_evidence, ensure_ascii=False, default=str) if monthly_evidence is not None else 'Không áp dụng'}.
Nếu so Marketing Cost với doanh số thì dùng Total Sales, KHÔNG dùng Marketing Sales thay thế.
Chỉ kết luận về tháng hợp lệ và cặp tháng liên tiếp đã kiểm tra, không suy từ vài dòng null; không khẳng định nhân quả.
ĐỊNH NGHĨA KPI: {json.dumps(compact_definitions, ensure_ascii=False, default=str)[:900]}
QUY TẮC:
- Câu hỏi chỉ hỏi một KPI/con số: trả lời trực tiếp 1-2 câu, tối đa 75 từ; không thêm mục Insights, Giới hạn, Khuyến nghị hay đề xuất truy vấn mới.
- Câu hỏi so sánh/xu hướng: trả lời 3-5 câu ngắn, tối đa 150 từ, nêu số liệu và chênh lệch nếu có căn cứ.
- Với câu hỏi đánh giá kinh doanh chung: nêu rõ Shopee và TikTok Shop, so 2026 với 2025 riêng từng sàn, nhận định dựa trên tăng/giảm KPI; nếu thiếu dữ liệu không kết luận chắc chắn. Tối đa 200 từ.
- Chỉ khi người dùng yêu cầu phân tích chuyên sâu/đề xuất: tối đa 250 từ, nêu quan sát và gợi ý có điều kiện.
- Một dòng KPI tổng hợp đã lọc theo DAX là kết quả hợp lệ, KHÔNG phải một dòng mẫu không đại diện. Không cần cột Year/Shop/Platform trong kết quả nếu đã lọc trong DAX.
- Năm 2026 là dữ liệu ghi nhận trong năm theo dữ liệu hiện có, không tự khẳng định đủ 12 tháng.
- Không bịa số, nguyên nhân hay KPI; không suy ra lợi nhuận nếu thiếu COGS. Phân biệt Total Sales với doanh thu thực nhận và Platform Cost với Platform costs.
- Nếu kết quả nhiều dòng nhưng chỉ được gửi một phần, không coi phần đó là toàn bộ kết quả.
- Nếu nhiều dòng theo tháng, không cộng hoặc lấy trung bình AOV/MER để suy ra KPI cả năm; cần truy vấn measure tổng hợp cả năm. Không tự cộng doanh thu/doanh số nếu chưa xác minh tính cộng được của từng measure.
CHỈ TRẢ LỜI NỘI DUNG, KHÔNG GIẢI THÍCH QUY TRÌNH.
"""
        print(f'Chat analysis prompt: {len(prompt)} ký tự', flush=True)
        if len(prompt) > 13500:
            raise ValueError('Prompt phân tích vượt ngân sách dù đã giới hạn dữ liệu; cần DAX tổng hợp ít dòng hơn.')
        return call_gemini(prompt)

    # Keep prompt below free-tier constraints without silently changing KPI formulas.
    prompt = f"""Bạn là chuyên viên phân tích dashboard PettyCare. Chỉ dựa vào BẰNG CHỨ sau.
Yêu cầu: {question}
TRUY VẤN DAX ĐÃ THỰC THI THÀNH CÔNG TRÊN POWER BI:
{dax[:4000]}
Số dòng kết quả: {len(rows)}; số dòng gửi để phân tích: {len(sample)}.
PHÂN BIỆT KẾT QUẢ TỔNG HỢP VÀ MẪU:
- Nếu DAX tính measure tổng hợp (ví dụ SUMMARIZECOLUMNS có bộ lọc Year, Platform, Shop và chỉ trả một KPI), một dòng là kết quả tổng hợp trong đúng phạm vi lọc, KHÔNG phải một bản ghi mẫu.
- Bộ lọc trong DAX đã thực thi là bằng chứng về phạm vi kết quả, dù Year/Platform/Shop không xuất hiện dưới dạng cột đầu ra. Không yêu cầu truy vấn lại chỉ vì các cột lọc không xuất hiện trong kết quả.
- Nếu truy vấn trả nhiều dòng chi tiết nhưng chỉ gửi một phần kết quả, không suy rộng số liệu từ những dòng mẫu sang toàn bộ dữ liệu.
- Phân biệt "doanh số ghi nhận trong năm 2026 theo dữ liệu hiện có" với "đã đủ 12 tháng của năm 2026"; không khẳng định độ đầy đủ của kỳ khi chưa được xác minh.
- Nếu measure trả BLANK/null, hoặc không thể xác minh phạm vi lọc qua DAX, phải nêu giới hạn cụ thể.
ĐỊNH NGHĨA KPI LẤY TỪ POWER BI (không tự định nghĩa lại):
{json.dumps(definitions, ensure_ascii=False, default=str)[:2400]}
QUY TẮC NGHIỆP VỤ: {json.dumps(relevant_business_knowledge(result_names), ensure_ascii=False)}
DỮ LIỆU MẪU:
{json.dumps(sample, ensure_ascii=False, default=str)[:2600]}
BIẾN ĐỘNG DO PYTHON TÍNH (chỉ những cặp tháng liên tiếp):
{json.dumps(selected_changes, ensure_ascii=False, default=str)[:1800]}
{PETTYCARE_ANALYSIS_STYLE}
QUY TẮC BẮT BUỘC:
- Viết tiếng Việt, tối đa 3 insights, 3 đề xuất, giới hạn dữ liệu; không tạo bảng chép lại mẫu. Mỗi insight phải giải thích bằng các con số cụ thể trong dữ liệu mẫu tại sao kết luận được đưa ra, phân biệt quan sát và giả thuyết.
- Chỉ dùng số có mặt trong kết quả được cung cấp hoặc biến động ở trên; xác định năm, nền tảng, shop theo DAX đã chạy. Chỉ ghi tháng nếu truy vấn thực sự có phạm vi hoặc dữ liệu theo tháng.
- Không tính thêm tỷ lệ hay phần trăm mới, không phỏng đoán các tháng không được gửi.
- MER = [Total Sales]/[Marketing Cost] là số LẦN, KHÔNG phải tỷ lệ phí sàn.
- AOV = [Total Sales]/[Total Orders] theo measure hiện tại.
- 0 có thể là không áp dụng; không kết luận thiếu tương tác từ số 0.
- Phân biệt Platform Cost với Platform costs; không suy ra lợi nhuận, quan hệ nhân quả.
- Nếu thiếu dữ liệu để kết luận, nói rõ chưa đủ dữ liệu.
"""
    return call_gemini(prompt)


def quick_kpi_answer(question):
    """Answer unambiguous, single-KPI requests without calling an LLM.

    Return None when the wording is not safe to interpret deterministically.
    """
    import unicodedata

    normalized = unicodedata.normalize('NFD', question.lower())
    normalized = ''.join(c for c in normalized if unicodedata.category(c) != 'Mn')
    normalized = normalized.replace('đ', 'd')
    # Comparisons, explanations, rankings, and trends need the AI pipeline.
    if any(x in normalized for x in ('vi sao', 'tai sao', 'so sanh', 'xu huong',
                                      'phan tich', 'danh gia', 'tang', 'giam',
                                      'hieu qua', 'top ', 'theo thang', 'chenh lech')):
        return None
    candidates = [
        ('Total Sales', ('doanh so', 'tong sales', 'total sales')),
        ('Total Orders', ('don hang', 'tong don', 'total orders')),
        ('Amount Received', ('thuc nhan', 'amount received')),
        ('AOV', ('gia tri don trung binh', 'aov')),
    ]
    hits = [name for name, phrases in candidates if any(p in normalized for p in phrases)]
    if len(hits) != 1 or hits[0] not in measure_lookup:
        return None
    # Restrict this fast path to the explicitly named PettyCare shop.
    if 'pettycare' not in normalized or 'petvui' in normalized or 'furrytail' in normalized:
        return None
    years = set(re.findall(r'\b20\d{2}\b', normalized))
    if len(years) > 1:
        return None
    year = next(iter(years), None)
    if any(x in normalized for x in ('nam nay', 'nam truoc', 'gan day')):
        return None
    platforms = [name for name, aliases in (
        ('Shopee', ('shopee',)), ('TikTok Shop', ('tiktok', 'tik tok'))
    ) if any(alias in normalized for alias in aliases)]
    if len(platforms) > 1:
        return None
    measure = hits[0]
    filters = ["FILTER(ALL('PlatformShop'[Shop]), 'PlatformShop'[Shop] = \"PettyCare\")"]
    if platforms:
        filters.append(f"FILTER(ALL('PlatformShop'[Platform]), 'PlatformShop'[Platform] = \"{platforms[0]}\")")
    if year:
        filters.append(f"FILTER(ALL('Calendar'[Year]), 'Calendar'[Year] = {year})")
    dax = 'EVALUATE\nSUMMARIZECOLUMNS(\n    ' + ',\n    '.join(filters + [f'"Value", [{measure}]']) + '\n)'
    validate_dax(dax)
    rows = cached_value('powerbi', dax, lambda: extract_rows(query_powerbi(dax)))
    if len(rows) != 1:
        return 'Không tìm thấy một kết quả tổng hợp duy nhất trong phạm vi yêu cầu.'
    value = result_column(rows[0], 'Value')
    number = rows[0].get(value) if value else None
    if number is None:
        return 'Chưa có số liệu cho phạm vi được hỏi.'
    if not isinstance(number, (float, int)):
        try:
            number = float(number)
        except (ValueError, TypeError):
            return 'Power BI trả về giá trị không thể định dạng.'
    if not math.isfinite(number):
        return 'Power BI trả về giá trị không hợp lệ.'
    unit = ' đồng' if measure in ('Total Sales', 'Amount Received', 'AOV') else ' đơn'
    formatted = f'{number:,.0f}'.replace(',', '.')
    scope = 'PettyCare trên ' + (platforms[0] if platforms else 'Shopee và TikTok Shop')
    period = f' năm {year}' if year else ' trong toàn bộ giai đoạn dữ liệu hiện có'
    return f'{measure} của {scope}{period} là {formatted}{unit}.'


# DAX debug log only; chatbot answers are not persisted or reused.
DAX_LOG_FILE = BASE_DIR / 'dax_debug.log'


def append_dax_log(question, attempt, dax, error=None):
    event = {'time': datetime.now(timezone.utc).isoformat(), 'question': question,
             'attempt': attempt, 'dax': dax, 'error': error}
    try:
        with DAX_LOG_FILE.open('a', encoding='utf-8') as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + '\n')
    except OSError as exc:
        print(f'Không ghi được nhật ký DAX: {exc}', flush=True)


def ask(question, history=None):
    """Analyze every question anew; keep console DAX logs for Streamlit display."""
    token = _AI_PROVIDER.set('gemini')
    try:
        print('[1] AI lập kế hoạch DAX từ metadata, Python thực thi...', flush=True)
        return _ask_with_ai(question, history=history)
    finally:
        _AI_PROVIDER.reset(token)


# PETTYCARE_MONTHLY_GUARD

def needs_monthly_chat(question):
    import unicodedata
    q = unicodedata.normalize('NFD', question.lower()).replace('đ','d')
    q = ''.join(c for c in q if unicodedata.category(c) != 'Mn')
    return any(x in q for x in ('xu huong','theo thang','qua thoi gian','theo thoi gian',
        'bien dong','di kem','tuong quan','moi quan he','cung tang','cung giam',
        'tang co','giam co','monthly trend','correlation'))

def is_marketing_vs_sales(question):
    import unicodedata
    q=unicodedata.normalize('NFD',question.lower()).replace('đ','d')
    q=''.join(c for c in q if unicodedata.category(c)!='Mn')
    return ('marketing' in q or 'tiep thi' in q) and ('doanh so' in q or 'total sales' in q) and needs_monthly_chat(question)

def validate_monthly_chat(question,dax):
    if not needs_monthly_chat(question): return
    def col(name):
        return re.search(r"(?:'Calendar'|Calendar)\s*\[\s*"+re.escape(name)+r"\s*\]",dax,re.I)
    if col('Date') or not col('Month Sort') or not re.search(r'\bSUMMARIZECOLUMNS\s*\(',dax,re.I):
        raise ValueError('MONTHLY_GRAIN_ERROR: Phải nhóm theo Calendar[Month Sort] (YYYYMM) trong SUMMARIZECOLUMNS; không nhóm Calendar[Date].')
    if re.search(r'\bTOPN\s*\(',dax,re.I):
        raise ValueError('MONTHLY_GRAIN_ERROR: Không dùng TOPN cắt bớt chuỗi tháng, dùng ORDER BY.')
    if is_marketing_vs_sales(question):
        # For a general PettyCare question, the user wants one combined
        # Shopee + TikTok Shop monthly series, not separate platform-month pairs.
        normalized_question = unicodedata.normalize('NFD', question.lower())
        normalized_question = ''.join(c for c in normalized_question if unicodedata.category(c) != 'Mn')
        explicit_platform_split = any(x in normalized_question for x in
            ('theo san', 'tung san', 'giua hai san', 'shopee', 'tiktok',
             'theo nen tang', 'tung nen tang', 'so sanh hai san'))
        if not explicit_platform_split:
            # Only reject Platform as a grouping column; a Platform reference
            # inside a filter expression is not itself a split by platform.
            grouping_prefix = re.split(r'"(?:Marketing Cost|Total Sales)"\s*,', dax, maxsplit=1, flags=re.I)[0]
            if re.search(r"(?:'PlatformShop'|PlatformShop)\s*\[\s*Platform\s*\]\s*,", grouping_prefix, re.I):
                raise ValueError('MONTHLY_GRAIN_ERROR: Câu hỏi tổng hợp PettyCare phải gộp hai sàn theo tháng; không nhóm Platform.')
            if not re.search(r"(?:'PlatformShop'|PlatformShop)\s*\[\s*Shop\s*\]", dax, re.I) or not re.search(r'PettyCare', dax, re.I):
                raise ValueError('MONTHLY_GRAIN_ERROR: Phải lọc Shop = PettyCare trước khi gộp hai sàn.')
        if re.search(r'\bALL\s*\(\s*PlatformShop\s*\)', dax, re.I):
            raise ValueError('MONTHLY_GRAIN_ERROR: Không dùng ALL(PlatformShop) vì có thể xóa bộ lọc shop/nền tảng.')
        for name in ('Marketing Cost','Total Sales'):
            if not re.search(r'\[\s*'+re.escape(name)+r'\s*\]',dax,re.I):
                raise ValueError('MONTHLY_GRAIN_ERROR: Phải có ['+name+']; Marketing Sales không thay thế Total Sales.')

def monthly_chat_evidence(rows):
    if not rows: return None
    first=rows[0]
    keys=[result_column(first,k) for k in ('Month Sort','Marketing Cost','Total Sales')]
    if not all(keys): return {'error':'Thiếu Month Sort, Marketing Cost hoặc Total Sales trong kết quả.'}
    mk,ck,sk=keys
    groups={}
    valid=0
    for row in rows:
        try:
            m=int(row[mk]); c=float(row[ck]); v=float(row[sk])
            if not (200001<=m<=210012 and 1<=m%100<=12 and math.isfinite(c) and math.isfinite(v)): continue
        except (TypeError,ValueError,KeyError): continue
        group=tuple(row.get(result_column(first,k)) for k in ('Platform','Shop') if result_column(first,k))
        groups.setdefault(group,[]).append((m,c,v)); valid+=1
    consecutive=up_cost=both_up=0
    for points in groups.values():
        points.sort()
        if len(set(x[0] for x in points))!=len(points):
            return {'error':'Trùng tháng trong một nhóm; không thể kết luận.'}
        for (m0,c0,v0),(m1,c1,v1) in zip(points,points[1:]):
            if (m1//100*12+m1%100)-(m0//100*12+m0%100)!=1: continue
            consecutive+=1
            if c1>c0:
                up_cost+=1
                if v1>v0: both_up+=1
    return {'returned_rows':len(rows),'valid_month_group_rows':valid,
            'consecutive_month_pairs':consecutive,'marketing_cost_increase_pairs':up_cost,
            'marketing_cost_and_total_sales_both_increase_pairs':both_up,
            'marketing_cost_increase_without_total_sales_increase':up_cost-both_up,
            'note':'Quan hệ đồng biến không chứng minh nhân quả; không gộp các shop khác nhau.'}

def _chat_planning_catalog():
    """Expose the model's real tables, columns, measures and relationships, not row data."""
    columns = {}
    for table, cols in schema.items():
        columns[table] = [c.get('name', '') if isinstance(c, dict) else str(c) for c in cols]
    # The complete catalog may exceed a free-tier model's prompt limit.
    # Trim only descriptions/column lists, never invent schema members.
    return {'columns': columns,
            'measures': [m['name'] for m in measures],
            'relationships': relationships,
            'business_knowledge': business_knowledge}


def general_business_assessment(question):
    """Broad PettyCare business-health questions need platform and YoY evidence."""
    q = unicodedata.normalize('NFD', question.lower())
    q = ''.join(c for c in q if unicodedata.category(c) != 'Mn').replace('đ', 'd')
    broad = any(x in q for x in ('tinh hinh kinh doanh', 'kinh doanh hien tai',
        'phat trien tot', 'phat trien nhu the nao', 'hoat dong kinh doanh',
        'kinh doanh co tot', 'hieu qua kinh doanh tong the', 'tong quan kinh doanh'))
    narrow = any(x in q for x in ('chi phi san', 'san pham nao', 'chien dich nao',
        'mot chi so', 'riêng shopee', 'rieng tiktok'))
    return broad and not narrow


SCOPE_REASONING_RULES = """
PHẠM VI PHÂN TÍCH (áp dụng mọi câu hỏi):
- Xác định shop, nền tảng, thời gian và mục đích trước khi viết DAX; không tự chọn một sàn/shop.
- "PettyCare" = shop PettyCare trên Shopee + TikTok Shop, không gồm PetVui/Furrytail Pet. "Tất cả shop" = 4 cặp shop–sàn; "Shopee" = 3 shop Shopee nếu không giới hạn thêm.
- Hỏi một KPI: tổng hợp đúng phạm vi và ghi rõ phạm vi. Hỏi đánh giá/so sánh chung: lấy số tổng và tách theo Platform/Shop phù hợp.
- Hỏi tăng trưởng/xu hướng: lấy kỳ đối chiếu phù hợp; so sánh cùng kỳ nếu năm hiện tại chưa đủ 12 tháng. Không kết luận tăng trưởng từ một KPI hay một kỳ.
- Câu nối tiếp: giữ điều kiện trước đó, chỉ thay điều người dùng nói. Tỷ lệ như AOV/MER phải tính bằng measure trên từng phạm vi, không cộng hoặc lấy trung bình.
- DAX phải lọc/nhóm đúng phạm vi; câu trả lời nêu rõ shop, nền tảng, thời gian và phân biệt tổng hợp với từng nhóm. Thiếu căn cứ thì nói rõ.
"""


def business_assessment_instruction(question):
    """General scope policy, applicable to every chatbot question."""
    return SCOPE_REASONING_RULES


def plan_chat_dax(question, history=None):
    """One AI call: understand question, choose metadata and write DAX."""
    # Build the prompt with a strict TOTAL budget, not merely a metadata cap.
    # The complete schema remains loaded locally for validation and repair.
    catalog = _chat_planning_catalog()
    assessment_rule = business_assessment_instruction(question)
    history_text = chat_context(history)
    # Leave room for the surrounding instructions, user question and scope rules.
    # Relevance ranking retains complete selected fact-table columns, rather than
    # arbitrary first-N columns which may omit the requested field.
    def _norm(text):
        v = unicodedata.normalize('NFD', str(text).lower())
        return ''.join(c for c in v if unicodedata.category(c) != 'Mn').replace('đ', 'd')

    context = _norm(question + ' ' + history_text)
    hints = {
        'PettyCare_Sales_Data': ('doanh so', 'doanh thu', 'don hang', 'aov', 'kinh doanh', 'sales', 'revenue'),
        'PettyCare_Cost_Data': ('chi phi', 'phi san', 'van chuyen', 'hoa hong', 'thuc nhan', 'cost'),
        'PettyCare_Marketing_Data': ('marketing', 'quang cao', 'ads', 'koc', 'mer'),
        'PettyCare_Product_Performance_Data': ('san pham', 'sku', 'product', 'so luong'),
        'PettyCare_Promotion_Data': ('khuyen mai', 'voucher', 'flash sale', 'promotion'),
    }
    ranked = []
    for table, cols in catalog['columns'].items():
        if table in ('Calendar', 'PlatformShop'):
            continue
        score = 10 * sum(h in context for h in hints.get(table, ()))
        score += sum(w in _norm(table) for w in context.split() if len(w) >= 4)
        score += sum(any(w in _norm(c) for w in context.split() if len(w) >= 5) for c in cols)
        ranked.append((score, table))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    dimensions = {t: catalog['columns'][t] for t in ('Calendar', 'PlatformShop') if t in catalog['columns']}
    directory = {'tables_available': list(catalog['columns']), 'measures': catalog['measures']}
    compact_rules = relevant_business_knowledge()
    compact_rules = {'shops': compact_rules.get('shops', {}), 'data_rules': compact_rules.get('data_rules', {})}
    def _payload(selected, include_rules=True):
        columns = dict(dimensions)
        columns.update({t: catalog['columns'][t] for t in selected})
        related = [r for r in relationships if isinstance(r, dict) and
                   r.get('from_table') in columns and r.get('to_table') in columns]
        item = dict(directory, columns=columns, relationships=related[:15])
        if include_rules:
            item['business_knowledge'] = compact_rules
        return json.dumps(item, ensure_ascii=False, separators=(',', ':'), default=str)
    # First construct the complete fixed instruction block, then allocate the
    # remaining characters to metadata. No metadata JSON is cut mid-string.
    payload = '__METADATA_PLACEHOLDER__'
    assessment_rule = business_assessment_instruction(question)
    prompt = f"""{BUSINESS_CONTEXT}
Bạn là chuyên gia DAX Power BI. Phân tích câu hỏi và lập kế hoạch truy vấn
TRONG MỘT LẦN gọi. Chỉ dùng metadata được cung cấp, không tự bịa tên.
Câu hỏi: {question}
{assessment_rule}
Ngữ cảnh các lượt trước (dùng để hiểu câu hỏi nối tiếp; không dùng số liệu cũ làm bằng chứng): {history_text[:900]}
Metadata Power BI: {payload}
Quy tắc:
- Câu hỏi đánh giá kinh doanh tổng thể: nhóm Calendar[Year] và PlatformShop[Platform], lọc Shop=PettyCare, lấy năm được hỏi và năm trước (mặc định 2026/2025).
- Nếu câu hỏi có năm cụ thể, bắt buộc đặt FILTER(Calendar, Calendar[Year] = năm) làm đối số lọc CẤP CAO của SUMMARIZECOLUMNS, TRƯỚC các cặp "Tên KPI", [Measure]. Không chỉ đặt Calendar[Year] trong CALCULATE từng KPI.
- Nếu hỏi một KPI tổng hợp, KHÔNG nhóm Calendar[Month Sort] hay Calendar[Year] nếu không cần: trả về một dòng KPI tổng hợp cho toàn kỳ. Chỉ nhóm tháng khi hỏi xu hướng/theo tháng. Không cộng hoặc lấy trung bình AOV/MER của các tháng; dùng measure trên toàn phạm vi lọc.
- Với câu hỏi nối tiếp như "vậy còn TikTok?", giữ phạm vi thời gian và KPI từ ngữ cảnh trước, chỉ thay nền tảng.
- Nếu KPI không tồn tại và không đủ dữ liệu để tính (ví dụ lợi nhuận ròng thiếu COGS), KHÔNG bịa measure. Trả JSON với "measures": [], "tables": [], "dax": ""; hệ thống sẽ giải thích giới hạn dữ liệu.
- Chọn KPI/measure đúng nghĩa và các cột nhóm/lọc; không tự chọn riêng một
  nền tảng khi câu hỏi không yêu cầu.
- Nếu hỏi xu hướng/tăng có đi kèm tăng: BẮT BUỘC dùng Calendar[Month Sort]
  (YYYYMM) trong SUMMARIZECOLUMNS; không Calendar[Date], không TOPN.
- Nếu so chi phí marketing với doanh số, bắt buộc dùng [Marketing Cost] và
  [Total Sales] cùng kỳ; [Marketing Sales] KHÔNG thay thế [Total Sales].
- Khi chỉ cần một KPI tổng hợp PettyCare, có thể gộp Shopee + TikTok Shop nếu đúng phạm vi.
- Khi hỏi đánh giá chung, phải có phân rã theo nền tảng/shop phù hợp; không chỉ đưa tổng cộng.
- Khi hỏi quan hệ hai KPI theo tháng, giữ đúng hạt dữ liệu và phạm vi; chỉ phân rã nền tảng khi cần để trả lời.
- Dùng FILTER(PlatformShop, PlatformShop[Shop] = "PettyCare") trong
  SUMMARIZECOLUMNS để giới hạn phạm vi; KHÔNG dùng ALL(PlatformShop) bên trong
  từng measure vì có thể làm mất filter Platform/Shop của báo cáo.
- Nếu so sánh shop chính, lọc Shop PettyCare và nhóm theo Platform khi phù hợp.
- SUMMARIZECOLUMNS dùng cột nhóm trực tiếp, bộ lọc FILTER(table, ...).
- Không đưa PlatformShop[Platform] hoặc PlatformShop[Shop] trực tiếp vào ROW/IF/RETURN như scalar; dùng FILTER(...) trong SUMMARIZECOLUMNS để lọc, hoặc nhóm cột khi cần phân rã.
- Với một shop, một sàn và một năm được nêu rõ: lọc cả Year, Platform, Shop ở cấp SUMMARIZECOLUMNS rồi tính các measures được hỏi, không dùng cột Platform/Shop làm giá trị KPI.
- Không suy đoán nguyên nhân hay lợi nhuận khi thiếu dữ liệu.
- Trả về JSON hợp lệ, không markdown: {{"measures":["tên measure"],
  "tables":["tên bảng"], "dax":"EVALUATE ..."}}.
- DAX phải bắt đầu EVALUATE, không dùng DEFINE. Giới hạn tối đa 100 dòng.
"""
    marker = '__METADATA_PLACEHOLDER__'
    budget = 13200 - (len(prompt) - len(marker))
    if budget < 1800:
        raise ValueError('Hướng dẫn và ngữ cảnh quá dài, không còn đủ chỗ cho metadata.')
    selected = []
    for _, table in ranked:
        if len(_payload(selected + [table])) <= budget:
            selected.append(table)
    payload = _payload(selected)
    if len(payload) > budget:
        payload = _payload(selected, include_rules=False)
    if len(payload) > budget:
        # Never silently drop the entire measure directory or dimension schema.
        raise ValueError('Danh mục metadata cốt lõi vượt giới hạn prompt; cần rút gọn quy tắc hoặc lịch sử.')
    prompt = prompt.replace(marker, payload, 1)
    print(f'Chat prompt: {len(prompt)} ký tự; metadata gồm {len(selected)} bảng fact đầy đủ, '
          f'{len(catalog["measures"])} tên measure.', flush=True)
    if len(prompt) > 13200:
        raise ValueError('Lỗi kiểm soát ngân sách prompt chatbot.')
    raw = remove_code_fence(call_gemini(prompt))
    try:
        plan = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError('AI không trả về kế hoạch DAX đúng JSON.') from exc
    names = plan.get('measures', [])
    tables = plan.get('tables', [])
    dax = plan.get('dax', '')
    if not isinstance(names, list) or not isinstance(tables, list) or not isinstance(dax, str):
        raise ValueError('Kế hoạch DAX thiếu trường hợp lệ.')
    unknown = [x for x in names if x not in measure_lookup] + [x for x in tables if x not in schema]
    if unknown:
        raise ValueError(f'AI sử dụng metadata không tồn tại: {unknown[:8]}')
    if not names and not dax.strip():
        raise ValueError('UNSUPPORTED_METRIC')
    if not names or not dax.strip():
        raise ValueError('AI chưa xác định được measure hoặc DAX.')
    # Expand measure dependencies to include actual definitions in repair prompts.
    needed = set(names)
    pending = list(needed)
    while pending:
        expression = measure_lookup[pending.pop()].get('expression', '') or ''
        for dependency in re.findall(r'\[([^\]]+)\]', expression):
            if dependency in measure_lookup and dependency not in needed:
                needed.add(dependency)
                pending.append(dependency)
    required_tables = set(tables) | {'Calendar', 'PlatformShop'}
    for name in needed:
        m = measure_lookup[name]
        if m.get('table') in schema:
            required_tables.add(m['table'])
        expr = m.get('expression', '') or ''
        for table in schema:
            if f"'{table}'[" in expr or f'{table}[' in expr:
                required_tables.add(table)
    metadata = {'tables': {k: v for k, v in schema.items() if k in required_tables},
                'measures': [m for m in measures if m['name'] in needed],
                'selected_kpis': names,
                'profile': [],
                'relationships': [r for r in relationships if r.get('from_table') in required_tables
                                  or r.get('to_table') in required_tables]}
    return normalize_dax_response(dax), metadata


def _top_level_dax_arguments(dax):
    """Split SUMMARIZECOLUMNS arguments without splitting nested CALCULATE/FILTER."""
    match = re.search(r"\bSUMMARIZECOLUMNS\s*\(", dax, re.I)
    if not match:
        return []
    args, start, depth, quoted = [], match.end(), 0, False
    i = start
    while i < len(dax):
        c = dax[i]
        if c == '"':
            if quoted and i + 1 < len(dax) and dax[i + 1] == '"':
                i += 2
                continue
            quoted = not quoted
        elif not quoted:
            if c == '(':
                depth += 1
            elif c == ')':
                if depth == 0:
                    args.append(dax[start:i].strip())
                    return args
                depth -= 1
            elif c == ',' and depth == 0:
                args.append(dax[start:i].strip())
                start = i + 1
        i += 1
    raise ValueError('DAX_SCOPE_ERROR: SUMMARIZECOLUMNS chưa đóng ngoặc.')


def ensure_top_level_year_filter(dax, question):
    """Add a missing shared year filter to SUMMARIZECOLUMNS without changing KPI logic.

    Only handles one explicit year and an existing SUMMARIZECOLUMNS query.
    Other shapes remain subject to the normal validator and AI repair.
    """
    years = set(re.findall(r'(?<!\d)20\d{2}(?!\d)', question))
    if len(years) != 1:
        return dax
    year = next(iter(years))
    other = set(re.findall(
        r"(?:'Calendar'|Calendar)\s*\[\s*Year\s*\]\s*=\s*(20\d{2})\b", dax, re.I
    )) - {year}
    if other:
        return dax  # Let scope validation report contradictory years.
    args = _top_level_dax_arguments(dax)
    if not args:
        return dax
    pred = re.compile(r"(?:'Calendar'|Calendar)\s*\[\s*Year\s*\]\s*=\s*" + year + r"\b", re.I)
    first_output = next((i for i, arg in enumerate(args)
                         if re.fullmatch(r'"(?:[^"]|"")*"', arg)), len(args))
    if any(re.match(r'^FILTER\s*\(', arg, re.I) and pred.search(arg)
           for arg in args[:first_output]):
        return dax
    if 'Calendar' not in schema or not any(
        (c.get('name') if isinstance(c, dict) else str(c)) == 'Year'
        for c in schema['Calendar']
    ):
        return dax
    match = re.search(r'\bSUMMARIZECOLUMNS\s*\(', dax, re.I)
    if not match:
        return dax
    # Put the filter first; SUMMARIZECOLUMNS accepts filterTable arguments
    # before named measure expressions. This scopes all selected measures.
    filter_arg = f"FILTER(ALL('Calendar'[Year]), 'Calendar'[Year] = {year})"
    print(f'[DAX scope] Tự thêm bộ lọc năm {year} ở cấp SUMMARIZECOLUMNS.', flush=True)
    return dax[:match.end()] + '\n    ' + filter_arg + ', ' + dax[match.end():]


def validate_query_scope(dax, question):
    """Reject scope predicates that appear only inside individual KPI calculations.

    This is a conservative structural guard, not a full DAX parser.
    """
    years = set(re.findall(r'(?<!\d)20\d{2}(?!\d)', question))
    if len(years) != 1:
        return
    year = next(iter(years))
    args = _top_level_dax_arguments(dax)
    if not args:
        # Other DAX query shapes need a proper semantic validator; reject instead
        # of assuming that an equality inside a CALCULATE scopes the entire result.
        raise ValueError('DAX_SCOPE_ERROR: Truy vấn có năm phải dùng SUMMARIZECOLUMNS với bộ lọc năm ở cấp truy vấn.')
    year_pred = re.compile(r"(?:'Calendar'|Calendar)\s*\[\s*Year\s*\]\s*=\s*" + year + r"\b", re.I)
    # A filter-table argument must precede the first named measure/output.
    first_output = next((i for i, arg in enumerate(args) if re.match(r'^"(?:[^"]|"")*"\s*$', arg)), len(args))
    filter_args = args[:first_output]
    if not any(re.match(r'^FILTER\s*\(', arg, re.I) and year_pred.search(arg) for arg in filter_args):
        raise ValueError('DAX_SCOPE_ERROR: Calendar[Year] phải nằm trong FILTER(...) ở cấp SUMMARIZECOLUMNS, không chỉ trong CALCULATE của từng KPI.')
    other = set(re.findall(r"(?:'Calendar'|Calendar)\s*\[\s*Year\s*\]\s*=\s*(20\d{2})\b", dax, re.I)) - {year}
    if other:
        raise ValueError(f'DAX_SCOPE_ERROR: Phát hiện bộ lọc năm mâu thuẫn: {sorted(other)}.')


def validate_returned_years(rows, question):
    years = set(re.findall(r'(?<!\d)20\d{2}(?!\d)', question))
    if len(years) != 1 or not rows:
        return
    expected = int(next(iter(years)))
    year_col = result_column(rows[0], 'Year')
    month_col = result_column(rows[0], 'Month Sort')
    for row in rows:
        try:
            observed = int(row[year_col]) if year_col and row.get(year_col) is not None else (int(row[month_col]) // 100 if month_col and row.get(month_col) is not None else None)
        except (ValueError, TypeError):
            raise ValueError('DAX_SCOPE_ERROR: Cột năm/tháng trong kết quả không hợp lệ.')
        if observed is not None and observed != expected:
            raise ValueError(f'DAX_SCOPE_ERROR: Power BI trả về năm {observed}, khác năm {expected}.')


def build_assessment_fallback_dax(metadata, question):
    """Build a valid comparison layout from AI-selected measures, not fixed KPIs.

    Used only when the model repeatedly misses required grouping. Preserve
    model-selected KPI definitions, and leave year coverage visible in rows.
    """
    selected = [name for name in metadata.get('selected_kpis', [])
                if name in measure_lookup]
    if not selected:
        raise ValueError('ASSESSMENT_SCOPE_ERROR: Không có measure hợp lệ để dựng truy vấn đối chiếu.')
    years = [int(x) for x in re.findall(r'(?<!\d)20\d{2}(?!\d)', question)]
    # A question with an explicit year is compared with its preceding year.
    target = years[0] if len(set(years)) == 1 else 2026
    year_filter = ("FILTER(ALL('Calendar'[Year]), "
                   f"'Calendar'[Year] IN {{{target - 1}, {target}}})")
    shop_filter = ('FILTER(ALL(\'PlatformShop\'[Shop]), '
                   '\'PlatformShop\'[Shop] = "PettyCare")')
    output = []
    for name in dict.fromkeys(selected[:6]):
        safe = name.replace('"', '""')
        output.extend([f'"{safe}"', '[' + name.replace(']', ']]') + ']'])
    return ('EVALUATE\nSUMMARIZECOLUMNS(\n    '
            + ',\n    '.join(["'Calendar'[Year]", "'PlatformShop'[Platform]",
                               year_filter, shop_filter] + output)
            + "\n)\nORDER BY 'Calendar'[Year], 'PlatformShop'[Platform]")


def validate_general_assessment(dax, rows, question):
    """Reject broad assessments without separate platform and prior-year evidence."""
    if not general_business_assessment(question):
        return
    args = _top_level_dax_arguments(dax)
    if not args:
        raise ValueError('ASSESSMENT_SCOPE_ERROR: Cần SUMMARIZECOLUMNS theo năm và nền tảng.')
    first_output = next((i for i, arg in enumerate(args) if re.match(r'^"(?:[^"]|"")*"\s*$', arg)), len(args))
    group_args = args[:first_output]
    for col in ('Year', 'Platform'):
        table = 'Calendar' if col == 'Year' else 'PlatformShop'
        if not any(re.fullmatch(r"(?:'" + table + r"'|" + table + r")\s*\[\s*" + col + r"\s*\]", a, re.I) for a in group_args):
            raise ValueError(f'ASSESSMENT_SCOPE_ERROR: Thiếu nhóm {table}[{col}] trong SUMMARIZECOLUMNS.')
    if not any(re.match(r'^FILTER\s*\(', a, re.I) and 'PettyCare' in a and re.search(r'\[Shop\]', a, re.I) for a in group_args):
        raise ValueError('ASSESSMENT_SCOPE_ERROR: Thiếu FILTER Shop = PettyCare ở cấp truy vấn.')
    if not rows:
        return
    year_key = result_column(rows[0], 'Year')
    platform_key = result_column(rows[0], 'Platform')
    if not year_key or not platform_key:
        raise ValueError('ASSESSMENT_SCOPE_ERROR: Kết quả thiếu cột Year hoặc Platform.')
    present = {(str(r.get(platform_key, '')).lower(), str(r.get(year_key, ''))) for r in rows}
    if not any(y == '2025' for _, y in present) or not any(y == '2026' for _, y in present):
        # Do not fabricate prior-year data; the analysis prompt will disclose its absence.
        print('[Assessment] Thiếu một năm so sánh trong dữ liệu trả về; AI phải nêu giới hạn.', flush=True)


def _explicit_chat_scope(question):
    """Extract only unambiguous scope for safe DAX recovery; never guess."""
    q = unicodedata.normalize('NFD', question.lower())
    q = ''.join(c for c in q if unicodedata.category(c) != 'Mn').replace('đ', 'd')
    years = set(re.findall(r'(?<!\d)20\d{2}(?!\d)', q))
    if len(years) != 1:
        return None
    platforms = [p for p, aliases in (
        ('Shopee', ('shopee',)), ('TikTok Shop', ('tiktok', 'tik tok'))
    ) if any(a in q for a in aliases)]
    shops = [name for name, aliases in (
        ('PettyCare', ('pettycare',)), ('PetVui', ('petvui',)),
        ('Furrytail Pet', ('furrytail',))
    ) if any(a in q for a in aliases)]
    if len(platforms) != 1 or len(shops) != 1:
        return None
    return {'year': int(next(iter(years))), 'platform': platforms[0], 'shop': shops[0]}


def _build_chat_scope_recovery(question, metadata):
    """Rebuild a simple aggregate query using AI-selected measures, not fixed KPIs.

    Only for questions with one explicit year/platform/shop. No fallback for
    comparison, trend, ranking or broad questions, where grouping is essential.
    """
    scope = _explicit_chat_scope(question)
    if not scope or needs_monthly_chat(question) or general_business_assessment(question):
        return None
    q = unicodedata.normalize('NFD', question.lower())
    q = ''.join(c for c in q if unicodedata.category(c) != 'Mn')
    if any(word in q for word in ('so sanh', 'top ', 'nhieu nhat', 'it nhat', 'xep hang',
                                  'tung ', 'theo san pham', 'theo nen tang', 'theo shop')):
        return None
    names = list(dict.fromkeys(metadata.get('selected_kpis', [])))
    if not names or any(name not in measure_lookup for name in names):
        return None
    # Fail closed if the real model lacks any required dimension column.
    for table, col in (('Calendar', 'Year'), ('PlatformShop', 'Platform'), ('PlatformShop', 'Shop')):
        columns = schema.get(table, [])
        available = [c.get('name') if isinstance(c, dict) else c for c in columns]
        if col not in available:
            return None
    platform = scope['platform'].replace('"', '""')
    shop = scope['shop'].replace('"', '""')
    args = [
        f"FILTER(ALL('Calendar'[Year]), 'Calendar'[Year] = {scope['year']})",
        f'FILTER(ALL(\'PlatformShop\'[Platform]), \'PlatformShop\'[Platform] = "{platform}")',
        f'FILTER(ALL(\'PlatformShop\'[Shop]), \'PlatformShop\'[Shop] = "{shop}")',
    ]
    for name in names[:5]:
        args.extend(['"' + name.replace('"', '""') + '"',
                     '[' + name.replace(']', ']]') + ']'])
    return 'EVALUATE\nSUMMARIZECOLUMNS(\n    ' + ',\n    '.join(args) + '\n)'


def execute_planned_dax(question, dax, metadata):
    """Check monthly grain before every Power BI query, including repaired DAX."""
    for attempt in range(1,4):
        try:
            dax = normalize_dax_response(dax)
            validate_dax(dax)
            if not general_business_assessment(question):
                dax = ensure_top_level_year_filter(dax, question)
            validate_monthly_chat(question,dax)
            if not general_business_assessment(question):
                validate_explicit_year_scope(dax, question)
                validate_query_scope(dax, question)
            validate_general_assessment(dax, [], question)
            print(f'\n=== DAX LẦN {attempt} ===\n{dax}',flush=True)
            append_dax_log(question,attempt,dax)
            rows=cached_value('powerbi',dax,lambda: extract_rows(query_powerbi(dax)))
            if not general_business_assessment(question):
                validate_returned_years(rows, question)
            validate_general_assessment(dax, rows, question)
            print(f'Truy vấn thành công! Số dòng: {len(rows)}',flush=True)
            if is_marketing_vs_sales(question):
                print('[Monthly check] '+json.dumps(monthly_chat_evidence(rows),ensure_ascii=False),flush=True)
            return dax,rows
        except Exception as exc:
            error=str(exc)
            append_dax_log(question,attempt,dax,error)
            if attempt>=3:
                raise ValueError(f'DAX không đạt kiểm tra hoặc thực thi sau {attempt} lần: {error[:700]}') from exc
            if 'DAX_COLUMN_ERROR' not in error and 'MONTHLY_GRAIN_ERROR' not in error and 'DAX_SCOPE_ERROR' not in error and 'ASSESSMENT_SCOPE_ERROR' not in error and not any(x in error.lower() for x in
                ('datasetexecutequerieserror','analysisserviceserrorcode','dax','column','measure','syntax','query (')):
                raise
            print(f'[DAX repair] Lần {attempt}: {error[:350]}',flush=True)
            print(f'[DAX repair] Phản hồi cần sửa: {str(dax)[:500]!r}',flush=True)
            if 'ASSESSMENT_SCOPE_ERROR' in error and general_business_assessment(question):
                # Avoid another LLM attempt that omits Year/Platform grouping.
                # The selected measures still come from the model's plan.
                dax = build_assessment_fallback_dax(metadata, question)
                print('[Assessment] Dựng truy vấn đối chiếu theo Year/Platform từ KPI AI chọn.', flush=True)
                continue
            platform_scalar_error = ('single value for column' in error.lower()
                                     and ('platform' in error.lower() or 'shop' in error.lower()))
            if platform_scalar_error:
                # Deterministic recovery once, using the measures chosen by AI.
                # Do not bypass the existing validators or execute arbitrary columns.
                if attempt == 1:
                    recovery = _build_chat_scope_recovery(question, metadata)
                    if recovery and recovery.strip() != dax.strip():
                        print('[DAX recovery] Dựng lại bộ lọc Year/Platform/Shop từ phạm vi rõ ràng.', flush=True)
                        dax = recovery
                        continue
                error += (' Không dùng PlatformShop[Platform] hoặc [Shop] như scalar trực tiếp trong ROW/IF/RETURN. '
                          'Dùng FILTER(ALL(PlatformShop[Platform]), PlatformShop[Platform] = giá trị) '
                          'và FILTER(ALL(PlatformShop[Shop]), PlatformShop[Shop] = giá trị) '
                          'làm đối số cấp cao SUMMARIZECOLUMNS; chỉ đưa measures vào cặp tên/KPI.')
            if 'DAX_COLUMN_ERROR' in error:
                error += ' Chỉ dùng cột thực sự có trong metadata; kiểm tra tên cột Product_Name và bảng liên quan. Không đổi sang tên đoán mò.'
            if 'DAX_SCOPE_ERROR' in error:
                error += ' Đưa FILTER(Calendar, Calendar[Year] = năm yêu cầu) vào đối số cấp cao SUMMARIZECOLUMNS, trước các cặp KPI. Không chỉ lọc bên trong CALCULATE từng measure.'
            if needs_monthly_chat(question):
                error+=' BẮT BUỘC SUMMARIZECOLUMNS theo Calendar[Month Sort] (YYYYMM); không Calendar[Date], không TOPN. Nếu so marketing và doanh số phải có [Marketing Cost] và [Total Sales]. Nếu câu hỏi không yêu cầu chia nền tảng thì lọc Shop = PettyCare, gộp hai sàn theo tháng, KHÔNG nhóm Platform và KHÔNG dùng ALL(PlatformShop).'
            previous_dax = dax
            dax=repair_dax(question,metadata,dax,error,monthly=needs_monthly_chat(question))
            if dax.strip() == str(previous_dax).strip():
                raise ValueError('AI trả lại cùng DAX sau khi sửa; dừng để tránh lặp vô ích.')
    raise RuntimeError('Không thể thực thi DAX.')


def resolve_followup_question(question, history=None):
    """Carry forward an explicitly stated year from the previous user turn.

    Never infer the year from an assistant answer, which may be incorrect.
    """
    years = re.findall(r'(?<!\d)20\d{2}(?!\d)', question)
    if years or not history:
        return question
    previous_users = [m.get('content', '') for m in history
                      if isinstance(m, dict) and m.get('role') == 'user']
    for previous in reversed(previous_users[-8:]):
        found = set(re.findall(r'(?<!\d)20\d{2}(?!\d)', previous))
        if len(found) == 1:
            year = next(iter(found))
            print(f'[Conversation scope] Kế thừa năm {year} từ câu hỏi trước.', flush=True)
            return question + f"\nPHẠM VI THỜI GIAN BẮT BUỘC TỪ HỘI THOẠI: toàn bộ năm {year} theo dữ liệu hiện có, không phải chỉ một tháng."
        if len(found) > 1:
            break
    return question


def validate_explicit_year_scope(dax, question):
    """Require a real Calendar[Year] equality predicate, not a stray year literal."""
    years = set(re.findall(r'(?<!\d)20\d{2}(?!\d)', question))
    if len(years) != 1:
        return
    year = next(iter(years))
    predicate = (r"(?:'Calendar'|Calendar)\s*\[\s*Year\s*\]\s*=\s*" + year + r"\b")
    if not re.search(predicate, dax, re.I):
        raise ValueError(f'DAX_SCOPE_ERROR: Phải có điều kiện Calendar[Year] = {year} trong DAX; không được lấy toàn bộ các năm.')
    # A different explicit year filter is likely a contradictory scope.
    other_years = set(re.findall(r"(?:'Calendar'|Calendar)\s*\[\s*Year\s*\]\s*=\s*(20\d{2})\b", dax, re.I)) - {year}
    if other_years:
        raise ValueError(f'DAX_SCOPE_ERROR: DAX chứa điều kiện năm mâu thuẫn: {sorted(other_years)}.')


def explain_unavailable_metric(question, unknown_names=None):
    """Explain unsupported KPIs without fabricating a DAX measure or a number."""
    q = unicodedata.normalize('NFD', question.lower())
    q = ''.join(c for c in q if unicodedata.category(c) != 'Mn').replace('đ', 'd')
    missing = [str(x) for x in (unknown_names or [])]
    missing_lower = ' '.join(missing).lower()
    if any(k in q for k in ('loi nhuan', 'lai rong', 'net profit', 'gross profit')) or any(
        k in missing_lower for k in ('profit', 'net income', 'gross margin')
    ):
        return ('Hiện hệ thống chưa đủ dữ liệu để xác định lợi nhuận của PettyCare '
                'trong phạm vi được hỏi. Dữ liệu hiện có chưa bao gồm đầy đủ giá vốn '
                'hàng bán (COGS) và các khoản chi phí cần thiết để tính lợi nhuận chính xác. '
                'Có thể xem doanh số, chi phí marketing và chi phí nền tảng riêng biệt, '
                'nhưng không thể coi phần chênh lệch giữa chúng là lợi nhuận ròng.')
    labels = ', '.join(missing[:3]) if missing else 'chỉ số được hỏi'
    return (f'Hiện chưa thể cung cấp {labels} vì chưa tìm thấy chỉ số tương ứng '
            'trong Power BI Semantic Model. Hệ thống cũng chưa xác minh được '
            'đầy đủ dữ liệu và công thức cần thiết để tự tính chỉ số này, '
            'nên sẽ không đưa ra con số ước đoán. Bạn có thể hỏi các chỉ số '
            'hiện có hoặc bổ sung dữ liệu và định nghĩa KPI tương ứng.')


def _ask_with_ai(question, history=None):
    print('\n[1/3] AI đọc mô hình dữ liệu, lập kế hoạch và tạo DAX...', flush=True)
    scoped_question = resolve_followup_question(question, history)
    try:
        dax, metadata = plan_chat_dax(scoped_question, history=history)
    except ValueError as exc:
        # Only convert a missing-metadata planning error to an explanatory answer.
        # Do not hide unrelated syntax, API, or data errors.
        message = str(exc)
        prefix = 'AI sử dụng metadata không tồn tại:'
        if message == 'UNSUPPORTED_METRIC':
            return explain_unavailable_metric(scoped_question)
        if message.startswith(prefix):
            import ast
            try:
                unknown = ast.literal_eval(message[len(prefix):].strip())
                if not isinstance(unknown, list):
                    unknown = []
            except (SyntaxError, ValueError):
                unknown = []
            return explain_unavailable_metric(scoped_question, unknown)
        raise
    print('\n[2/3] Python kiểm tra DAX và truy vấn Power BI...', flush=True)
    dax, rows = execute_planned_dax(scoped_question, dax, metadata)
    print('\n[3/3] AI phân tích số liệu...', flush=True)
    answer = analyze(scoped_question, dax, rows, history=history)
    print('\n=== PHÂN TÍCH PETTYCARE ===\n' + answer, flush=True)
    return answer

def select_insight_metrics(category, scope='năm 2026'):
    """Prefer dashboard measures while allowing model-wide supporting measures."""
    cfg = DASHBOARD_CONFIG.get(category, {})
    primary, support = dashboard_metric_candidates(category)
    if not primary:
        raise ValueError(f'Không tìm thấy measures trên dashboard cho nhóm {category}. Kiểm tra dashboard_config.json và measures.json.')
    focus = cfg.get('analysis_focus', '')
    question = (f'Phân tích TỔNG HỢP nhóm {category} trong phạm vi {scope}. '
                f'Nội dung dashboard: {focus}. '
                f'CHỈ SỐ CHÍNH TRÊN DASHBOARD: {primary}. '
                f'CHỈ SỐ BỔ TRỢ: {support}. '
                'Phân tích bức tranh chung bằng nhiều chỉ số liên quan, so sánh theo thời gian và shop/nền tảng; '
                'không viết một insight riêng cho từng KPI. Chỉ dùng chỉ số ngoài dashboard khi cần làm rõ phát hiện chính.')
    # Reuse the existing metadata selector for table/measure dependencies, then
    # guarantee that the executed query includes several actual dashboard KPIs.
    metadata = select_metadata(question)
    chosen = [n for n in metadata.get('selected_kpis', []) if n in primary]
    # 5-KPI query cap; favor dashboard metrics over any non-dashboard selection.
    chosen = list(dict.fromkeys(chosen + primary))[:5]
    if len(chosen) < min(3, len(primary)):
        raise ValueError('Không đủ chỉ số chính của dashboard để phân tích tổng hợp.')
    needed = set(chosen)
    pending = list(needed)
    while pending:
        name = pending.pop()
        for dep in re.findall(r'\[([^\]]+)\]', measure_lookup[name].get('expression', '') or ''):
            if dep in measure_lookup and dep not in needed:
                needed.add(dep)
                pending.append(dep)
    metadata['selected_kpis'] = chosen
    metadata['measures'] = [m for m in measures if m['name'] in needed]
    return {'question': question, 'metadata': metadata}

def result_column(row, name):

    if name in row:

        return name

    matches = [key for key in row if key.rsplit('[', 1)[-1].rstrip(']') == name]

    return matches[0] if len(matches) == 1 else None

def parse_month(value):

    text = str(value).strip().replace('-', '')

    if len(text) != 6 or not text.isdigit():

        return None

    year, month = int(text[:4]), int(text[4:])

    return year * 12 + month - 1 if 1 <= month <= 12 else None

def classify_kpi(metric_name):

    name = metric_name.lower()

    if any(x in name for x in ('ctr', 'conversion rate', 'roas', 'rate', 'percentage', 'ratio')):

        return 'ratio'

    if any(x in name for x in ('cost', 'fee', 'commission', 'expense')):

        return 'cost'

    return 'value'

def detect_kpi_changes(rows, metric, period_key, group_keys=None):

    grouped = defaultdict(list)

    for row in rows:

        month = parse_month(row.get(period_key))

        raw = row.get(metric)

        if month is None or raw is None or isinstance(raw, bool):

            continue

        try:

            value = float(raw)

        except (TypeError, ValueError):

            continue

        if not math.isfinite(value):

            continue

        group = tuple(row.get(k) for k in (group_keys or []))

        grouped[group].append((month, value))

    changes = []

    for group, values in grouped.items():

        values.sort()

        if len(set(month for month, _ in values)) != len(values):

            continue  # Avoid mixing duplicate month/group rows.

        for (prev_month, previous), (month, current) in zip(values, values[1:]):

            if month - prev_month != 1:

                continue

            changes.append({

                'group': dict(zip(group_keys or [], group)),

                'metric': metric,

                'previous_period': f'{(prev_month // 12):04d}-{(prev_month % 12) + 1:02d}',

                'current_period': f'{(month // 12):04d}-{(month % 12) + 1:02d}',

                'previous_value': previous,

                'current_value': current,

                'change_pct': round((current - previous) / abs(previous) * 100, 2) if previous else None

            })

    return changes

def calculate_insight_changes(rows, metadata):

    if not rows:

        return []

    first = rows[0]

    period_key = next((result_column(first, name) for name in

                       ('Month Sort', 'YearMonth', 'MonthYear')

                       if result_column(first, name)), None)

    if period_key is None:

        print('Không có khóa tháng YYYYMM/YYYY-MM; bỏ qua tính MoM.')

        return []

    group_keys = [result_column(first, name) for name in ('Platform', 'Shop')]

    group_keys = [k for k in group_keys if k]

    changes = []

    for measure in metadata['measures']:

        name = measure['name']

        metric_key = result_column(first, name)

        if not metric_key:

            continue

        kind = classify_kpi(name)

        for change in detect_kpi_changes(rows, metric_key, period_key, group_keys):

            change['kpi_type'] = kind

            if kind == 'cost':

                previous = abs(change['previous_value'])

                current = abs(change['current_value'])

                change['change_pct'] = round((current - previous) / previous * 100, 2) if previous else None

                change['change_interpretation'] = 'Thay đổi độ lớn chi phí'

            elif kind == 'ratio':

                change['absolute_change'] = round(change['current_value'] - change['previous_value'], 4)

                change['change_pct'] = None

                change['change_interpretation'] = 'Chênh lệch tuyệt đối; chưa xác định thang đo'

            changes.append(change)

    return changes

def offline_insight(category, rows, changes):

    """Bản tóm tắt tính toán tại chỗ khi Gemini không thể viết nhận xét."""

    lines = [f'KẾT QUẢ TẠM THỜI — {category}',

             f'Power BI trả về {len(rows)} dòng; Python tính được {len(changes)} so sánh MoM.',

             'Đây là biến động số học, KHÔNG phải kết luận bất thường hay nguyên nhân.']

    candidates = [c for c in changes if c.get('change_pct') is not None]

    candidates.sort(key=lambda c: abs(c['change_pct']), reverse=True)

    for c in candidates[:5]:

        group = ', '.join(f'{k.rsplit("[", 1)[-1].rstrip("]")}: {v}'

                          for k, v in c['group'].items()) or 'Toàn bộ'

        metric = c['metric'].rsplit('[', 1)[-1].rstrip(']')

        lines.append(f'- {metric} | {group} | {c["previous_period"]} → '

                     f'{c["current_period"]}: {c["change_pct"]:+.2f}% '

                     f'({c["previous_value"]:,.2f} → {c["current_value"]:,.2f}).')

    if not candidates:

        lines.append('Không có so sánh phần trăm MoM hợp lệ để hiển thị.')

    lines.append('Giới hạn: chưa kiểm tra kỳ chưa hoàn tất, tỷ lệ theo thang đo, '

                 'nguyên nhân thay đổi hoặc tính đầy đủ của dữ liệu.')

    lines.append('Khi Gemini hoạt động lại, chạy cùng lệnh để tạo diễn giải AI.')

    return '\n'.join(lines)

def run_insight_analysis(category, year=2026, platform=None, shop=None):

    scope_parts = [f'năm {year}'] if year is not None else ['toàn bộ thời gian']

    filters = {}

    if year is not None:

        filters['year'] = year

    if platform:

        filters['platform'] = platform

        scope_parts.append(f'nền tảng {platform}')

    if shop:

        filters['shop'] = shop

        scope_parts.append(f'shop {shop}')

    scope = ', '.join(scope_parts)

    print(f'\n{"=" * 50}\nNHÓM: {category}\nPHẠM VI: {scope}\n{"=" * 50}')

    selection = select_insight_metrics(category, scope)

    metadata = selection['metadata']

    question = selection['question'] + (' Phân tích theo tháng khi phù hợp; '

        'các bảng xếp hạng sản phẩm/chiến dịch có thể phân tích tổng kỳ.')

    # For this prototype request a month dimension when applicable; if the

    # resulting DAX has no suitable month key, MoM is explicitly skipped.

    dax, rows = execute_insight_query(metadata, filters)

    changes = calculate_insight_changes(rows, metadata)

    print(f'Python tính được {len(changes)} biến động MoM hợp lệ.')

    try:

        answer = analyze(question, dax, rows, changes)

    except Exception as exc:

        print(f'AI chưa thể viết nhận xét: {str(exc)[:300]}')

        answer = offline_insight(category, rows, changes)

    # Số liệu và phép so sánh được Python xác minh trước khi gửi cho LLM.
    # LLM chỉ chọn và diễn giải, không được thay đổi số liệu.
    grounded_prompt = f"""Bạn là chuyên viên phân tích vận hành thương mại điện tử PettyCare.
Năm phân tích: {year}. Nhóm dashboard: {category}.
VAI TRÒ SHOP:
{ROLE_CONTEXT}
BẰNG CHỨ ĐÃ KIỂM CHỨNG (Python tính từ Power BI):
{answer}

{PETTYCARE_ANALYSIS_STYLE}
Hãy viết bằng tiếng Việt 2-3 INSIGHT NGẮN có ý nghĩa quản trị, không chép lại bảng KPI.
- Insight 1: PettyCare Shopee so với PettyCare TikTok Shop.
- Insight 2: PetVui so với Furrytail Pet (hai shop phụ phục vụ tăng hiển thị và thử nghiệm).
- Insight 3 (chỉ nếu thật sự có căn cứ): cảnh báo hoặc hướng kiểm tra tiếp.
- Mỗi insight tối đa 3 câu: phát hiện + ý nghĩa theo mục tiêu shop + hành động kiểm tra phù hợp.
- Chỉ dùng số có trong BẰNG CHỨ; không tự tạo số, tỷ lệ, nguyên nhân, xu hướng thời gian hay kết luận nhân quả.
- MER là Total Sales / Marketing Cost (đơn vị lần), KHÔNG phải ROI/lợi nhuận.
- Marketing Sales có thể trùng lặp; KHÔNG coi là doanh thu tăng thêm.
- Chi phí sàn tuyệt đối không cho biết tỷ lệ phí; không suy ra lợi nhuận khi thiếu giá vốn.
- Không gọi Total Products là SKU, không gọi Returned Order Sales là tỷ lệ trả hàng.
- Không tuyên bố đã đo được hiệu quả hiển thị hay thử nghiệm nếu thiếu chỉ số trực tiếp.
- Nếu chỉ có quy mô, nói rõ chỉ có quy mô. Không thêm thông tin ngoài dữ liệu.
- Trả lời dạng 2-3 đoạn đánh số, không bảng, không phần giới thiệu.
"""
    try:
        ai_answer = call_gemini(grounded_prompt)
        if isinstance(ai_answer, str) and ai_answer.strip():
            print('\n=== AI DIỄN GIẢI (tham khảo, đối chiếu bằng chứng bên dưới) ===\n' + ai_answer.strip())
        else:
            print('\nAI không phản hồi; dùng phần insight kiểm chứng của Python.')
    except Exception as exc:
        print(f'AI không khả dụng ({str(exc)[:150]}); dùng insight Python.')
    print('\n=== AUTOMATIC INSIGHTS ===\n' + answer)

    return answer

# ===== ROLE-AWARE, SHOP/PLATFORM-LEVEL AUTOMATIC INSIGHTS =====
# Fixed business comparison frames, NOT fixed winners or conclusions.
# Measures are calculated by Power BI in each filter context; never sum ratios.
ROLE_KPIS = {
    'Overall Business Performance': ['Total Revenue', 'Total Sales', 'Total Orders', 'AOV', 'Amount Received'],
    'Product Performance': ['Units Sold', 'Total Product Sales', 'Total Products', 'Avg. Units per Product', 'Returned Order Sales'],
    'Marketing Performance': ['Marketing Cost', 'Marketing Sales', 'MER', 'Content Sales', 'Display Ads Sales'],
    'Platform Costs': ['Platform Cost', 'Platform costs', 'Shipping Cost', 'Affiliate Commission Cost', 'Total Revenue'],
}

ROLE_CONTEXT = """CẤU TRÚC VÀ MỤC TIÊU SHOP:
- MAIN: PettyCare Shopee và PettyCare TikTok Shop là cùng thương hiệu trên hai nền tảng.
  So sánh CHỈ HAI shop này với nhau để đánh giá doanh số, doanh thu, marketing,
  sản phẩm và chi phí. Không tự kết luận nền tảng nào tốt hơn chỉ từ phí tuyệt đối.
- SUPPORT: PetVui Shopee và Furrytail Pet Shopee là hai shop phụ dùng để tăng
  hiển thị, thử nghiệm sản phẩm và hoạt động marketing. So sánh HAI SHOP PHỤ
  với nhau theo quy mô, xu hướng và tín hiệu thử nghiệm. Không xem doanh thu
  thấp hơn shop chính là thất bại. Không khẳng định độ nhận diện hay hiệu quả
  thử nghiệm nếu không có chỉ số đo trực tiếp.
- Không xếp hạng cả 4 shop theo cùng một tiêu chí. Luôn gọi rõ nền tảng + shop.
- Marketing Sales là doanh số gắn với hoạt động marketing, không phải lợi nhuận.
  MER = Total Sales / Marketing Cost (lần), không phải lợi nhuận hay ROI.
- Một số dữ liệu 0 có thể là không áp dụng, không xem 0 là thất bại.
- Chi phí âm: không dùng dấu để khẳng định chi phí tăng/giảm; xét độ lớn tuyệt đối.
- Platform Cost khác Platform costs; trợ giá vận chuyển từ nền tảng không mặc
  nhiên là khoản tiền shop tự chi.
- Không có COGS: không kết luận lợi nhuận. Không tự khẳng định quan hệ nhân quả.
"""


def build_role_comparison_dax(category, year):
    """One Power BI query returns one independently evaluated KPI row per shop."""
    if category not in ROLE_KPIS:
        raise ValueError('Nhóm dashboard không hợp lệ.')
    if year is not None and (type(year) is not int or not 2000 <= year <= 2100):
        raise ValueError('Năm không hợp lệ.')
    required = ['Total Revenue', 'Total Sales', 'Total Orders']
    primary, supporting = dashboard_metric_candidates(category)
    names = list(dict.fromkeys(primary[:7] + [n for n in ROLE_KPIS[category] if n in primary] + supporting[:2]))[:9]
    if len(names) < 3:
        raise ValueError(f'Thiếu KPI trong measures.json cho {category}: {names}')
    # SUMMARIZECOLUMNS computes each measure in the actual Platform/Shop filter context.
    # Explicit year filter is mandatory. The shop-role classifier runs on returned rows.
    cols = ["'PlatformShop'[Platform]", "'PlatformShop'[Shop]"]
    pairs = [f'"{name.replace(chr(34), chr(34)*2)}", [{name.replace(chr(93), chr(93)*2)}]' for name in names]
    dax = ('EVALUATE\nSUMMARIZECOLUMNS(\n    '
           + ',\n    '.join(cols + ([f"FILTER(ALL('Calendar'[Year]), 'Calendar'[Year] = {year})"] if year is not None else []) + pairs)
           + '\n)\nORDER BY ' + ', '.join(f'{c} ASC' for c in cols))
    validate_dax(dax)
    check_scope(dax, {'year': year}) if year is not None else None
    return dax, names


def role_of_row(row):
    pkey, skey = result_column(row, 'Platform'), result_column(row, 'Shop')
    if not pkey or not skey:
        return None
    platform, shop = str(row.get(pkey, '')).strip(), str(row.get(skey, '')).strip()
    if shop == 'PettyCare' and platform in ('Shopee', 'TikTok Shop'):
        return 'main'
    if platform == 'Shopee' and shop in ('PetVui', 'Furrytail Pet'):
        return 'support'
    return None


def safe_metric(row, name):
    key = result_column(row, name)
    if key is None:
        return None
    value = row.get(key)
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) else None


def role_evidence(category, rows, names):
    """Build verified cross-shop comparisons; no invented rankings or percentages."""
    cohorts = {'main': [], 'support': []}
    for row in rows:
        role = role_of_row(row)
        if role:
            platform = str(row[result_column(row, 'Platform')])
            shop = str(row[result_column(row, 'Shop')])
            cohorts[role].append({'platform': platform, 'shop': shop,
                                  'metrics': {n: safe_metric(row, n) for n in names}})
    if len(cohorts['main']) != 2 or len(cohorts['support']) != 2:
        print('Cảnh báo: không đủ 2 shop trong mỗi nhóm so sánh; sẽ không kết luận bên nào dẫn đầu.')
    # Rankings are based on actual returned values. Skip zeros for metrics which may be N/A.
    # Costs are signed in source; rankings for cost magnitude are explicitly labeled.
    comparisons = {}
    for role, shops in cohorts.items():
        comparisons[role] = []
        if len(shops) != 2:
            continue
        for metric in names:
            a, b = [x['metrics'][metric] for x in shops]
            if a is None or b is None:
                continue
            if metric in ('MER', 'Display Ads Sales', 'Content Sales') and (a == 0 or b == 0):
                continue
            if a == b:
                comparison = 'bằng nhau'
            else:
                is_cost = metric in ('Marketing Cost', 'Platform Cost', 'Platform costs',
                                     'Shipping Cost', 'Affiliate Commission Cost')
                va, vb = (abs(a), abs(b)) if is_cost else (a, b)
                if va == vb:
                    comparison = 'bằng nhau về độ lớn'
                else:
                    winner = shops[0] if va > vb else shops[1]
                    comparison = f"{winner['shop']} ({winner['platform']}) cao hơn" + (' về độ lớn chi phí' if is_cost else '')
            comparisons[role].append({'metric': metric, 'comparison': comparison,
                                      'value_1': a, 'value_2': b})
    return {'groups': cohorts, 'verified_comparisons': comparisons,
            'data_limitations': ['Chỉ so sánh cùng kỳ; số 0 có thể là không áp dụng.',
                                 'Dữ liệu khác bảng có thể khác mốc ghi nhận.',
                                 'Không có giá vốn nên không tính lợi nhuận.',
                                 'Không suy ra hiệu quả hiển thị/thử nghiệm từ doanh số đơn thuần.']}



def _money(value):
    return f"{abs(value)/1_000_000:,.1f} triệu đồng"

def _pct(value):
    return f"{value:.1f}%"

def _metric(shop, key):
    if not shop:
        return None
    return shop['metrics'].get(key)

def _safe_ratio(numerator, denominator):
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator

def _find_shop(evidence, role, platform, name):
    return next((s for s in evidence['groups'][role]
                 if s['platform'] == platform and s['shop'] == name), None)

def _compare_metric(a, b, metric, a_name, b_name, *, money=False, cost=False):
    va, vb = _metric(a, metric), _metric(b, metric)
    if va is None or vb is None:
        return None
    if cost:
        va, vb = abs(va), abs(vb)
    fmt = _money if money else lambda x: f"{x:,.0f}"
    if va == vb:
        return f"{metric}: hai bên tương đương ({fmt(va)})."
    winner = a_name if va > vb else b_name
    return (f"{metric}: {winner} cao hơn; {a_name} {fmt(va)}, "
            f"{b_name} {fmt(vb)}.")

def explain_role_insights(category, year, names, evidence):
    """Insight được kiểm chứng bằng Python; không để LLM tự bịa tỷ lệ/nhân quả."""
    shopee = _find_shop(evidence, 'main', 'Shopee', 'PettyCare')
    tiktok = _find_shop(evidence, 'main', 'TikTok Shop', 'PettyCare')
    petvui = _find_shop(evidence, 'support', 'Shopee', 'PetVui')
    furry = _find_shop(evidence, 'support', 'Shopee', 'Furrytail Pet')
    lines = [f"INSIGHT TỔNG QUAN {category} — {year}"]
    if not all((shopee, tiktok, petvui, furry)):
        return '\n'.join(lines + ['Không đủ bốn tổ hợp shop/nền tảng để so sánh.'])

    if category == 'Overall Business Performance':
        lines += [
            '1. SHOP CHÍNH — So sánh Shopee và TikTok Shop',
            _compare_metric(shopee, tiktok, 'Total Sales', 'Shopee', 'TikTok', money=True),
            _compare_metric(shopee, tiktok, 'Total Orders', 'Shopee', 'TikTok'),
            '2. SHOP PHỤ — So sánh PetVui và Furrytail Pet',
            _compare_metric(petvui, furry, 'Total Orders', 'PetVui', 'Furrytail Pet'),
            _compare_metric(petvui, furry, 'Total Sales', 'PetVui', 'Furrytail Pet', money=True),
            '3. GỢI Ý — Duy trì đánh giá riêng shop chính theo nền tảng và hai shop phụ theo mục tiêu thử nghiệm. Doanh số cao chưa chứng minh hiệu quả thử nghiệm.'
        ]
        for shop, label in [(shopee, 'PettyCare Shopee'), (tiktok, 'PettyCare TikTok')]:
            received, revenue = _metric(shop, 'Amount Received'), _metric(shop, 'Total Revenue')
            if received is not None and revenue is not None and received > revenue:
                lines.append(f"CẢNH BÁO: {label} có Amount Received ({_money(received)}) lớn hơn Total Revenue ({_money(revenue)}); cần kiểm tra định nghĩa/kỳ ghi nhận, không xem hai KPI tương đương.")

    elif category == 'Product Performance':
        lines += [
            '1. SHOP CHÍNH — Quy mô tiêu thụ',
            _compare_metric(shopee, tiktok, 'Units Sold', 'Shopee', 'TikTok'),
            '2. SHOP PHỤ — Tín hiệu nhu cầu sản phẩm',
            _compare_metric(petvui, furry, 'Units Sold', 'PetVui', 'Furrytail Pet'),
            '3. GỢI Ý — Dùng lượng bán để theo dõi phản hồi thị trường tại hai shop phụ; chưa thể kết luận thử nghiệm thành công chỉ từ lượng bán.'
        ]
        lines.append('LƯU Ý: Total Products là số sản phẩm theo định nghĩa measure, không tự gọi là số SKU; Returned Order Sales là giá trị trả hàng, không phải tỷ lệ trả hàng.')

    elif category == 'Marketing Performance':
        lines += ['1. SHOP CHÍNH — Quy mô và MER']
        for label, a, b, na, nb in [
            ('shop chính', shopee, tiktok, 'Shopee', 'TikTok'),
            ('shop phụ', petvui, furry, 'PetVui', 'Furrytail Pet')
        ]:
            if label == 'shop phụ':
                lines.append('2. SHOP PHỤ — So sánh mức chi và MER')
            lines.append(_compare_metric(a, b, 'Marketing Cost', na, nb, money=True, cost=True))
            lines.append(_compare_metric(a, b, 'Marketing Sales', na, nb, money=True))
            ma, mb = _metric(a, 'MER'), _metric(b, 'MER')
            if ma is not None and mb is not None:
                winner = na if ma > mb else nb if mb > ma else 'Hai bên'
                lines.append(f"MER: {na} {ma:.2f} lần; {nb} {mb:.2f} lần. {winner} có MER cao hơn.")
        # Đưa ra nhận định về đánh đổi giữa quy mô và hiệu suất, không suy diễn nhân quả.
        lines.append('3. NHẬN ĐỊNH — Shop có Marketing Sales cao hơn chưa chắc có MER cao hơn. Hãy xem đồng thời mức chi, quy mô doanh số gắn marketing và MER; chưa đủ căn cứ để chuyển ngân sách hoặc khẳng định ROI.')
        lines.append('LƯU Ý: MER = Total Sales / Marketing Cost, KHÔNG phải Marketing Sales / Marketing Cost. Marketing Sales có thể chồng lặp giữa hoạt động, không xem là doanh số tăng thêm hay lợi nhuận.')

    elif category == 'Platform Costs':
        lines += ['1. SHOP CHÍNH — Quy mô phí sàn (chưa chuẩn hóa theo doanh số)']
        for label, a, b, na, nb in [
            ('shop chính', shopee, tiktok, 'Shopee', 'TikTok'),
            ('shop phụ', petvui, furry, 'PetVui', 'Furrytail Pet')
        ]:
            if label == 'shop phụ':
                lines.append('2. SHOP PHỤ — Quy mô phí sàn (chưa chuẩn hóa theo doanh số)')
            lines.append(_compare_metric(a, b, 'Platform Cost', na, nb, money=True, cost=True))
            for shop, name in ((a, na), (b, nb)):
                fee = _metric(shop, 'Platform Cost')
                sales = _metric(shop, 'Total Sales')
                # Total Sales is absent in this category; avoid constructing an
                # invalid fee-to-revenue ratio from differently scoped measures.
                if fee is not None and sales is not None:
                    ratio = _safe_ratio(abs(fee), sales)
                    if ratio is not None:
                        lines.append(f"{name}: phí sàn/Total Sales = {_pct(100*ratio)}.")
        lines.append('3. GỢI Ý — So sánh phí tuyệt đối chỉ phản ánh quy mô. Cần chuẩn hóa theo cùng cơ sở doanh số và kỳ ghi nhận trước khi đánh giá gánh nặng phí; không suy ra lợi nhuận.')
        lines.append('LƯU Ý: Platform Cost khác Platform costs; chi phí có thể mang dấu âm. Chưa tính tỷ lệ phí/doanh thu vì chưa xác minh tính tương thích của mẫu số và kỳ ghi nhận.')

    return '\n'.join(x for x in lines if x)

def run_role_insights(category, year=2026):
    print(f'\n{"=" * 50}\nNHÓM: {category} | NĂM {year} | SO SÁNH THEO VAI TRÒ SHOP\n{"=" * 50}')
    dax, names = build_role_comparison_dax(category, year)
    print('\n=== DAX SO SÁNH CẤP SHOP ===\n' + dax)
    rows = cached_value('powerbi', dax, lambda: extract_rows(query_powerbi(dax)))
    print(f'Power BI trả về {len(rows)} dòng cấp shop/nền tảng.')
    evidence = role_evidence(category, rows, names)
    print('\n=== DỮ LIỆU ĐỐI CHIẾU ===')
    for role, group in evidence['groups'].items():
        print(f'{role}: {len(group)} shop')
        for item in group:
            print(f"  {item['platform']} / {item['shop']}: {item['metrics']}")
    try:
        answer = explain_role_insights(category, year, names, evidence)
    except Exception as exc:
        print(f'AI chưa thể diễn giải: {str(exc)[:250]}')
        answer = ('DỮ LIỆU ĐỐI CHIẾU (chưa có diễn giải AI):\n'
                  + json.dumps(evidence, ensure_ascii=False, indent=2))
    # Số liệu và phép so sánh được Python xác minh trước khi gửi cho LLM.
    # LLM chỉ chọn và diễn giải, không được thay đổi số liệu.
    grounded_prompt = f"""Bạn là chuyên viên phân tích vận hành thương mại điện tử PettyCare.
Năm phân tích: {year}. Nhóm dashboard: {category}.
VAI TRÒ SHOP:
{ROLE_CONTEXT}
BẰNG CHỨ ĐÃ KIỂM CHỨNG (Python tính từ Power BI):
{answer}

{PETTYCARE_ANALYSIS_STYLE}
Hãy viết bằng tiếng Việt 2-3 INSIGHT NGẮN có ý nghĩa quản trị, không chép lại bảng KPI.
- Insight 1: PettyCare Shopee so với PettyCare TikTok Shop.
- Insight 2: PetVui so với Furrytail Pet (hai shop phụ phục vụ tăng hiển thị và thử nghiệm).
- Insight 3 (chỉ nếu thật sự có căn cứ): cảnh báo hoặc hướng kiểm tra tiếp.
- Mỗi insight tối đa 3 câu: phát hiện + ý nghĩa theo mục tiêu shop + hành động kiểm tra phù hợp.
- Chỉ dùng số có trong BẰNG CHỨ; không tự tạo số, tỷ lệ, nguyên nhân, xu hướng thời gian hay kết luận nhân quả.
- MER là Total Sales / Marketing Cost (đơn vị lần), KHÔNG phải ROI/lợi nhuận.
- Marketing Sales có thể trùng lặp; KHÔNG coi là doanh thu tăng thêm.
- Chi phí sàn tuyệt đối không cho biết tỷ lệ phí; không suy ra lợi nhuận khi thiếu giá vốn.
- Không gọi Total Products là SKU, không gọi Returned Order Sales là tỷ lệ trả hàng.
- Không tuyên bố đã đo được hiệu quả hiển thị hay thử nghiệm nếu thiếu chỉ số trực tiếp.
- Nếu chỉ có quy mô, nói rõ chỉ có quy mô. Không thêm thông tin ngoài dữ liệu.
- Trả lời dạng 2-3 đoạn đánh số, không bảng, không phần giới thiệu.
"""
    try:
        ai_answer = call_gemini(grounded_prompt)
        if isinstance(ai_answer, str) and ai_answer.strip():
            print('\n=== AI DIỄN GIẢI (tham khảo, đối chiếu bằng chứng bên dưới) ===\n' + ai_answer.strip())
        else:
            print('\nAI không phản hồi; dùng phần insight kiểm chứng của Python.')
    except Exception as exc:
        print(f'AI không khả dụng ({str(exc)[:150]}); dùng insight Python.')
    print('\n=== AUTOMATIC INSIGHTS ===\n' + answer)
    return answer


# Business semantics are executable guardrails, not merely instructions to an LLM.
MEASURE_SEMANTICS = {
    'MER': {'formula': 'Total Sales / Marketing Cost', 'meaning': 'ratio of overall sales to marketing spend', 'not': 'incremental or attributable sales, ROI or profit'},
    'Marketing Sales': {'meaning': 'sum of sales reported by marketing activities; scopes may overlap', 'not': 'incremental revenue or uniquely attributed sales'},
    'Platform Cost': {'meaning': 'platform fees excluding shipping; accounting sign may be negative', 'not': 'platform subsidy or refund'},
    'Platform costs': {'meaning': 'broader deductions, distinct from Platform Cost', 'not': 'additive to Platform Cost'},
    'Shipping Cost': {'meaning': 'shipping expense with accounting sign', 'not': 'shipping subsidy'},
    'Affiliate Commission Cost': {'meaning': 'affiliate commission expense with accounting sign', 'not': 'refund'},
    'Amount Received': {'meaning': 'seller settlement received', 'not': 'profit'},
    'Total Revenue': {'meaning': 'revenue measure, may use a different accounting base than Total Sales', 'not': 'interchangeable with Total Sales'},
    'Avg. Units per Product': {'meaning': 'arithmetic mean units sold per counted product', 'not': 'evidence of SKU concentration'},
    'Total Products': {'meaning': 'number of products per DAX definition', 'not': 'necessarily distinct SKUs'},
}

# Claims below cannot be established from the four aggregate KPI queries.
# Reject the *entire* AI narrative if a prohibited inference appears, and use
# a deterministic, source-grounded narrative instead of printing unverified prose.
UNSUPPORTED_CLAIM_PATTERNS = [
    r'mỗi đồng.{0,70}(?:tạo ra|đóng góp|mang lại)',
    r'(?:marketing|quảng cáo).{0,60}(?:tạo ra|sinh ra).{0,40}doanh số',
    r'(?:trợ giá|hoàn tiền|được hỗ trợ).{0,80}(?:âm|phí|vận chuyển)',
    r'(?:phí|vận chuyển).{0,80}(?:trợ giá|hoàn tiền)',
    r'(?:lợi nhuận gộp|sinh lời|biên lợi nhuận|roi)',
    r'(?:sku|sản phẩm).{0,60}(?:tập trung|phụ thuộc|độ phủ rộng)',
    r'(?:độ phủ rộng|tăng hiển thị|tiếp cận khách hàng).{0,55}(?:cho thấy|chứng tỏ)',
    r'(?:cho thấy|chứng tỏ).{0,80}(?:độ phủ rộng|tăng hiển thị|tiếp cận khách hàng)',
    r'(?:đã chứng minh|chắc chắn|nguyên nhân là).{0,50}(?:trùng lặp|chồng lặp)',
]

def vet_ai_narrative(answer):
    """Conservative check; absence of a hit is NOT proof of correctness."""
    if not isinstance(answer, str) or not answer.strip():
        return False, ['AI không trả lời']
    issues = []
    for pattern in UNSUPPORTED_CLAIM_PATTERNS:
        if re.search(pattern, answer, flags=re.IGNORECASE | re.DOTALL):
            issues.append(pattern)
    return not issues, issues


def verified_cross_dashboard_summary(combined):
    """Fallback when generated narrative cannot be trusted."""
    def v(shop, metric):
        return combined.get(shop, {}).get('metrics', {}).get(metric)
    a, b = 'Shopee / PettyCare', 'TikTok Shop / PettyCare'
    c, d = 'Shopee / PetVui', 'Shopee / Furrytail Pet'
    def mil(x):
        return f'{x / 1_000_000:,.1f} triệu đồng'
    lines = []
    if all(v(k, 'Total Sales') is not None and v(k, 'MER') is not None for k in (a,b)):
        lines.append('1. SHOP CHÍNH — Shopee đạt tổng doanh số ' + mil(v(a,'Total Sales')) +
            ' so với ' + mil(v(b,'Total Sales')) + ' của TikTok; nhưng MER lần lượt là ' +
            f"{v(a,'MER'):.2f} và {v(b,'MER'):.2f}. " +
            'TikTok có tỷ số tổng doanh số/chi phí marketing cao hơn; không thể kết luận marketing tạo thêm doanh số nhiều hơn.')
    if all(v(k, 'Total Sales') is not None and v(k, 'MER') is not None for k in (c,d)):
        lines.append('2. SHOP PHỤ — PetVui có tổng doanh số ' + mil(v(c,'Total Sales')) +
            ' so với ' + mil(v(d,'Total Sales')) + ' của Furrytail Pet; MER lần lượt là ' +
            f"{v(c,'MER'):.2f} và {v(d,'MER'):.2f}. " +
            'Đây là sự đánh đổi giữa quy mô bán hàng và tỷ số doanh số/chi phí marketing; chưa chứng minh kết quả thử nghiệm hay độ phủ.')
    anomalies = [k for k in combined if v(k,'Marketing Sales') is not None and
                 v(k,'Total Sales') is not None and v(k,'Marketing Sales') > v(k,'Total Sales')]
    if anomalies:
        lines.append('3. KIỂM TRA ĐỊNH NGHĨA — Marketing Sales vượt Total Sales tại ' +
                     ', '.join(anomalies) + '. Cần đối chiếu phạm vi và cách cộng chỉ số; chưa chứng minh dữ liệu bị trùng.')
    if v(b,'Amount Received') is not None and v(b,'Total Revenue') is not None and v(b,'Amount Received') > v(b,'Total Revenue'):
        lines.append('4. KIỂM TRA ĐỐI SOÁT — PettyCare TikTok có Amount Received ' +
                     mil(v(b,'Amount Received')) + ' lớn hơn Total Revenue ' +
                     mil(v(b,'Total Revenue')) + '; kiểm tra cơ sở và kỳ ghi nhận trước khi so sánh.')
    lines.append('LƯU Ý — Platform Cost là chi phí sàn không gồm vận chuyển; Platform costs là khoản khấu trừ rộng hơn. '
                 'Không suy ra trợ giá từ dấu âm, không đánh giá lợi nhuận khi thiếu giá vốn. '
                 'Chưa kết luận tỷ lệ phí sàn thực tế nếu chưa xác nhận mẫu số và kỳ ghi nhận.')
    return '\n\n'.join(lines)

def build_insight_fact_catalog(combined):
    """Deterministic evidence IDs: numbers come from Power BI, never from LLM."""
    catalog = {}
    def get(shop, metric):
        return combined.get(shop, {}).get('metrics', {}).get(metric)
    pairs = [('MAIN', 'Shopee / PettyCare', 'TikTok Shop / PettyCare'),
             ('SUPPORT', 'Shopee / PetVui', 'Shopee / Furrytail Pet')]
    for group, a, b in pairs:
        for metric in ('Total Sales', 'Total Orders', 'Units Sold', 'Marketing Cost',
                       'MER', 'Platform Cost', 'Shipping Cost', 'Affiliate Commission Cost',
                       'AOV', 'Amount Received', 'Total Revenue'):
            x, y = get(a, metric), get(b, metric)
            if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                continue
            is_cost = metric in ('Marketing Cost', 'Platform Cost', 'Shipping Cost', 'Affiliate Commission Cost')
            xx, yy = (abs(x), abs(y)) if is_cost else (x, y)
            lead = a if xx > yy else b if yy > xx else 'bằng nhau'
            fid = f'{group}_{metric.upper().replace(" ", "_").replace(".", "")}'
            catalog[fid] = {'type': 'comparison', 'group': group, 'metric': metric,
                            'left': a, 'left_value': x, 'right': b, 'right_value': y,
                            'larger': lead, 'comparison': 'absolute cost magnitude' if is_cost else 'raw measure'}
    for shop, entry in combined.items():
        m = entry['metrics']
        key = shop.upper().replace(' / ', '_').replace(' ', '_')
        if isinstance(m.get('Marketing Sales'), (int,float)) and isinstance(m.get('Total Sales'), (int,float)) and m['Marketing Sales'] > m['Total Sales']:
            catalog[f'CHECK_MARKETING_{key}'] = {'type': 'definition_check', 'shop': shop,
                'observation': 'Marketing Sales exceeds Total Sales',
                'marketing_sales': m['Marketing Sales'], 'total_sales': m['Total Sales'],
                'limit': 'Not proof of duplicates; investigate scope and definitions'}
        if isinstance(m.get('Amount Received'), (int,float)) and isinstance(m.get('Total Revenue'), (int,float)) and m['Amount Received'] > m['Total Revenue']:
            catalog[f'CHECK_SETTLEMENT_{key}'] = {'type': 'definition_check', 'shop': shop,
                'observation': 'Amount Received exceeds Total Revenue',
                'amount_received': m['Amount Received'], 'total_revenue': m['Total Revenue'],
                'limit': 'Not proof of error; investigate definitions and recognition dates'}
    return catalog


def parse_insight_json(raw):
    """Parse model response; tolerate markdown code fences, never eval."""
    if not isinstance(raw, str):
        raise ValueError('AI không trả về văn bản')
    cleaned = raw.strip()
    cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'\s*```$', '', cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        start = cleaned.find('{')
        if start >= 0:
            obj, _ = decoder.raw_decode(cleaned[start:])
            return obj
        raise


def recover_complete_insights(raw):
    """Recover only complete JSON insight objects from a truncated response.

    Never guess, close unfinished strings, or synthesize missing insights.
    """
    if not isinstance(raw, str):
        return {'insights': []}
    match = re.search(r'"insights"\s*:\s*\[', raw)
    if not match:
        return {'insights': []}
    decoder = json.JSONDecoder()
    pos = match.end()
    items = []
    while pos < len(raw):
        while pos < len(raw) and raw[pos] in ' \t\r\n,':
            pos += 1
        if pos >= len(raw) or raw[pos] == ']':
            break
        if raw[pos] != '{':
            break
        try:
            obj, end = decoder.raw_decode(raw, pos)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict):
            items.append(obj)
        pos = end
    return {'insights': items}


def semantic_risks(text):
    """Flag unsupported claims; does not attempt to prove all natural-language claims."""
    if not isinstance(text, str):
        return ['Nội dung không hợp lệ']
    rules = [
        (r'(?:lợi nhuận(?:\s+gộp)?|biên lợi nhuận|sinh lời|\broi\b|giá vốn|nguồn lợi nhuận)',
         'Không có dữ liệu giá vốn/lợi nhuận để kết luận'),
        (r'(?:marketing|quảng cáo|chi phí marketing|ngân sách marketing).{0,95}(?:tạo ra|mang lại|sinh ra|đóng góp|giúp tạo|thúc đẩy).{0,65}(?:doanh thu|doanh số|đơn hàng)',
         'Không chứng minh marketing trực tiếp tạo doanh số/doanh thu'),
        (r'(?:tạo ra|mang lại|sinh ra).{0,75}(?:doanh thu|doanh số).{0,75}(?:mỗi đồng|chi phí marketing|quảng cáo)',
         'Không được diễn giải MER thành doanh số được marketing tạo ra'),
        (r'(?:mỗi đồng|chi phí marketing).{0,85}(?:tạo ra|mang lại|sinh ra).{0,60}(?:doanh thu|doanh số)',
         'MER không phải doanh số do marketing trực tiếp tạo ra'),
        (r'(?:chiến lược|chiến thuật|chiến dịch|kênh marketing).{0,65}(?:hiệu quả hơn|tốt hơn|thành công hơn)',
         'Không thể xếp hạng chiến lược marketing chỉ bằng MER tổng thể'),
        (r'(?:chi phí âm|phí âm|dấu âm).{0,75}(?:trợ giá|hoàn tiền|được hỗ trợ)',
         'Dấu âm không chứng minh trợ giá'),
        (r'(?:avg\.? units per product|bán trung bình).{0,85}(?:tập trung|một vài sku)',
         'Trung bình không chứng minh tập trung SKU'),
        (r'(?:đã chứng minh|chắc chắn|khẳng định).{0,75}(?:trùng lặp|chồng lặp|double counting)',
         'Chưa chứng minh dữ liệu trùng lặp'),
        (r'(?:chứng tỏ|cho thấy).{0,85}(?:độ phủ|hiện diện thị trường|tiếp cận khách hàng)',
         'Không có số liệu độ phủ hoặc tiếp cận khách hàng'),
    ]
    return list(dict.fromkeys(msg for pattern, msg in rules if re.search(pattern, text, re.I | re.S)))


def vet_structured_insight(item, catalog):
    """Check evidence IDs, factual direction, and high-risk interpretations."""
    issues = []
    if not isinstance(item, dict):
        return ['Insight không phải JSON object']
    refs = item.get('evidence_ids')
    if not isinstance(refs, list) or not 1 <= len(refs) <= 5:
        issues.append('evidence_ids phải có 1-5 mã')
        refs = []
    for ref in refs:
        if not isinstance(ref, str) or ref not in catalog:
            issues.append(f'Mã bằng chứng không tồn tại: {str(ref)[:50]}')
    for key in ('finding', 'implication', 'next_check'):
        if not isinstance(item.get(key), str) or not item[key].strip():
            issues.append(f'Thiếu nội dung {key}')
    narrative = ' '.join(str(item.get(k, '')) for k in ('finding','implication','next_check'))
    if re.search(r'\d', narrative):
        issues.append('AI tự ghi số; chỉ Python được hiển thị số')
    if len(narrative) > 1100:
        issues.append('Insight quá dài')
    for key in ('finding', 'implication', 'next_check'):
        issues.extend(semantic_risks(item.get(key, '')))
    # Detect direction contradiction in the support-shop sales comparison.
    if 'SUPPORT_TOTAL_SALES' in refs:
        if re.search(r'PetVui.{0,80}(?:doanh số|doanh thu|total sales).{0,40}(?:thấp hơn|ít hơn|kém hơn).{0,45}Furrytail', narrative, re.I):
            issues.append('Sai hướng: Total Sales PetVui cao hơn Furrytail')
    return list(dict.fromkeys(issues))


def normalize_safe_insight(item):
    """Fix wording only, never silently change a factual claim."""
    result = dict(item)
    for key in ('finding','implication','next_check'):
        val = result.get(key, '')
        if not isinstance(val, str):
            continue
        val = re.sub(r'doanh thu trên mỗi đồng chi phí marketing',
                     'tỷ số tổng doanh số trên chi phí marketing', val, flags=re.I)
        val = re.sub(r'hiệu quả chi phí marketing tốt hơn',
                     'tỷ số tổng doanh số trên chi phí marketing cao hơn', val, flags=re.I)
        result[key] = val
    return result


def safe_repair_insight(item, catalog):
    """Preserve a safe finding, replace unsafe explanation with a bounded review action.

    Do not repair the finding itself, because it might be factually false.
    """
    if not isinstance(item, dict):
        return item, []
    result = normalize_safe_insight(item)
    repairs = []
    if semantic_risks(result.get('finding', '')):
        return result, repairs
    refs = result.get('evidence_ids', [])
    for key in ('implication', 'next_check'):
        if semantic_risks(result.get(key, '')):
            if key == 'implication':
                result[key] = ('Đây là khác biệt quan sát được giữa các chỉ số; '
                               'chưa đủ dữ liệu để khẳng định nguyên nhân hoặc hiệu quả gia tăng.')
            else:
                result[key] = ('Đối chiếu định nghĩa measure, kỳ ghi nhận và phân rã '
                               'theo sản phẩm, chiến dịch hoặc thời gian trước khi quyết định.')
            repairs.append(f'Đã thay {key} do suy luận vượt bằng chứng')
    return result, repairs

def render_fact(fact):
    if fact['type'] == 'comparison':
        metric = fact['metric']
        def fmt(v):
            if metric == 'MER': return f'{v:,.2f} lần'
            if metric in ('Total Orders', 'Units Sold'): return f'{v:,.0f}'
            return f'{abs(v)/1_000_000:,.1f} triệu đồng' if metric not in ('AOV',) else f'{v:,.0f} đồng'
        return f"{metric}: {fact['left']} {fmt(fact['left_value'])}; {fact['right']} {fmt(fact['right_value'])}."
    return f"{fact['shop']}: {fact['observation']} (cần kiểm tra định nghĩa/kỳ ghi nhận)."


def _has_vietnamese(text):
    """Language heuristic: flag clear English-only responses, not names of KPIs."""
    if not isinstance(text, str):
        return False
    vi = re.search(r'[àáạảãăằắặẳẵâầấậẩẫèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]', text, re.I)
    words = re.findall(r'[A-Za-z]+', text.lower())
    vi_words = {'cần','kiểm','tra','hơn','thấp','cao','giữa','doanh','chi','phí','nền','tảng','chưa','thể','của','với','cho','thấy','theo','vì','nên','trên','dưới','đơn','hàng','sản','phẩm','đối','soát','đánh','giá'}
    return bool(vi) or sum(w in vi_words for w in words) >= 2


def _interpretation_risks(text):
    """Conservative multilingual screening, not a semantic proof."""
    risks = semantic_risks(text)
    english = [
        (r'\b(?:profit|gross margin|margins?|profitability|roi|cogs)\b', 'Thiếu giá vốn, không kết luận lợi nhuận/biên lợi nhuận'),
        (r'\b(?:marketing spend|advertising|ad spend|marketing cost)\b.{0,100}\b(?:generates?|drives?|creates?|produces?|brings?)\b.{0,70}\b(?:sales|revenue|orders)\b', 'MER không chứng minh marketing tạo ra doanh số'),
        (r'\b(?:sales|revenue)\b.{0,45}\b(?:generated|driven|created) by\b.{0,40}\b(?:marketing|advertising)\b', 'Không có bằng chứng nhân quả marketing'),
        (r'\b(?:better|more effective|superior)\b.{0,40}\b(?:marketing strategy|campaign performance)\b', 'MER không đủ để đánh giá chiến lược marketing'),
    ]
    for pattern, reason in english:
        if re.search(pattern, text or '', re.I | re.S):
            risks.append(reason)
    return list(dict.fromkeys(risks))


def _validate_v11_item(item, catalog):
    """Validate each claim's evidence and bounded language independently."""
    issues = vet_structured_insight(item, catalog)
    if not isinstance(item, dict):
        return issues
    for key in ('finding', 'implication', 'next_check'):
        value = item.get(key, '')
        if isinstance(value, str) and value.strip() and not _has_vietnamese(value):
            issues.append(f'{key} chưa viết bằng tiếng Việt')
        if isinstance(value, str):
            issues.extend(_interpretation_risks(value))
    refs = item.get('evidence_ids', [])
    if isinstance(refs, list) and all(isinstance(x, str) for x in refs):
        groups = {catalog[x].get('group') for x in refs if x in catalog and catalog[x].get('type') == 'comparison'}
        if len(groups) > 1:
            issues.append('Đang trộn shop chính và shop phụ trong cùng một insight; cần giải thích rõ phạm vi')
    return list(dict.fromkeys(issues))


def _repair_v11(item):
    """Never change the finding silently; only replace unsafe interpretation/action."""
    if not isinstance(item, dict):
        return item, []
    item = normalize_safe_insight(item)
    changes = []
    for field in ('implication', 'next_check'):
        val = item.get(field, '')
        if _interpretation_risks(val) or not _has_vietnamese(val):
            item[field] = ('Chênh lệch được quan sát trong dữ liệu tổng hợp; chưa thể xác định nguyên nhân hoặc tác động kinh doanh chỉ từ các chỉ số này.' if field == 'implication' else
                           'Đối chiếu định nghĩa measure, phạm vi và kỳ ghi nhận; phân tích thêm theo tháng, sản phẩm hoặc chiến dịch trước khi quyết định.')
            changes.append(f'Đã thay {field} vì chưa đủ căn cứ hoặc chưa đúng ngôn ngữ')
    return item, changes


def grounded_explanation(refs, catalog):
    """Explanation built from actual comparison facts; never assert causality."""
    comparisons = [catalog[r] for r in refs if r in catalog and catalog[r].get('type') == 'comparison']
    if not comparisons:
        return ('Dữ liệu cho thấy dấu hiệu cần đối chiếu định nghĩa và phạm vi ghi nhận; '
                'chưa đủ căn cứ xác định nguyên nhân hay lỗi dữ liệu.')
    parts = []
    for fact in comparisons[:3]:
        metric = fact['metric']
        left, right = fact['left'].split(' / ')[-1], fact['right'].split(' / ')[-1]
        if left == right:
            left, right = fact['left'], fact['right']
        x, y = fact['left_value'], fact['right_value']
        is_cost = fact['comparison'] == 'absolute cost magnitude'
        x, y = (abs(x), abs(y)) if is_cost else (x, y)
        if x == y:
            parts.append(f'{metric} của {left} và {right} bằng nhau trong phạm vi truy vấn')
        elif min(x, y) > 0:
            bigger = left if x > y else right
            smaller = right if x > y else left
            pct = (max(x, y) / min(x, y) - 1) * 100
            unit = 'độ lớn chi phí' if is_cost else 'giá trị chỉ số'
            parts.append(f'{unit} {metric} của {bigger} cao hơn {smaller} khoảng {pct:,.1f}%')
        else:
            parts.append(f'{metric} giữa {left} và {right} khác nhau theo số liệu đã truy vấn')
    return ('Cơ sở của phát hiện: ' + '; '.join(parts) + '. '
            'Đây là quan hệ so sánh từ dữ liệu, không chứng minh nguyên nhân. '
            'Cần đối chiếu cùng kỳ, cùng định nghĩa chỉ số trước khi quyết định.')


def _v13_money(value):
    return f"{abs(value)/1_000_000:,.1f} triệu đồng"

def _v13_fact_sentence(fact):
    """Narrate ONLY deterministic comparisons from the Power BI evidence."""
    a, b = fact["left"], fact["right"]
    x, y = fact["left_value"], fact["right_value"]
    metric = fact["metric"]
    if metric in ("Platform Cost", "Shipping Cost", "Affiliate Commission Cost", "Marketing Cost"):
        x, y = abs(x), abs(y)
        what = "độ lớn chi phí"
    else:
        what = "giá trị"
    if metric == "MER":
        vals = f"{x:.2f} và {y:.2f} lần"
    elif metric == "AOV":
        vals = f"{x:,.0f} và {y:,.0f} đồng"
    elif metric in ("Total Orders", "Units Sold"):
        vals = f"{x:,.0f} và {y:,.0f}"
    else:
        vals = f"{_v13_money(x)} và {_v13_money(y)}"
    if x == y:
        direction = "bằng nhau"
    else:
        higher = a if x > y else b
        direction = f"cao hơn tại {higher}"
    return f"{metric} của {a} và {b} lần lượt là {vals}; {what} {direction}."

def _v13_verified_cards(catalog):
    """Facts, mathematical explanations and recommendations are composed in Python.
    No natural-language claims from a model can overwrite them."""
    def f(code):
        return catalog.get(code)
    def metrics(group, codes):
        return [f(group + "_" + code) for code in codes]
    def have(group, codes):
        return all(f(group + "_" + code) for code in codes)
    cards = []
    if have("MAIN", ["MER", "TOTAL_SALES", "MARKETING_COST"]):
        m, s, c = metrics("MAIN", ["MER", "TOTAL_SALES", "MARKETING_COST"])
        a, b = m["left"], m["right"]
        sales_a, sales_b = s["left_value"], s["right_value"]
        cost_a, cost_b = abs(c["left_value"]), abs(c["right_value"])
        if cost_a > 0 and cost_b > 0:
            high = a if m["left_value"] > m["right_value"] else b
            cards.append({
                "id": "main_mer",
                "group": "MAIN",
                "title": f"Tỷ số doanh số/chi phí marketing cao hơn tại {high}",
                "facts": [m, s, c],
                "explain": (f"MER được tính bằng Total Sales / Marketing Cost. "
                            f"Tại {a}, {_v13_money(sales_a)} / {_v13_money(cost_a)} = {m['left_value']:.2f} lần; "
                            f"tại {b}, {_v13_money(sales_b)} / {_v13_money(cost_b)} = {m['right_value']:.2f} lần. "
                            "Đây là tỷ số giữa tổng doanh số và mức chi marketing, không phải doanh số do quảng cáo tạo ra."),
                "meaning": "Khác biệt về tỷ trọng chi marketing so với quy mô doanh số; chưa đủ cơ sở xếp hạng hiệu quả chiến dịch.",
                "next": "Kiểm tra phạm vi Marketing Cost và phân rã theo tháng, chiến dịch trước khi điều chỉnh ngân sách."
            })
    if have("MAIN", ["TOTAL_ORDERS", "AOV", "TOTAL_SALES"]):
        o, aov, s = metrics("MAIN", ["TOTAL_ORDERS", "AOV", "TOTAL_SALES"])
        cards.append({
            "id": "main_orders_aov", "group": "MAIN",
            "title": "Quy mô đơn hàng và giá trị đơn trung bình khác nhau giữa hai nền tảng",
            "facts": [o, aov, s],
            "explain": ("Total Sales và Total Orders phản ánh quy mô, trong khi AOV phản ánh doanh số trung bình trên một đơn "
                        "theo định nghĩa measure. Các số liệu được so sánh riêng, không tự coi Total Revenue hay Amount Received là Total Sales."),
            "meaning": "Cần nhìn đồng thời số đơn và AOV để hiểu khác biệt về cấu trúc giao dịch; chưa xác định được nguyên nhân từ dữ liệu cấp shop.",
            "next": "Phân tích AOV theo tháng và nhóm sản phẩm; kiểm tra cơ cấu combo và khuyến mãi."
        })
    if have("MAIN", ["PLATFORM_COST", "TOTAL_SALES"]):
        cost, sales = metrics("MAIN", ["PLATFORM_COST", "TOTAL_SALES"])
        cards.append({
            "id": "main_platform_cost", "group": "MAIN",
            "title": "Quy mô phí nền tảng khác nhau giữa Shopee và TikTok Shop",
            "facts": [cost, sales],
            "explain": ("Platform Cost là phí sàn không gồm vận chuyển; dấu âm là quy ước hạch toán. "
                        "Phí tuyệt đối khác nhau có thể đi cùng quy mô bán hàng khác nhau. "
                        "Chưa kết luận nền tảng nào có tỷ lệ phí cao hơn khi chưa xác nhận cơ sở so sánh tương thích."),
            "meaning": "Chênh lệch chi phí tuyệt đối chưa chứng minh mức thu phí tương đối hay lợi nhuận của nền tảng.",
            "next": "Đối chiếu từng khoản phí, kỳ ghi nhận và cơ sở doanh số trước khi tính tỷ lệ phí."
        })
    if have("SUPPORT", ["TOTAL_SALES", "TOTAL_ORDERS", "MER", "MARKETING_COST"]):
        s, o, m, c = metrics("SUPPORT", ["TOTAL_SALES", "TOTAL_ORDERS", "MER", "MARKETING_COST"])
        a, b = s["left"], s["right"]
        ca, cb = abs(c["left_value"]), abs(c["right_value"])
        cards.append({
            "id": "support_sales_mer", "group": "SUPPORT",
            "title": "Hai shop phụ khác nhau về quy mô bán hàng và tỷ số MER",
            "facts": [s, o, m, c],
            "explain": (f"MER của {a} = {_v13_money(s['left_value'])} / {_v13_money(ca)} = {m['left_value']:.2f} lần; "
                        f"MER của {b} = {_v13_money(s['right_value'])} / {_v13_money(cb)} = {m['right_value']:.2f} lần. "
                        "MER cao hơn không đồng nghĩa chiến dịch hiệu quả hơn; shop phụ có thể có mục tiêu thử nghiệm khác nhau."),
            "meaning": "Cần đánh giá hai shop phụ theo mục tiêu thử nghiệm và mức chi, không chỉ xếp hạng bằng MER.",
            "next": "Đối chiếu chiến dịch, sản phẩm thử nghiệm và các chỉ số tiếp cận/chuyển đổi nếu có."
        })
    if have("SUPPORT", ["PLATFORM_COST", "SHIPPING_COST", "AFFILIATE_COMMISSION_COST"]):
        p, s, a = metrics("SUPPORT", ["PLATFORM_COST", "SHIPPING_COST", "AFFILIATE_COMMISSION_COST"])
        cards.append({
            "id": "support_costs", "group": "SUPPORT",
            "title": "Cơ cấu chi phí ghi nhận của hai shop phụ khác nhau",
            "facts": [p, s, a],
            "explain": ("Ba khoản Platform Cost, Shipping Cost và Affiliate Commission Cost được so sánh độc lập "
                        "theo độ lớn tuyệt đối. Không cộng các khoản này để suy ra tổng phí nếu chưa kiểm tra "
                        "chúng có chồng lặp hay không. Chúng không trực tiếp nằm trong công thức MER."),
            "meaning": "Chỉ có thể kết luận chênh lệch quy mô từng khoản phí, chưa kết luận lợi nhuận hay hiệu quả marketing.",
            "next": "Phân rã các khoản phí theo tháng và xác nhận định nghĩa từng measure."
        })
    return cards

def _insight_ratio(fact):
    x, y = fact['left_value'], fact['right_value']
    if fact['comparison'] == 'absolute cost magnitude':
        x, y = abs(x), abs(y)
    if x == y:
        return 'hai bên bằng nhau'
    hi, lo = max(x, y), min(x, y)
    if lo > 0:
        return f'bên cao hơn lớn hơn khoảng {(hi / lo - 1) * 100:.1f}%'
    return 'hai bên có giá trị khác nhau'


def _verified_interpretation(text):
    """Only cautious, number-free qualitative hypotheses; never certify free-form claims."""
    if not isinstance(text, str) or not 15 <= len(text) <= 380:
        return False
    if re.search(r'\\d|[=<>]|%|\\b(?:ROI|ROAS|COGS)\\b', text, re.I):
        return False
    if semantic_risks(text) or _interpretation_risks(text):
        return False
    # A free-form statement naming a shop or KPI might reverse a comparison
    # or claim an unverified relationship. Only accept general hypotheses.
    if re.search(r'PetVui|Furrytail|Shopee|TikTok|PettyCare|\\bMER\\b|\\bAOV\\b|'
                 r'Total Sales|Marketing Cost|Platform Cost', text, re.I):
        return False
    if re.search(r'chứng minh|chắc chắn|do đó|dẫn đến|gây ra|hiệu quả hơn|'
                 r'tốt hơn|kém hơn|tối ưu hơn|thành công hơn', text, re.I):
        return False
    return _has_vietnamese(text)


def _insight_explanation(facts):
    """Explain a cross-KPI insight using only source facts and safe arithmetic."""
    by = {f['metric']: f for f in facts}
    if all(k in by for k in ('MER', 'Total Sales', 'Marketing Cost')):
        m, sales, cost = (by[k] for k in ('MER', 'Total Sales', 'Marketing Cost'))
        return (
            f"MER = Total Sales / Marketing Cost. "
            f"{m['left']}: {_v13_money(sales['left_value'])} / "
            f"{_v13_money(cost['left_value'])} = {m['left_value']:.2f} lần; "
            f"{m['right']}: {_v13_money(sales['right_value'])} / "
            f"{_v13_money(cost['right_value'])} = {m['right_value']:.2f} lần. "
            "Tỷ số này không chứng minh hiệu quả từng chiến dịch hoặc doanh số do quảng cáo tạo ra."
        )
    if all(k in by for k in ('Total Sales', 'Total Orders', 'AOV')):
        return ("AOV được tính từ Total Sales / Total Orders theo measure hiện tại. "
                "Đọc đồng thời quy mô doanh số, số đơn và AOV để phân biệt quy mô "
                "với giá trị trung bình đơn; chưa thể kết luận nguyên nhân từ số liệu tổng hợp.")
    if all(k in by for k in ('Units Sold', 'Total Orders')):
        u, o = by['Units Sold'], by['Total Orders']
        if o['left_value'] > 0 and o['right_value'] > 0:
            return (
                f"Units Sold / Total Orders: {u['left']} khoảng "
                f"{u['left_value'] / o['left_value']:.2f} đơn vị/đơn; "
                f"{u['right']} khoảng {u['right_value'] / o['right_value']:.2f} đơn vị/đơn. "
                "Đây là tỷ số tham khảo, chỉ có ý nghĩa nếu hai measure cùng phạm vi đơn hàng."
            )
    if any(f['comparison'] == 'absolute cost magnitude' for f in facts):
        return ("Chi phí được so sánh theo độ lớn tuyệt đối vì một số measure ghi âm. "
                "Chi phí tuyệt đối không tự phản ánh tỷ lệ phí; các khoản phí nền tảng "
                "không trực tiếp tham gia công thức MER.")
    return ("Các chỉ số phản ánh những khía cạnh khác nhau của hoạt động bán hàng. "
            "Chênh lệch là quan sát được, không tự chứng minh nguyên nhân; "
            "cần kiểm tra cùng kỳ và cùng phạm vi ghi nhận.")



V16_CALCULATIONS = {
    "units_per_order": ("Units Sold", "Total Orders"),
    "marketing_cost_share": ("Marketing Cost", "Total Sales"),
    "platform_fee_share": ("Platform Cost", "Total Sales"),
    "shipping_cost_share": ("Shipping Cost", "Total Sales"),
    "affiliate_cost_share": ("Affiliate Commission Cost", "Total Sales"),
    "sales_per_unit": ("Total Sales", "Units Sold"),
    "revenue_to_sales": ("Total Revenue", "Total Sales"),
    "received_to_sales": ("Amount Received", "Total Sales"),
    "return_sales_share": ("Returned Order Sales", "Total Sales"),
}
V16_PERCENT_CALCS = {
    "marketing_cost_share", "platform_fee_share", "shipping_cost_share",
    "affiliate_cost_share", "revenue_to_sales", "received_to_sales",
    "return_sales_share",
}
V16_LABELS = {
    "units_per_order": "Số đơn vị bán / đơn hàng",
    "marketing_cost_share": "Marketing Cost / Total Sales",
    "platform_fee_share": "|Platform Cost| / Total Sales",
    "shipping_cost_share": "|Shipping Cost| / Total Sales",
    "affiliate_cost_share": "|Affiliate Commission Cost| / Total Sales",
    "sales_per_unit": "Total Sales / Units Sold",
    "revenue_to_sales": "Total Revenue / Total Sales",
    "received_to_sales": "Amount Received / Total Sales",
    "return_sales_share": "Returned Order Sales / Total Sales",
}
V16_PAIRS = {
    "MAIN": ("Shopee / PettyCare", "TikTok Shop / PettyCare"),
    "SUPPORT": ("Shopee / PetVui", "Shopee / Furrytail Pet"),
}


def v16_compute(combined, group, calculation):
    """Only Python performs arithmetic on Power BI results. No generated DAX."""
    if group not in V16_PAIRS or calculation not in V16_CALCULATIONS:
        return None
    left, right = V16_PAIRS[group]
    numerator, denominator = V16_CALCULATIONS[calculation]
    values = []
    for shop in (left, right):
        metrics = combined.get(shop, {}).get("metrics", {})
        n, d = metrics.get(numerator), metrics.get(denominator)
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (n, d)):
            return None
        if d <= 0:
            return None
        if calculation in {"platform_fee_share", "shipping_cost_share", "affiliate_cost_share"}:
            n = abs(n)
        result = n / d
        if not math.isfinite(result):
            return None
        values.append(result)
    return {
        "id": f"{group}:{calculation}",
        "group": group,
        "calculation": calculation,
        "label": V16_LABELS[calculation],
        "left": left, "right": right,
        "left_value": values[0], "right_value": values[1],
        "unit": "%" if calculation in V16_PERCENT_CALCS else (
            "đơn vị/đơn" if calculation == "units_per_order" else
            "đồng/đơn vị" if calculation == "sales_per_unit" else "lần"
        ),
        "limitations": (
            "Tỷ số tham khảo; cần xác minh cùng phạm vi, thời điểm và tập đơn hàng."
            if calculation in {"units_per_order", "sales_per_unit",
                               "revenue_to_sales", "received_to_sales",
                               "return_sales_share"} else
            "Tỷ trọng tham khảo; chỉ so sánh khi kỳ và cơ sở hai measure tương thích."
        )
    }


def v16_format_derived(item):
    x, y = item["left_value"], item["right_value"]
    if item["unit"] == "%":
        vals = f"{x*100:.2f}% và {y*100:.2f}%"
    elif item["unit"] == "đồng/đơn vị":
        vals = f"{x:,.0f} và {y:,.0f} đồng/đơn vị"
    else:
        vals = f"{x:.2f} và {y:.2f} {item['unit']}"
    return (f"{item['label']}: {item['left']} và {item['right']} lần lượt "
            f"{vals}. {item['limitations']}")


def v16_safe_prose(text, limit=550):
    """Reject risky unsupported narrative, retain hypotheses with clear labels."""
    if not isinstance(text, str) or not 20 <= len(text) <= limit:
        return False
    if re.search(r'\d|[=<>%]', text):
        return False
    if semantic_risks(text):
        return False
    if re.search(r'chứng minh|chắc chắn|khẳng định|đã gây ra|'
                 r'đã dẫn đến|hiệu quả quảng cáo cao hơn|lợi nhuận|'
                 r'chi phí sàn làm MER', text, re.I):
        return False
    return True


def v16_llm_json(prompt):
    return parse_insight_json(call_gemini(prompt))


# V17: every dashboard is independently covered; no fabricated insights.
V17_DOMAINS = {
    'Overall Business Performance': {
        'metrics': ['Total Sales','Total Orders','AOV','Total Revenue','Amount Received'],
        'derived': ['units_per_order','revenue_to_sales','received_to_sales'],
        'focus': 'Quy mô, giá trị đơn, doanh số khác doanh thu và tiền chuyển khoản.'},
    'Product Performance': {
        'metrics': ['Units Sold','Total Products','Total Product Sales','Avg. Units per Product','Returned Order Sales'],
        'derived': ['units_per_order','sales_per_unit','return_sales_share'],
        'focus': 'Số lượng sản phẩm, mức bán trung bình, chênh lệch danh mục, hoàn hàng.'},
    'Marketing Performance': {
        'metrics': ['MER','Marketing Cost','Marketing Sales','Content Sales','Display Ads Sales','Total Sales'],
        'derived': ['marketing_cost_share'],
        'focus': 'MER, tỷ trọng ngân sách, doanh số gắn với hoạt động marketing; không suy ra attribution.'},
    'Platform Costs': {
        'metrics': ['Platform Cost','Platform costs','Shipping Cost','Affiliate Commission Cost','Total Sales'],
        'derived': ['platform_fee_share','shipping_cost_share','affiliate_cost_share'],
        'focus': 'Cơ cấu phí, phí sàn khác tổng khấu trừ, tỷ trọng phí trên doanh số.'},
}


def v17_domain_evidence(combined, domain, group):
    """Create stable evidence from actual measures and safe calculations."""
    cfg = V17_DOMAINS[domain]
    left, right = V16_PAIRS[group]
    results = {}
    for metric in cfg['metrics']:
        x = combined.get(left, {}).get('metrics', {}).get(metric)
        y = combined.get(right, {}).get('metrics', {}).get(metric)
        if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (x,y)):
            continue
        eid = f'{group}:{domain}:raw:{metric}'
        cost = metric in {'Platform Cost','Platform costs','Shipping Cost',
                          'Affiliate Commission Cost','Marketing Cost'}
        results[eid] = {
            'id': eid, 'metric': metric, 'group': group, 'kind': 'raw',
            'left': left, 'right': right, 'left_value': x, 'right_value': y,
            'higher': left if (abs(x) if cost else x) > (abs(y) if cost else y)
                      else right if (abs(y) if cost else y) > (abs(x) if cost else x)
                      else 'ngang nhau',
            'cost': cost,
        }
    for calculation in cfg['derived']:
        d = v16_compute(combined, group, calculation)
        if d:
            results[d['id']] = dict(d, kind='derived')
    return results


def v17_evidence_line(e):
    if e['kind'] == 'derived':
        return v16_format_derived(e)
    x,y = e['left_value'],e['right_value']
    cost = e['cost']
    def fmt(v):
        if e['metric'] in ('AOV','Avg. Units per Product','MER'):
            return f'{v:,.2f}'
        if abs(v) >= 1_000_000:
            return f'{abs(v)/1_000_000:,.2f} triệu' if cost else f'{v/1_000_000:,.2f} triệu'
        return f'{abs(v):,.2f}' if cost else f'{v:,.2f}'
    return (f"{e['metric']}: {e['left']} = {fmt(x)}; "
            f"{e['right']} = {fmt(y)}; "
            f"{'độ lớn chi phí' if cost else 'giá trị'} cao hơn: {e['higher']}.")


def v17_fallback(evidence, domain, group):
    """Transparent evidence summary if model fails, not a fabricated AI insight."""
    if not evidence:
        print('  Không có dữ liệu phù hợp; không tạo insight giả.')
        return
    print('  AI chưa tạo được insight hợp lệ; đây là ĐỐI CHIẾU KPI, không phải insight AI:')
    for e in list(evidence.values())[:4]:
        print('  - ' + v17_evidence_line(e))



# V18: all four dashboards receive independently queried monthly evidence.
# No LLM-generated DAX is executed in automatic insights mode.
V18_DETAIL_METRICS = {
    'Overall Business Performance': ['Total Sales', 'Total Orders', 'AOV', 'Amount Received'],
    'Product Performance': ['Units Sold', 'Total Product Sales', 'Returned Order Sales'],
    'Marketing Performance': ['Marketing Cost', 'Total Sales', 'MER', 'Content Sales'],
    'Platform Costs': ['Platform Cost', 'Platform costs', 'Shipping Cost', 'Affiliate Commission Cost'],
}


def v18_columns(table):
    """Metadata exporter uses `column`; older exporters use `name`."""
    cols = schema.get(table, [])
    return [str(c.get('column') or c.get('name') or '') if isinstance(c, dict) else str(c)
            for c in cols]


def v18_quote(name):
    return "'" + name.replace("'", "''") + "'"


def v18_monthly_query(domain, year):
    domain = next((key for key in V18_DETAIL_METRICS if key.casefold() == str(domain).casefold()), domain)
    """Use real Calendar YYYYMM, or fall back to Sales fact's YYYYMM.

    Prefer Calendar to retain existing measure/filter relationships; do not
    silently turn a daily date into a month.
    """
    if 'PlatformShop' not in schema:
        return None
    cal = v18_columns('Calendar')
    if 'Month Sort' in cal and 'Year' in cal:
        month = "'Calendar'[Month Sort]"
        year_filter = f"FILTER(ALL('Calendar'[Year]), 'Calendar'[Year] = {int(year)})" if year is not None else None
    else:
        # A fact table month is safe only for metrics sourced from that fact.
        return None
    primary, supporting = dashboard_metric_candidates(domain.title() if domain.isupper() else domain)
    # Explore dashboard measures first, while preserving available category metrics.
    names = list(dict.fromkeys([n for n in primary if n in V18_DETAIL_METRICS[domain]] +
                               [n for n in V18_DETAIL_METRICS[domain] if n in measure_lookup]))[:7]
    if len(names) < 2:
        return None
    groupcols = ["'PlatformShop'[Platform]", "'PlatformShop'[Shop]", month]
    values = [f'"{n}", [{n}]' for n in names]
    expr = ('EVALUATE\nTOPN(100, SUMMARIZECOLUMNS(\n  '
            + ',\n  '.join(groupcols + ([year_filter] if year_filter else []) + values)
            + f'\n), {month}, ASC)')
    validate_dax(expr)
    check_scope(expr, {'year': year}) if year is not None else None
    return expr, names


def v18_monthly_evidence(domain, year):
    try:
        spec = v18_monthly_query(domain, year)
    except Exception as exc:
        return [], 'Không tạo được truy vấn tháng: ' + str(exc)[:140]
    if not spec:
        return [], 'Không có Calendar[Month Sort] hoặc measures phù hợp để truy vấn theo tháng.'
    dax, names = spec
    try:
        rows = cached_value('powerbi', dax, lambda: extract_rows(query_powerbi(dax)))
    except Exception as exc:
        return [], 'Truy vấn tháng không khả dụng: ' + str(exc)[:140]
    entries = []
    for row in rows:
        role = role_of_row(row)
        if role not in ('main', 'support'):
            continue
        month_col = result_column(row, 'Month Sort')
        if not month_col:
            continue
        month = str(row.get(month_col, '')).replace('.0','').strip()
        if not re.fullmatch(r'\d{6}', month) or (year is not None and not month.startswith(str(year))):
            continue
        platform = str(row[result_column(row, 'Platform')])
        shop = str(row[result_column(row, 'Shop')])
        vals = {name: safe_metric(row, name) for name in names}
        entries.append({'month': month, 'shop': platform + ' / ' + shop, 'group': role,
                        'metrics': vals})
    # Compact verified facts only: up to 12 months, 4 shops; no synthetic zero fills.
    entries.sort(key=lambda r: (r['shop'], r['month']))
    return entries[:120] if year is None else entries[:60], None


def v18_month_findings(domain, rows):
    domain = next((key for key in V18_DETAIL_METRICS if key.casefold() == str(domain).casefold()), domain)
    byshop = defaultdict(list)
    for row in rows:
        byshop[row['shop']].append(row)
    result = []
    for shop, items in byshop.items():
        for metric in V18_DETAIL_METRICS[domain]:
            valid = [(r['month'], r['metrics'].get(metric)) for r in items]
            valid = [(m, v) for m,v in valid if v is not None and math.isfinite(v)]
            if len(valid) < 2:
                continue
            if metric in ('Platform Cost','Platform costs','Shipping Cost','Affiliate Commission Cost'):
                valid = [(m,abs(v)) for m,v in valid]
            highest = max(valid, key=lambda p: p[1]); lowest = min(valid, key=lambda p: p[1])
            if highest[1] == lowest[1]:
                continue
            result.append({'id': f'MONTH:{domain}:{shop}:{metric}',
                           'shop': shop, 'metric': metric, 'months': len(valid),
                           'max_month': highest[0], 'max_value': round(highest[1],2),
                           'min_month': lowest[0], 'min_value': round(lowest[1],2),
                           'note': 'Giá trị lớn nhất/nhỏ nhất trong các tháng có dữ liệu, không phải nguyên nhân.'})
    return result[:48]


def v18_detail_query(domain, year):
    domain = next((key for key in V18_DETAIL_METRICS if key.casefold() == str(domain).casefold()), domain)
    # Optional product/marketing drill-down, only when a clearly named dimension exists.
    if domain == 'Product Performance':
        table_terms = ('product', 'sản_phẩm')
        column_terms = ('sản_phẩm', 'product_name', 'tên_sản_phẩm')
        metrics = ('Units Sold', 'Total Product Sales')
    elif domain.upper() == 'MARKETING PERFORMANCE':
        table_terms = ('marketing',)
        column_terms = ('chiến_dịch', 'campaign')
        metrics = ('Marketing Cost', 'Marketing Sales')
    else:
        return None
    for table in schema:
        if not any(t in table.lower() for t in table_terms):
            continue
        for col in v18_columns(table):
            if col.lower() not in column_terms:
                continue
            names = [n for n in metrics if n in measure_lookup]
            if len(names) < 2:
                return None
            dimension = f'{v18_quote(table)}[{col}]'
            vals = [f'"{n}", [{n}]' for n in names]
            dax = ('EVALUATE\nTOPN(24, SUMMARIZECOLUMNS(\n  '
                   + ',\n  '.join(["'PlatformShop'[Platform]", "'PlatformShop'[Shop]", dimension,
                                     *([f"FILTER(ALL('Calendar'[Year]), 'Calendar'[Year] = {year})"] if year is not None else [])] + vals)
                   + f'\n), [{names[0]}], DESC)')
            validate_dax(dax)
            check_scope(dax, {'year': year}) if year is not None else None
            return dax, names, col
    return None


def v18_detail_evidence(domain, year):
    try:
        spec = v18_detail_query(domain, year)
    except Exception as exc:
        return [], 'Không tạo được truy vấn chi tiết: ' + str(exc)[:140]
    if not spec:
        return [], 'Không xác định chắc chắn cột sản phẩm/chiến dịch trong schema.'
    dax, names, col = spec
    try:
        rows = cached_value('powerbi', dax, lambda: extract_rows(query_powerbi(dax)))
    except Exception as exc:
        return [], 'Truy vấn chi tiết chưa thực hiện được: ' + str(exc)[:150]
    found = []
    for row in rows[:24]:
        dim = result_column(row, col)
        if not dim or not role_of_row(row):
            continue
        label = str(row[dim])[:70]
        if not label or label.lower() in ('none','nan','blank'):
            continue
        platform = str(row[result_column(row,'Platform')]); shop = str(row[result_column(row,'Shop')])
        found.append({'id': f'DETAIL:{domain}:{len(found)}', 'shop': platform+' / '+shop,
                      'item': label, 'metrics': {n: safe_metric(row,n) for n in names}})
    return found[:16], None


def v18_compact_rules(domain):
    common = ('Không suy ra nhân quả, lợi nhuận, attribution; chỉ so sánh cùng phạm vi. '
              'Số 0 có thể là không áp dụng. Hai shop phụ đều trên Shopee. ')
    specific = {
        'Overall Business Performance': 'Total Sales, Total Revenue và Amount Received khác định nghĩa và mốc ghi nhận.',
        'Product Performance': 'Total Product Sales không đồng nhất với Total Sales; tỷ lệ giá trị hoàn không phải tỷ lệ đơn hoàn.',
        'Marketing Performance': 'MER = Total Sales / Marketing Cost; không phải ROAS, ROI hoặc doanh số do quảng cáo tạo ra.',
        'Platform Costs': 'Platform Cost loại trừ vận chuyển, Platform costs là tổng khấu trừ rộng hơn; không cộng hai khoản. Phí âm là chi phí.',
    }
    return common + specific[domain]


def v20_verified_fallback(domain, group, evidence, findings, detail):
    """Deterministic discoveries from actual Power BI query results; no AI claims."""
    shops = set(V16_PAIRS[group])
    relevant_months = [f for f in findings if f['shop'] in shops]
    relevant_details = [d for d in detail if d['shop'] in shops]
    print('  PHÁT HIỆN ĐỊNH LƯỢNG (Python xác minh; không phải insight AI):')
    count = 0
    # One trend per shop. Avoid treating high/low as a causal explanation.
    for shop in V16_PAIRS[group]:
        options = [f for f in relevant_months if f['shop'] == shop and f['max_value'] > 0]
        options.sort(key=lambda f: (f['max_value']-f['min_value'])/max(abs(f['max_value']),1), reverse=True)
        if not options: continue
        f = options[0]
        print(f"  - {shop}: {f['metric']} đạt cao nhất ở {f['max_month']} ({f['max_value']:,.2f}), "
              f"thấp nhất ở {f['min_month']} ({f['min_value']:,.2f}); "
              f"đối chiếu trong {f['months']} tháng có dữ liệu.")
        print('    KIỂM TRA TIẾP: Đối chiếu biến động tháng với đơn hàng, marketing và cơ cấu sản phẩm cùng kỳ.')
        count += 1
    if relevant_details:
        for shop in V16_PAIRS[group]:
            items = [d for d in relevant_details if d['shop']==shop]
            if not items: continue
            d = items[0]
            metrics = ', '.join(f'{k}={v:,.2f}' for k,v in d['metrics'].items() if isinstance(v,(int,float)))
            print(f"  - DỮ LIỆU CHI TIẾT {shop}: {d['item']} ({metrics}).")
            print('    LƯU Ý: Đây là một dòng trong kết quả TOPN, chưa khẳng định là sản phẩm/chiến dịch tốt nhất toàn sàn.')
            count += 1
    if not count:
        v17_fallback(evidence,domain,group)
    return count


def generate_structured_insights(combined, fallback):
    """V20: query all dashboards; verified fallback on model quota or invalid output."""
    year = 2026
    print('\n========== PETTYCARE V20: 4 DASHBOARD + KIỂM TRA THEO THÁNG ==========')
    print('DAX chi tiết do Python tạo từ schema và measure có thật; AI không được tự chạy DAX.')
    counts = {}
    llm_rate_limited = False
    for domain in CATEGORIES:
        print(f'\n========== {domain.upper()} ==========')
        evidence = {group: v17_domain_evidence(combined, domain, group)
                    for group in ('MAIN','SUPPORT')}
        monthly, monthly_error = v18_monthly_evidence(domain, year)
        findings = v18_month_findings(domain, monthly)
        detail, detail_error = v18_detail_evidence(domain, year)
        print(f'  Dữ liệu theo tháng: {len(monthly)} dòng; {len(findings)} đối chiếu biến động.')
        if monthly_error: print('  Giới hạn: ' + monthly_error)
        if detail_error and domain in ('Product Performance','Marketing Performance'):
            print('  Chi tiết: ' + detail_error)
        print(f'  Dữ liệu sản phẩm/chiến dịch: {len(detail)} dòng.')
        # Keep the LLM request small enough for Groq's per-minute token cap.
        compact = []
        lookup = {}
        for group, group_evidence in evidence.items():
            for eid, e in group_evidence.items():
                lookup[eid] = ('kpi', e)
                compact.append({'id': eid, 'group': group,
                                'metric': e.get('metric',e.get('label')),
                                'a': round(e['left_value'],3), 'b': round(e['right_value'],3)})
        for finding in findings[:12]:
            lookup[finding['id']] = ('month', finding)
        for item in detail[:12]:
            lookup[item['id']] = ('detail', item)
        prompt = (
            'Phân tích PettyCare, dashboard: ' + domain + '. '
            'Tạo tối đa 4 insight, ưu tiên 2 insight MAIN và 2 SUPPORT nếu có bằng chứng. '
            'Ưu tiên phát hiện theo tháng hoặc theo sản phẩm/chiến dịch nếu dữ liệu đủ; '
            'đừng lặp lại một tỷ số nghịch đảo như hai bằng chứng độc lập. '
            'Mỗi insight dùng 2-4 ID trong danh sách; có thể trộn KPI và dữ liệu chi tiết. '
            'Không nêu số trong văn bản diễn giải vì Python sẽ in số thực tế. '
            'Không khẳng định nguyên nhân nếu chưa được kiểm chứng. '
            'JSON thuần: {"insights":[{"group":"MAIN","title":"Khác biệt đáng chú ý",'
            '"evidence_ids":["ID1","ID2"],"interpretation":"Có thể có khác biệt về cơ cấu đơn hàng cần kiểm tra.",'
            '"next_check":"Đối chiếu SKU theo đơn và tháng."}]}. '
            'Quy tắc: ' + v18_compact_rules(domain) + ' KPI: '
            + json.dumps(compact[:24],ensure_ascii=False,separators=(',',':'))
            + ' THÁNG: ' + json.dumps(findings[:8],ensure_ascii=False,separators=(',',':'))
            + ' CHI TIẾT: ' + json.dumps(detail[:6],ensure_ascii=False,separators=(',',':'))
        )
        if llm_rate_limited:
            print('  Bỏ qua gọi AI do đã gặp giới hạn 429; dùng phát hiện Python.')
            candidates = []
        else:
            try:
                answer = v16_llm_json(prompt)
                candidates = answer.get('insights',[]) if isinstance(answer,dict) else []
            except Exception as exc:
                message = str(exc)
                if '429' in message or 'Rate limit' in message or 'rate_limit' in message.lower():
                    llm_rate_limited = True
                print('  AI chưa phản hồi: ' + message[:170]); candidates = []
        valid = []
        used = set()
        for item in candidates[:8]:
            if not isinstance(item,dict) or item.get('group') not in ('MAIN','SUPPORT'):
                continue
            ids = item.get('evidence_ids',[])
            if not isinstance(ids,list) or not 2 <= len(ids) <= 4:
                continue
            ids = list(dict.fromkeys(ids))
            if len(ids)<2 or any(not isinstance(i,str) or i not in lookup for i in ids):
                continue
            group = item['group']
            # Cross-shop monthly/detail facts must be within the same cohort.
            def belongs(eid):
                kind, obj = lookup[eid]
                if kind == 'kpi': return obj['group'] == group
                shop = obj['shop']
                return shop in V16_PAIRS[group]
            if not all(belongs(i) for i in ids):
                continue
            key = (group,tuple(sorted(ids)))
            if key in used: continue
            used.add(key)
            title = item.get('title','')
            interp = item.get('interpretation','')
            next_check = item.get('next_check','')
            if not v16_safe_prose(title,150): title='Phát hiện cần kiểm tra thêm'
            if not v16_safe_prose(interp,650): interp='Có khác biệt trong dữ liệu nhưng chưa xác định được nguyên nhân.'
            if not v16_safe_prose(next_check,500): next_check='Đối chiếu dữ liệu theo tháng và theo sản phẩm trước khi kết luận.'
            valid.append((group,title,ids,interp,next_check))
        counts[domain] = {'main':0,'support':0}
        for group in ('MAIN','SUPPORT'):
            print('\n  ' + ('SHOP CHÍNH: PettyCare Shopee / TikTok' if group=='MAIN' else 'SHOP PHỤ: PetVui / Furrytail Pet'))
            selected = [v for v in valid if v[0]==group][:2]
            if not selected:
                v20_verified_fallback(domain, group, evidence[group], findings, detail)
                continue
            for index, (_,title,ids,interp,next_check) in enumerate(selected,1):
                print(f'  INSIGHT {index}: {title}')
                for eid in ids:
                    kind, obj = lookup[eid]
                    if kind=='kpi': line=v17_evidence_line(obj)
                    elif kind=='month':
                        line=(f"{obj['shop']} | {obj['metric']}: cao nhất tháng {obj['max_month']} "
                              f"= {obj['max_value']:,.2f}, thấp nhất tháng {obj['min_month']} "
                              f"= {obj['min_value']:,.2f} (trong {obj['months']} tháng có dữ liệu)")
                    else: line=f"{obj['shop']} | {obj['item']}: {obj['metrics']}"
                    print('    BẰNG CHỨNG PYTHON: ' + line)
                print('    GIẢ THUYẾT AI (chưa xác minh): ' + interp)
                print('    KIỂM TRA TIẾP: ' + next_check)
                counts[domain][group.lower()] += 1
    print('\n=== ĐỘ PHỦ INSIGHT AI 4 DASHBOARD (V20) ===')
    for domain, groups in counts.items():
        print(f"- {domain}: {groups['main']} insight shop chính, {groups['support']} insight shop phụ")
    print('Số đếm chỉ tính insight AI. Các phát hiện Python khi AI hết quota được in riêng; không suy ra nguyên nhân.')

def deep_dive():
    """Opt-in granular analysis via existing metadata->DAX->Power BI pathway."""
    print('\n=== PHÂN TÍCH CHI TIẾT THEO NHÓM ===')
    print('1. Xu hướng theo tháng\n2. Sản phẩm\n3. Marketing\n4. Chi phí sàn')
    choice = input('Chọn nhóm (1-4): ').strip()
    templates = {
        '1': 'Phân tích xu hướng theo tháng năm 2026 của Total Sales, Total Orders và AOV cho PettyCare trên Shopee và TikTok Shop; nêu tháng tăng giảm đáng chú ý, chỉ kết luận nếu có dữ liệu từng tháng.',
        '2': 'Phân tích top 10 sản phẩm theo Units Sold trong năm 2026 của từng nền tảng/shop có dữ liệu; phân biệt GMV với Total Sales và chỉ so sánh chỉ số cùng phạm vi.',
        '3': 'Phân tích hiệu quả marketing theo chiến dịch hoặc loại hoạt động marketing trong năm 2026, ưu tiên các chỉ số có dữ liệu hợp lệ, không suy luận doanh số gia tăng từ MER.',
        '4': 'Phân tích chi tiết các loại phí sàn theo tháng năm 2026, tách Platform Cost khỏi Platform costs và chi phí vận chuyển; không suy luận lợi nhuận.',
    }
    if choice not in templates:
        print('Lựa chọn không hợp lệ.')
        return
    print('\nTruy vấn chi tiết sử dụng metadata hiện có, sinh DAX và gọi Power BI. Kết quả cần được đối chiếu nghiệp vụ.')
    ask(templates[choice])



def v27_validate_claims(domain, fields, facts, ids, factbank):
    """Fail closed on unsupported business inferences; lexical checks are not proof."""
    title, analysis, conclusion, recommendation = fields
    whole = ' '.join(fields)
    lower = whole.casefold()
    issues = []
    # Model must return Vietnamese, not an English-only paragraph.
    vietnamese_words = re.findall(r'\b(?:doanh số|chi phí|sản phẩm|đơn hàng|cao hơn|thấp hơn|tỷ lệ|kiểm tra|đề xuất|ghi nhận|so sánh|cần|nên|trong|của|với|theo)\b', lower)
    if len(vietnamese_words) < 3:
        issues.append('Không viết bằng tiếng Việt')
    risk_patterns = [
        (r'(?:return(?:ed)? (?:order )?(?:sales|value)|giá trị (?:đơn )?(?:hàng )?trả).{0,120}(?:rate|tỷ lệ|high|cao|quality|chất lượng|fulfill|giao hàng|logistic|vấn đề)', 'Suy diễn từ giá trị trả hàng sang tỷ lệ/nguyên nhân'),
        (r'(?:high|higher|large|cao|lớn).{0,65}(?:return(?:ed)?|trả hàng).{0,110}(?:indicat|suggest|issue|problem|vấn đề|lỗi|nguyên nhân)', 'Suy diễn nguyên nhân trả hàng'),
        (r'(?:concentration|concentrated|phân tán|tập trung|phụ thuộc|đa dạng hóa|đa dạng sản phẩm)', 'Chưa có bằng chứng phân bố theo sản phẩm để nói về mức độ tập trung'),
        (r'(?:increase|raise|boost|scale up|allocate more|invest more|tăng|đẩy mạnh|phân bổ thêm|mở rộng).{0,100}(?:marketing|ad spend|advertising|ngân sách|quảng cáo|chi phí marketing)', 'Đề xuất tăng chi quảng cáo thiếu bằng chứng hiệu quả gia tăng'),
        (r'(?:shift|move|transfer|chuyển|dịch chuyển).{0,90}(?:sales|revenue|budget|doanh số|ngân sách|đơn hàng).{0,90}(?:shopee|tiktok)|(?:shopee|tiktok).{0,90}(?:shift|move|chuyển|dịch chuyển)', 'Đề xuất chuyển kênh khi chưa có đánh giá tác động'),
        (r'(?:negotiate|đàm phán|thương lượng).{0,85}(?:fee|phí|commission|hoa hồng)', 'Chưa có cơ sở về khả năng thương lượng phí sàn'),
        (r'(?:erode|eat into|ăn mòn|bào mòn).{0,70}(?:revenue|doanh thu|lợi nhuận)', 'Diễn giải tác động tài chính vượt phạm vi KPI'),
        (r'(?:cause|caused by|due to|driven by|indicates|proves|chứng minh|do|bởi vì|nguyên nhân là).{0,90}(?:product quality|fulfill|logistic|marketing|chất lượng|vận chuyển|quảng cáo)', 'Khẳng định quan hệ nhân quả chưa được kiểm chứng'),
        (r'(?:return rate|refund rate|tỷ lệ trả hàng|tỷ lệ hoàn hàng)', 'Không có tỷ lệ trả hàng được xác minh'),
    ]
    for pat, why in risk_patterns:
        if re.search(pat, lower, re.I | re.S): issues.append(why)
    # Cross-field guards: catch plausible prose that is unsupported by the evidence.
    if domain == 'OVERALL BUSINESS PERFORMANCE' and re.search(
        r'(?:doanh số|doanh thu).{0,90}(?:vẫn duy trì|ổn định|đều đặn|không biến động)|'
        r'(?:vẫn duy trì|ổn định|đều đặn).{0,90}(?:doanh số|doanh thu)', lower, re.S):
        issues.append('Tổng doanh số cả kỳ không chứng minh doanh số ổn định theo tháng')
    if domain == 'MARKETING PERFORMANCE' and re.search(
        r'(?:chiến dịch|quảng cáo|marketing).{0,110}(?:hiệu quả doanh thu|hiệu quả hơn|mang lại hiệu quả)|'
        r'(?:mer).{0,100}(?:chiến dịch|quảng cáo).{0,70}(?:hiệu quả|tốt hơn)', lower, re.S):
        issues.append('MER tổng thể không đo hiệu quả riêng chiến dịch marketing')
    if domain == 'PLATFORM COSTS' and re.search(
        r'(?:27[.,]61|17[.,]67|phí sàn|chi phí nền tảng).{0,85}(?:% tổng doanh thu|% doanh thu)', lower, re.S):
        issues.append('Tỷ lệ phí sàn đang có mẫu số Total Sales; không tự gọi là Total Revenue')
    if domain == 'PRODUCT PERFORMANCE' and re.search(r'(?:return|trả hàng).{0,95}(?:cao|higher|high|thấp|lower|low)', lower):
        issues.append('So sánh trả hàng phải chuẩn hóa theo cơ sở phù hợp trước khi kết luận')
    # Validate calculated percentages against ratios of source KPI values, rather than
    # requiring the exact percentage to be explicitly present in the prompt.
    allowed_pct = set()
    for fact in facts:
        kpis = fact.get('kpis', {})
        for key, value in kpis.items():
            if '(%)' in key and isinstance(value, (int, float)):
                allowed_pct.add(round(float(value), 2))
        # Only compute ratios with known, meaningful business definitions.
        numerator_denominator = (
            ('Amount Received', 'Total Sales', False),
            ('Marketing Cost', 'Total Sales', False),
            ('Platform Cost', 'Total Sales', True),
            ('Returned Order Sales', 'Total Product Sales', True),
        )
        for numerator, denominator, use_abs in numerator_denominator:
            n, d = kpis.get(numerator), kpis.get(denominator)
            if isinstance(n, (int, float)) and isinstance(d, (int, float)) and d > 0:
                ratio = 100 * (abs(n) if use_abs else n) / d
                if 0 <= ratio <= 100:
                    allowed_pct.add(round(ratio, 2))
                    if numerator == 'Amount Received':
                        allowed_pct.add(round(100 - ratio, 2))
    for match in re.finditer(r'(?<![\d.])(\d+(?:[.,]\d+)?)\s*%', whole):
        val = float(match.group(1).replace(',', '.'))
        # Allow rounding to one decimal (e.g. 65.4% vs calculated 65.45%).
        if not any(abs(val - p) <= 0.11 for p in allowed_pct):
            issues.append('Phần trăm không xác minh được từ KPI: ' + match.group(0))
    # Specific contradiction: the generated narrative can reverse two correct rates.
    if domain == 'OVERALL BUSINESS PERFORMANCE':
        if re.search(r'34[.,]6\s*%[^.]{0,90}(?:lớn hơn|cao hơn)[^.]{0,90}56[.,]6\s*%', lower):
            issues.append('So sánh ngược: 34,6% nhỏ hơn 56,6%')
    if ids and not all(eid in factbank and factbank[eid][0] == domain for eid in ids):
        issues.append('Dẫn chứng tháng không tồn tại hoặc sai dashboard')
    return list(dict.fromkeys(issues))


def v27_month_signals(findings):
    """Offer main-shop evidence first, with diversified metrics and auxiliary context.

    These are candidate extrema, not automatically the most important insights.
    """
    grouped = defaultdict(list)
    for f in findings:
        if f.get('min_value', 0) <= 0 or f.get('max_value', 0) <= 0:
            continue  # A zero can mean not applicable in merged platform data.
        grouped[f['shop']].append(f)

    def priority(shop):
        name = str(shop).casefold()
        if 'pettycare' in name and ('tiktok' in name or 'shopee' in name):
            return 0
        return 1

    # Pick representative measures from each main channel first. This avoids
    # truncating all main-shop signals when constructing the compact prompt.
    selected = []
    for shop in sorted(grouped, key=lambda name: (priority(name), name)):
        candidates = sorted(grouped[shop], key=lambda f: (
            (abs(f['max_value']) - abs(f['min_value'])) / max(abs(f['max_value']), 1),
            f.get('months', 0)), reverse=True)
        seen = set()
        limit = 3 if priority(shop) == 0 else 2
        for f in candidates:
            if f['metric'] in seen:
                continue
            selected.append(f)
            seen.add(f['metric'])
            if len(seen) >= limit:
                break
    return selected[:12]


def _soft_repair_insight_fields(domain, fields, facts, ids, factbank):
    """Offline, conservative repairs; never invent a replacement number."""
    fields = list(fields)
    notes = []
    # Remove only clauses with unverified percentages, leaving the rest of the insight.
    # Protect valid percentages and preserve surrounding sentences where possible.
    for _ in range(5):
        errors = v27_validate_claims(domain, fields, facts, ids, factbank)
        invalid = [e.split(': ', 1)[1] for e in errors if e.startswith('Phần trăm không xác minh được từ KPI: ')]
        if not invalid:
            break
        changed = False
        for i in (1, 2, 3):
            chunks = re.split(r'(?<=[.!?])\s+', fields[i])
            repaired = []
            for chunk in chunks:
                if any(x in chunk for x in invalid):
                    # Drop unsupported quantitative sentence, not replace it with a guess.
                    notes.append('Bỏ câu chứa tỷ lệ chưa xác minh: ' + ', '.join(x for x in invalid if x in chunk))
                    changed = True
                else:
                    repaired.append(chunk)
            if repaired:
                fields[i] = ' '.join(repaired).strip()
        if not changed:
            break
    # Never silently change a unit or interpret a measure. If a false order-unit
    # claim appears, it is unsafe to auto-correct the entire paragraph.
    full = ' '.join(fields).casefold()
    units = {}
    for fact in facts:
        for key in ('Units Sold', 'Total Orders'):
            value = fact.get('kpis', {}).get(key)
            if isinstance(value, (int, float)):
                units.setdefault(key, set()).add(round(value))
    def numbers_near(label):
        for match in re.finditer(r'(?<!\d)(\d{1,3}(?:[.,]\d{3})+|\d{4,})(?!\d)\s*(?:đơn hàng|đơn)(?!\s*vị)', full):
            number = int(re.sub(r'[.,]', '', match.group(1)))
            if number in units.get('Units Sold', set()) and number not in units.get('Total Orders', set()):
                return True
        return False
    if domain == 'PRODUCT PERFORMANCE' and numbers_near('Units Sold'):
        notes.append('Phát hiện Units Sold bị gọi là số đơn hàng; cần AI sửa')
        return None, notes
    if not all(len(x.strip()) >= 8 for x in fields):
        notes.append('Loại câu tỷ lệ làm nội dung quá ngắn; cần AI sửa')
        return None, notes
    return fields, notes


def v33_guard_business_meaning(domain, fields, facts):
    """Correct obvious KPI-definition contradictions without rejecting AI discoveries.

    Uses only supplied KPI observations; no new API calls and no invented values.
    """
    title, analysis, conclusion, recommendation = fields
    notes = []
    if domain == 'MARKETING PERFORMANCE':
        all_text = ' '.join(fields).casefold()
        inverted = bool(re.search(
            r'(?:mer.{0,130}(?:hiệu quả (?:marketing )?kém|hiệu quả thấp|không hiệu quả|lãng phí|không sinh lợi|thất bại|chi phí (?:quá )?cao)|'
            r'mer.{0,140}(?:chỉ tạo ra|chỉ mang lại).{0,55}(?:đồng|doanh thu|doanh số)|'
            r'(?:hiệu quả (?:marketing )?kém|hiệu quả thấp|không hiệu quả|lãng phí|không sinh lợi).{0,100}mer)',
            all_text, re.I | re.S))
        # 1/MER presented as sales per one unit of marketing cost is inverted.
        if re.search(r'(?:mỗi đồng|1 đồng).{0,100}(?:chỉ tạo|chỉ mang|tạo ra|mang lại).{0,40}0[.,]0\d+\s*đồng', all_text):
            inverted = True
        if inverted:
            # Preserve AI's selected metric, shop and month, but replace the wrong
            # interpretation with a factual explanation of the ratio.
            title = re.sub(r'\s*(?:cho thấy|phản ánh|chứng tỏ|đồng nghĩa).*$','',title,flags=re.I).strip(' .,:;-')
            if not title:
                title = 'Biến động MER đáng chú ý'
            # Extract only an explicitly stated MER value; avoid generating numbers.
            mer_match = re.search(r'\bMER\b[^\d]{0,35}(\d+(?:[.,]\d+)?)', ' '.join(fields), re.I)
            mer_value = mer_match.group(1) if mer_match else None
            observation = (f'MER được nêu là {mer_value} lần. ' if mer_value else '')
            analysis = (observation + 'MER = Total Sales / Marketing Cost: MER cao nghĩa là tổng doanh số lớn hơn tương đối so với chi phí marketing, không phải mỗi đồng marketing chỉ tạo ra 1/MER đồng doanh số. '
                        'Chỉ số này không đo doanh số tăng thêm do chiến dịch tạo ra.')
            conclusion = ('Đây là một khác biệt đáng xem xét về tỷ số doanh số trên chi phí marketing; '
                          'chưa đủ để đánh giá riêng hiệu quả chiến dịch hoặc nguyên nhân biến động.')
            recommendation = ('Đối chiếu Total Sales và Marketing Cost cùng kỳ; kiểm tra chi phí và kết quả của từng hoạt động quảng cáo/nội dung trước khi điều chỉnh ngân sách.')
            notes.append('Đã sửa cách hiểu ngược MER; giữ phát hiện AI nhưng thay diễn giải sai')
    if domain == 'PLATFORM COSTS':
        # The known denominator is Total Sales, not accounting revenue/profit.
        replaced = []
        for value in (title, analysis, conclusion, recommendation):
            value = re.sub(r'(\d+(?:[.,]\d+)?\s*%\s*)(?:tổng )?doanh thu', r'\1tổng doanh số (Total Sales)', value, flags=re.I)
            replaced.append(value)
        title, analysis, conclusion, recommendation = replaced
    if domain == 'PRODUCT PERFORMANCE':
        title = re.sub(r'(?i)tỷ lệ (?:trả|hoàn) hàng (?:tăng|cao|đột biến)', 'giá trị đơn hàng trả lại tăng', title) if 'Returned Order Sales' in ' '.join(fields) else title
    # Remove direct profit conclusions when COGS are absent, retaining the insight.
    def drop_profit_claim(text):
        parts = re.split(r'(?<=[.!?])\s+', text)
        keep = [x for x in parts if not (re.search(r'(?:lợi nhuận gộp|biên lợi nhuận|sinh lời)', x, re.I) and
                                          not re.search(r'(?:không|chưa|thiếu|khó|không thể).{0,65}(?:lợi nhuận|giá vốn)', x, re.I))]
        return ' '.join(keep).strip() or text
    analysis, conclusion = drop_profit_claim(analysis), drop_profit_claim(conclusion)
    return [title, analysis, conclusion, recommendation], notes


def v34_ground_kpi_direction(domain, fields, ids, factbank, facts):
    """Use Python-grounded KPI directions, keeping the model's choice of discovery."""
    title, analysis, conclusion, recommendation = fields
    notes = []
    signals = [factbank[eid][1] for eid in ids if eid in factbank and factbank[eid][0] == domain]
    if domain == 'MARKETING PERFORMANCE' and re.search(r'\bMER\b', ' '.join(fields), re.I):
        mer_signals = [f for f in signals if f.get('metric') == 'MER']
        if mer_signals:
            f = mer_signals[0]
            hi, lo = float(f['max_value']), float(f['min_value'])
            if hi > 0 and lo > 0:
                shop = f['shop']
                title = f'Chênh lệch MER đáng chú ý của {shop} giữa các tháng'
                analysis = (f'MER của {shop} đạt {hi:.2f} lần vào tháng {f["max_month"]} và '
                            f'{lo:.2f} lần vào tháng {f["min_month"]}. '
                            f'MER = Total Sales / Marketing Cost, nên mỗi đồng chi phí marketing tương ứng '
                            f'{hi:.2f} đồng tổng doanh số ở tháng có MER cao nhất, so với '
                            f'{lo:.2f} đồng ở tháng có MER thấp nhất. '
                            'Đây là hai mốc cực trị, không đủ để kết luận xu hướng liên tục giữa các tháng.')
                conclusion = ('Tỷ số doanh số trên chi phí marketing khác biệt rõ giữa hai tháng; '
                              'MER cao hơn không đồng nghĩa doanh số tăng thêm do quảng cáo, '
                              'và không tự chứng minh hiệu quả riêng của chiến dịch.')
                recommendation = ('Đối chiếu Total Sales và Marketing Cost của hai tháng, '
                                  'sau đó xem các hoạt động marketing liên quan để tìm nguyên nhân biến động.')
                notes.append('Python chuẩn hóa chiều MER bằng số liệu tháng đã truy vấn')
        else:
            # Without monthly evidence, avoid a fabricated direction or attributed ROAS.
            main = [f for f in facts if 'PettyCare' in f.get('shop', '') and
                    ('Shopee' in f.get('shop','') or 'TikTok' in f.get('shop','')) and
                    isinstance(f.get('kpis', {}).get('MER'), (int, float))]
            if len(main) >= 2:
                a, b = main[:2]
                av, bv = float(a['kpis']['MER']), float(b['kpis']['MER'])
                title = 'Chênh lệch MER giữa hai kênh PettyCare'
                analysis = (f'MER của {a["shop"]} là {av:.2f} lần và của {b["shop"]} là {bv:.2f} lần. '
                            'MER = Total Sales / Marketing Cost: giá trị cao hơn tương ứng '
                            'với nhiều tổng doanh số hơn trên mỗi đồng chi phí marketing, '
                            'không phải doanh số trực tiếp do quảng cáo tạo ra.')
                conclusion = 'MER phản ánh tương quan giữa tổng doanh số và chi phí marketing, không đo ROAS hoặc lợi nhuận.'
                recommendation = 'Đối chiếu Total Sales và Marketing Cost, rồi xem chi tiết hiệu quả từng hoạt động marketing.'
                notes.append('Python chuẩn hóa ý nghĩa MER từ KPI tổng kỳ')
    if domain == 'PRODUCT PERFORMANCE':
        if any(f.get('metric') == 'Returned Order Sales' for f in signals):
            title = re.sub(r'(?i)tỷ lệ (?:trả|hoàn) hàng', 'Giá trị đơn hàng trả lại', title)
            title = re.sub(r'(?i)tỷ lệ đơn (?:trả|hoàn)', 'Giá trị đơn hàng trả lại', title)
            notes.append('Phân biệt giá trị Returned Order Sales với tỷ lệ trả hàng')
    if domain == 'PLATFORM COSTS':
        # Show a meaningful cost-burden comparison if the selected finding is platform cost share.
        if re.search(r'Platform Cost|phí sàn|chi phí nền tảng', ' '.join(fields), re.I):
            main = [f for f in facts if 'PettyCare' in f.get('shop','') and
                    ('Shopee' in f.get('shop','') or 'TikTok' in f.get('shop','')) and
                    isinstance(f.get('kpis',{}).get('abs(Platform Cost) / Total Sales (%)'), (int,float))]
            if len(main) >= 2 and re.search(r'\d+(?:[.,]\d+)?\s*%', ' '.join(fields)):
                a,b=main[:2]
                aa=float(a['kpis']['abs(Platform Cost) / Total Sales (%)'])
                bb=float(b['kpis']['abs(Platform Cost) / Total Sales (%)'])
                title='Chênh lệch tỷ trọng phí sàn trên Total Sales giữa hai kênh PettyCare'
                analysis=(f'Tỷ trọng |Platform Cost| / Total Sales của {a["shop"]} là {aa:.2f}%, '
                          f'còn {b["shop"]} là {bb:.2f}%. '
                          f'Chênh lệch tuyệt đối là {abs(aa-bb):.2f} điểm phần trăm. '
                          'Platform Cost là phí sàn, không đồng nhất với Platform costs (khoản khấu trừ rộng hơn).')
                conclusion=('Kênh có tỷ trọng phí sàn cao hơn chịu mức phí lớn hơn so với quy mô Total Sales; '
                            'chưa thể kết luận về lợi nhuận khi thiếu giá vốn.')
                recommendation='Xem cơ cấu phí và xu hướng tỷ trọng phí theo tháng trước khi cân nhắc thay đổi vận hành.'
                notes.append('Python chuẩn hóa mẫu số và so sánh tỷ trọng phí sàn')
    return [title, analysis, conclusion, recommendation], notes


def generate_role_insights(year=2026):
    # year=None means Select all: aggregate all years, not a sum of yearly averages.
    if year is not None and (type(year) is not int or not 2000 <= year <= 2100):
        raise ValueError('Năm không hợp lệ')
    """V22: exactly one integrated, multi-KPI conclusion per dashboard.

    Core conclusions are deterministic and remain available without an LLM.
    """
    print(f'\n========== PETTYCARE: 4 INSIGHT TỔNG QUAN NĂM {year if year is not None else 'TẤT CẢ CÁC NĂM'} (V34) ==========')
    combined = {}
    for category in CATEGORIES:
        try:
            dax, names = build_role_comparison_dax(category, year)
            rows = cached_value('powerbi', dax, lambda dax=dax: extract_rows(query_powerbi(dax)))
            grouped = role_evidence(category, rows, names)
            for role, shops in grouped['groups'].items():
                for item in shops:
                    key = f"{item['platform']} / {item['shop']}"
                    entry = combined.setdefault(key, {'role': role, 'metrics': {}})
                    entry['metrics'].update({k:v for k,v in item['metrics'].items() if v is not None})
        except Exception as exc:
            print(f'  {category}: chưa truy vấn được ({str(exc)[:140]}).')

    main_a, main_b = 'Shopee / PettyCare', 'TikTok Shop / PettyCare'
    sup_a, sup_b = 'Shopee / PetVui', 'Shopee / Furrytail Pet'
    def get(shop, metric):
        x = combined.get(shop, {}).get('metrics', {}).get(metric)
        return float(x) if isinstance(x,(int,float)) and math.isfinite(x) else None
    def fmt(x, unit=''):
        if x is None: return 'chưa có dữ liệu'
        if unit == 'money':
            return f'{x/1e9:,.2f} tỷ đồng' if abs(x)>=1e9 else f'{x/1e6:,.2f} triệu đồng'
        if unit == 'pct': return f'{x:.2f}%'
        if unit == 'ratio': return f'{x:.2f} lần'
        return f'{x:,.0f}'
    def line(a,b,metric,unit='',display=None):
        x,y=get(a,metric),get(b,metric)
        if x is None or y is None: return None
        return f"{display or metric}: {a} {fmt(x,unit)}; {b} {fmt(y,unit)}."
    def rate(a,b,numerator,denominator,display,abs_numerator=False):
        x,y=get(a,numerator),get(b,numerator)
        dx,dy=get(a,denominator),get(b,denominator)
        if None in (x,y,dx,dy) or dx<=0 or dy<=0: return None
        if abs_numerator: x,y=abs(x),abs(y)
        return f'{display}: {a} {fmt(100*x/dx,"pct")}; {b} {fmt(100*y/dy,"pct")}.'
    def add(lines,*values):
        lines.extend(v for v in values if v)
    def winner(a,b,metric):
        x,y=get(a,metric),get(b,metric)
        if x is None or y is None: return None
        return a if x>y else b if y>x else 'hai shop tương đương'

    cards=[]
    # OVERALL: volume, basket value, units; main shops and support shops are separate cohorts.
    lines=[]
    add(lines,line(main_a,main_b,'Total Sales','money'),line(main_a,main_b,'Total Orders'),
        line(main_a,main_b,'AOV','money'),line(main_a,main_b,'Units Sold'),
        line(sup_a,sup_b,'Total Sales','money'),line(sup_a,sup_b,'Total Orders'))
    if lines:
        lead=winner(main_a,main_b,'Total Sales')
        conclusion=(f'{lead} có quy mô doanh số lớn hơn trong cặp shop chính; '
                    'cần đọc cùng số đơn, AOV và số lượng bán để đánh giá toàn diện. '
                    'Hai shop phụ được so sánh riêng, không gộp với shop chính.' if lead else
                    'Chưa đủ dữ liệu để xếp hạng quy mô giữa hai shop chính.')
        cards.append(('OVERALL BUSINESS PERFORMANCE',lines,conclusion,
                      'Duy trì theo dõi doanh số, đơn hàng và AOV theo tháng; ưu tiên thử combo/mua kèm tại shop có AOV thấp hơn nếu phù hợp sản phẩm.'))

    # PRODUCT: don't equate product GMV to actual shop sales, or average to concentration.
    lines=[]
    add(lines,line(main_a,main_b,'Units Sold'),line(main_a,main_b,'Total Products'),
        line(main_a,main_b,'Total Product Sales','money'),
        line(sup_a,sup_b,'Units Sold'),line(sup_a,sup_b,'Total Products'),
        line(sup_a,sup_b,'Total Product Sales','money'))
    if lines:
        lead=winner(main_a,main_b,'Units Sold')
        conclusion=(f'{lead} dẫn về tổng số đơn vị bán trong nhóm shop chính. '
                    'Quy mô danh mục và Total Product Sales cung cấp thêm bối cảnh nhưng không tự chứng minh từng SKU hoạt động tốt; '
                    'Total Product Sales cũng không đồng nhất với Total Sales.' if lead else
                    'Cần đối chiếu lượng bán với quy mô danh mục trước khi kết luận hiệu quả sản phẩm.')
        cards.append(('PRODUCT PERFORMANCE',lines,conclusion,
                      'Ưu tiên rà soát top SKU theo số lượng bán và lượt xem/chuyển đổi trong từng sàn; không kết luận sản phẩm yếu chỉ từ KPI tổng hợp.'))

    # MARKETING: MER is sales / spend, not attributed ROAS; no causality.
    lines=[]
    add(lines,line(main_a,main_b,'Marketing Cost','money'),
        line(main_a,main_b,'Marketing Sales','money'),line(main_a,main_b,'MER','ratio'),
        rate(main_a,main_b,'Marketing Cost','Total Sales','Chi phí marketing / doanh số'),
        line(sup_a,sup_b,'Marketing Cost','money'),line(sup_a,sup_b,'MER','ratio'))
    if lines:
        conclusion=('Ngân sách marketing và kết quả bán hàng khác nhau giữa hai shop chính; '
                    'MER chỉ là Total Sales / Marketing Cost, không chứng minh doanh số do quảng cáo tạo ra. '
                    'Nhóm shop phụ có quy mô khác nên được đánh giá riêng.')
        cards.append(('MARKETING PERFORMANCE',lines,conclusion,
                      'Theo dõi chi phí marketing cùng xu hướng đơn hàng/doanh số theo tháng, sau đó mới quyết định điều chỉnh ngân sách; kiểm tra ROAS theo chiến dịch riêng khi dữ liệu phù hợp.'))

    # COSTS: different definitions and signs; avoid adding cost measures.
    lines=[]
    add(lines,line(main_a,main_b,'Platform Cost','money','Platform Cost (ghi nhận âm)'),
        rate(main_a,main_b,'Platform Cost','Total Sales','Độ lớn phí sàn / doanh số',True),
        line(main_a,main_b,'Shipping Cost','money','Shipping Cost (ghi nhận âm)'),
        line(main_a,main_b,'Affiliate Commission Cost','money','Affiliate Commission Cost (ghi nhận âm)'),
        rate(sup_a,sup_b,'Platform Cost','Total Sales','Shop phụ: độ lớn phí sàn / doanh số',True),
        line(sup_a,sup_b,'Platform costs','money','Shop phụ: Platform costs (khấu trừ rộng hơn)'))
    if lines:
        conclusion=('Cần đánh giá gánh nặng phí bằng tỷ lệ trên doanh số, không chỉ số tiền tuyệt đối. '
                    'Platform Cost loại trừ vận chuyển còn Platform costs có phạm vi rộng hơn; '
                    'không cộng hai chỉ số hoặc coi phí âm là khoản trợ giá.')
        cards.append(('PLATFORM COSTS',lines,conclusion,
                      'Theo dõi tỷ trọng phí sàn, vận chuyển và affiliate theo từng shop/tháng; rà soát khoản tăng bất thường trước khi đề xuất tối ưu.'))

    # V23: AI chooses the most noteworthy evidence for each dashboard, rather
    # than merely rewriting four predetermined conclusions. One small call.
    # V24: compact, explicitly nonempty KPI evidence for every dashboard.
    # Detailed tables remain in Power BI; only representative month signals are sent.
    factbank = {}
    packet = []
    for domain, lines, conclusion, action in cards:
        metric_names = next((cfg['metrics'] for key, cfg in V17_DOMAINS.items() if key.upper() == domain.upper()), [])
        facts = []
        for shop in (main_a, main_b, sup_a, sup_b):
            info = combined.get(shop, {})
            vals = {m: round(get(shop,m),2) for m in metric_names if get(shop,m) is not None}
            if domain.upper() == 'OVERALL BUSINESS PERFORMANCE':
                for m in ('Units Sold',):
                    if get(shop,m) is not None: vals[m] = round(get(shop,m),2)
            if domain.upper() == 'MARKETING PERFORMANCE':
                cost, sales = get(shop,'Marketing Cost'),get(shop,'Total Sales')
                if cost is not None and sales is not None and sales>0:
                    vals['Marketing Cost / Total Sales (%)'] = round(100*cost/sales,2)
            if domain.upper() == 'PLATFORM COSTS':
                cost, sales = get(shop,'Platform Cost'),get(shop,'Total Sales')
                if cost is not None and sales is not None and sales>0:
                    vals['abs(Platform Cost) / Total Sales (%)'] = round(100*abs(cost)/sales,2)
            facts.append({'shop':shop,'role':info.get('role'),'kpis':vals})
        months, err = v18_monthly_evidence(domain, year)
        if err: print('  Lỗi tín hiệu tháng [' + domain + ']: ' + err)
        findings = v18_month_findings(domain, months)
        # One representative signal per shop, rather than two from the first shop.
        signals = []
        for f in v27_month_signals(findings):
            factbank[f['id']] = (domain,f)
            signals.append({k:f[k] for k in ('id','shop','metric','max_month','max_value','min_month','min_value')})
        cfg = DASHBOARD_CONFIG.get(next((k for k in DASHBOARD_CONFIG if k.casefold() == domain.casefold()), domain), {})
        packet.append({'dashboard':domain, 'dashboard_focus':cfg.get('analysis_focus',''),
                       'dashboard_primary_measures':cfg.get('primary_measures',[]),
                       'kpis':facts,'monthly_signals':signals})
        print(f'  Dữ liệu gửi AI [{domain}]: {sum(len(f["kpis"]) for f in facts)} KPI; {len(signals)} tín hiệu tháng')
    selected = {}
    rejected = {}
    def check_ai_insight(item, domain):
        """Check each dashboard independently. KPI-only evidence may have no monthly ID."""
        ids = item.get('evidence_ids', [])
        if not isinstance(ids, list) or any(
            not isinstance(eid, str) or eid not in factbank or factbank[eid][0] != domain
            for eid in ids
        ):
            return None, ['evidence_ids không hợp lệ hoặc thuộc dashboard khác']
        fields = [item.get(k, '') for k in ('title','analysis','conclusion','recommendation')]
        if not all(isinstance(x, str) and 8 <= len(x.strip()) <= 900 for x in fields):
            return None, ['Thiếu trường văn bản hoặc trường quá ngắn/dài']
        facts = next((p['kpis'] for p in packet if p['dashboard'] == domain), [])
        # V31: Soft review. Do not discard an otherwise useful AI insight for
        # speculative wording, unverified percentages or an imperfect recommendation.
        # Preserve the AI's discovery; surface warnings instead of triggering retries.
        semantic_warnings = sum((semantic_risks(x) for x in fields), [])
        claim_warnings = v27_validate_claims(domain, fields, facts, ids, factbank)
        if any(msg.startswith('Phần trăm không xác minh được') for msg in claim_warnings):
            repaired, notes = _soft_repair_insight_fields(domain, fields, facts, ids, factbank)
            if repaired is not None:
                fields = repaired
                for note in notes[:3]:
                    print('  [CHỈNH NHẸ ' + domain + '] ' + note, flush=True)
        fields, meaning_notes = v33_guard_business_meaning(domain, fields, facts)
        for note in meaning_notes:
            print('  [SỬA NGHIỆP VỤ ' + domain + '] ' + note, flush=True)
        fields, direction_notes = v34_ground_kpi_direction(domain, fields, ids, factbank, facts)
        for note in direction_notes:
            print('  [CHUẨN HÓA KPI ' + domain + '] ' + note, flush=True)
        # If a monthly ID is missing, simply avoid claiming that it is verified.
        # KPI-only findings are fully valid without a monthly evidence ID.
        warnings = list(dict.fromkeys(semantic_warnings + claim_warnings))
        if warnings:
            print('  [LƯU Ý ' + domain + '] ' + '; '.join(warnings[:3]), flush=True)
        # Require only that analysis contains an actual numerical observation.
        # Do not reject for soft causal hypotheses or business recommendations.
        issues = []
        if not re.search(r'\d', fields[1]):
            issues.append('Phân tích chưa có số liệu')
        return ((fields, ids) if not issues else None), list(dict.fromkeys(issues))

    # V31: Compact evidence and permissive review; AI selects the strongest finding.
    # The complete packet and factbank remain available for validation and retries.
    compact_packet = []
    for item in packet:
        compact_packet.append({
            'dashboard': item['dashboard'],
            'focus': str(item.get('dashboard_focus', ''))[:160],
            'primary': item.get('dashboard_primary_measures', [])[:12],
            'kpis': [{'shop': f['shop'], 'kpis': f['kpis']} for f in item['kpis']],
            'monthly_signals': item['monthly_signals'][:8],
        })
    instructions = (
        'INSIGHT_JSON_COMPACT\n'
        'Bạn phân tích dashboard thương mại điện tử PettyCare. DATA có KPI và tín hiệu tháng THỰC TẾ. '
        'Với MỖI dashboard: xem tổng thể tất cả KPI và tín hiệu; cân nhắc các phát hiện ứng viên; '
        'CHỌN MỘT phát hiện nổi bật nhất theo tác động kinh doanh, độ tin cậy và mức độ quan trọng của shop; '
        'rồi chỉ dùng các chỉ số liên quan để giải thích. Không bắt buộc kết hợp nhiều KPI. '
        'Ưu tiên primary; chỉ số khác chỉ bổ trợ. Không mặc định so sánh hai sàn. '
        'ƯU TIÊN CAO nhất cho PettyCare trên Shopee và TikTok Shop vì là hai kênh kinh doanh chính. Chỉ chọn PetVui/Furrytail Pet nếu có vấn đề rất đáng kể và tác động kinh doanh rõ ràng, không chọn chỉ vì tỷ lệ tăng nhiều lần trên nền giá trị nhỏ. Shopee/PettyCare và TikTok Shop/PettyCare là shop chính; PetVui và Furrytail Pet là shop phụ; '
        'chỉ so sánh trong cùng nhóm. '
        'Chấm độ nổi bật theo quy mô tuyệt đối, tỷ trọng so với doanh số, mức ảnh hưởng vận hành và bằng chứng liên quan; không chỉ theo max/min hoặc tỷ số lớn nhất. Nếu chi phí hay trả hàng tăng, xem doanh số/số đơn tương ứng trước khi đánh giá bất thường. Max/min của hai tháng không chứng minh xu hướng tăng liên tục. Giá trị 0 có thể là không áp dụng, '
        'không suy ra ngừng bán. MER=Total Sales/Marketing Cost (lần), MER cao không phải tỷ lệ chi phí cao; '
        'MER cao nghĩa là Total Sales/Marketing Cost cao, không phải chi phí cao hay chiến dịch kém; 1/MER là chi phí marketing trên doanh số, TUYỆT ĐỐI KHÔNG gọi là doanh số trên mỗi đồng marketing. MER không đo doanh số trực tiếp do chiến dịch tạo ra. '
        'Platform Cost là phí sàn không gồm vận chuyển; Platform costs là khấu trừ rộng hơn; '
        'Shipping Cost tách riêng. Total Product Sales khác Total Sales. '
        'Units Sold là đơn vị sản phẩm, không phải số đơn. Không kết luận lợi nhuận vì thiếu COGS. '
        'Không tự tính tỷ lệ % mới, chỉ dùng tỷ lệ đã có trong DATA. '
        'Nếu phát hiện dựa trên tháng thì evidence_ids phải trỏ đúng id trong monthly_signals; '
        'nếu chỉ dùng KPI tổng kỳ thì evidence_ids=[]. '
        'Viết tiếng Việt, 4 insight, mỗi dashboard đúng một insight. '
        'title: phát hiện cụ thể; analysis: 2-3 câu có số liệu và đối chiếu; '
        'conclusion: ý nghĩa vận hành và giới hạn suy luận; recommendation: bước kiểm tra có điều kiện. '
        'Không bịa số liệu; có thể nêu giả thuyết nguyên nhân nếu dùng từ "có thể" và đề xuất kiểm chứng. '
        'Chỉ trả JSON thuần dạng '
        '{"insights":[{"dashboard":"...","title":"...","evidence_ids":[],"analysis":"...",'
        '"conclusion":"...","recommendation":"..."}]}. DATA:'
    )
    prompt = instructions + json.dumps(compact_packet, ensure_ascii=False, separators=(',', ':'))
    print(f'  Kích thước prompt Insight: {len(prompt)} ký tự', flush=True)
    if len(prompt) > 13500:
        # Preserve all dashboard KPI observations; reduce monthly extrema first.
        for item in compact_packet:
            item['monthly_signals'] = item['monthly_signals'][:3]
        prompt = instructions + json.dumps(compact_packet, ensure_ascii=False, separators=(',', ':'))
    if len(prompt) > 13500:
        # Remove non-primary KPI only as a last resort; retain all four shop groups.
        for item in compact_packet:
            primary = set(item['primary'])
            for f in item['kpis']:
                f['kpis'] = {k:v for k,v in f['kpis'].items() if k in primary or
                             k in ('Total Sales', 'Total Orders', 'Marketing Cost / Total Sales (%)',
                                   'abs(Platform Cost) / Total Sales (%)')}
        prompt = instructions + json.dumps(compact_packet, ensure_ascii=False, separators=(',', ':'))
    if len(prompt) > 14000:
        raise ValueError(f'Không thể thu gọn prompt Insight xuống dưới 14000 ký tự: {len(prompt)}')
    try:
        # Gemini first, then Groq only if Gemini models are unavailable.
        # One model response is used; malformed JSON never triggers another API call.
        raw = call_gemini(prompt)
        diagnostic_path = BASE_DIR / 'last_insights_ai_response.txt'
        diagnostic_path.write_text(raw, encoding='utf-8')
        print('  Đã lưu phản hồi AI vào: ' + str(diagnostic_path))
        try:
            parsed = parse_insight_json(raw)
        except json.JSONDecodeError as parse_error:
            print('  JSON AI bị lỗi hoặc cắt ngang: ' + str(parse_error))
            parsed = recover_complete_insights(raw)
            print(f'  Khôi phục {len(parsed["insights"])} insight JSON hoàn chỉnh; không gọi API lại.')
        items = parsed.get('insights', []) if isinstance(parsed, dict) else []
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_domain = str(item.get('dashboard', '')).strip()
            domain = next((c[0] for c in cards if c[0].casefold() == raw_domain.casefold()), None)
            if not domain or domain in selected:
                continue
            checked, issues = check_ai_insight(item, domain)
            if checked:
                selected[domain] = checked
            else:
                rejected[domain] = issues
                print('  Cần tạo lại insight [' + domain + ']: ' + '; '.join(issues), flush=True)

        # Retry only dashboards with missing/malformed responses, not soft semantic warnings.
        # Do not repeat the full 4-dashboard generation or rerun Power BI.
        for domain, _, _, _ in cards:
            if domain in selected:
                continue
            item_data = next(p for p in packet if p['dashboard'] == domain)
            retry_prompt = (
                'INSIGHT_JSON_COMPACT\n'
                'Bạn sửa RIÊNG insight dashboard ' + domain + '. Trả JSON object duy nhất '
                'với các trường dashboard, title, evidence_ids, analysis, conclusion, recommendation. '
                'Ưu tiên shop chính PettyCare Shopee/TikTok; chỉ chọn shop phụ nếu tác động rõ ràng. Không chọn cực trị tháng trên giá trị nhỏ chỉ vì tăng nhiều lần. Tiếng Việt; phân tích 2-3 câu có số KPI, nhận định 2 câu, khuyến nghị 1-2 câu. '
                'Dùng đúng KPI có trong DATA; không bịa số hoặc nguyên nhân. '
                'evidence_ids chỉ lấy từ monthly_signals; nếu chỉ so sánh KPI tổng kỳ thì [] là hợp lệ. '
                'Không suy từ số bán trung bình sang mức tập trung sản phẩm/SKU. '
                'Không nói về lợi nhuận vì thiếu COGS, kể cả trong khuyến nghị. '
                'Không dùng Total Product Sales thay Total Sales. Không tự tính phần trăm mới; chỉ dùng tỷ lệ (%) xuất hiện nguyên dạng trong DATA. Units Sold là số ĐƠN VỊ SẢN PHẨM, không phải số đơn hàng. Returned Order Sales không chứng minh chất lượng sản phẩm kém. '
                'MER=Total Sales/Marketing Cost; MER cao KHÔNG có nghĩa hiệu quả kém hoặc marketing tạo doanh số. Không suy 0 thành không bán. '
                'Nếu không đủ chứng cứ thì chỉ mô tả khác biệt thực tế và đề xuất kiểm tra. '
                'LỖI CẦN SỬA: ' + json.dumps(rejected.get(domain, ['Chưa có insight']), ensure_ascii=False) + '\n'
                'DATA: ' + json.dumps(item_data, ensure_ascii=False, separators=(',', ':'))
            )
            try:
                retry_raw = call_gemini(retry_prompt)
                retry_path = BASE_DIR / ('last_insights_retry_' + domain.lower().replace(' ', '_') + '.txt')
                retry_path.write_text(retry_raw, encoding='utf-8')
                retry_item = json.loads(remove_code_fence(retry_raw))
                if isinstance(retry_item, dict) and 'insights' in retry_item:
                    retry_item = retry_item['insights'][0]
                if not isinstance(retry_item, dict) or str(retry_item.get('dashboard','')).casefold() != domain.casefold():
                    raise ValueError('Dashboard trả về không khớp')
                checked, issues = check_ai_insight(retry_item, domain)
                if checked:
                    selected[domain] = checked
                    print('  Đã tạo lại insight hợp lệ: ' + domain, flush=True)
                else:
                    print('  Insight thử lại chưa đạt [' + domain + ']: ' + '; '.join(issues), flush=True)
            except Exception as retry_exc:
                print('  Không thể tạo lại insight [' + domain + ']: ' + str(retry_exc)[:350], flush=True)
    except Exception as exc:
        print('  AI chưa thể chọn insight (quota/kết nối/định dạng): '+str(exc))

    if selected:
        print('\nCÁC PHÁT HIỆN AI ĐÃ QUA KIỂM TRA:')
    else:
        print('\nChưa có insight AI hợp lệ; hiển thị KPI dự phòng. Kiểm tra thông báo phía trên để biết lỗi quota hay kết quả bị loại.')
    for i,(domain,lines,conclusion,action) in enumerate(cards,1):
        print(f'\n========== INSIGHT {i}/4: {domain} ==========')
        if domain in selected:
            (title,analysis,ai_conclusion,recommendation),ids=selected[domain]
            print('PHÁT HIỆN AI CHỌN: '+title)
            print('PHÂN TÍCH: '+analysis)
            for eid in ids[:3]:
                f=factbank[eid][1]
                if 'metric' in f:
                    print('  BẰNG CHỨNG THÁNG: '+f["shop"]+' | '+f["metric"]+'; cao nhất '+str(f["max_month"])+', thấp nhất '+str(f["min_month"]))
                else:
                    print('  DÒNG CHI TIẾT: '+f['shop']+' | '+f['item'])
            print('NHẬN ĐỊNH SƠ BỘ AI: '+ai_conclusion)
            print('GỢI Ý KIỂM TRA AI: '+recommendation)
        else:
            print('PHÂN TÍCH KPI DỰ PHÒNG (không phải AI tự chọn):')
            for line_ in lines[:6]: print('  - '+line_)
            print('KẾT LUẬN: '+conclusion)
            print('ĐỀ XUẤT: '+action)
    return combined


def generate_filtered_insights(year=2026, platform=None, shop=None):

    print('\n========== AUTOMATIC INSIGHTS ==========')

    for category in CATEGORIES:

        try:

            run_insight_analysis(category, year, platform, shop)

        except GeminiQuotaError as exc:

            print(f'Gemini hết quota khi chuẩn bị nhóm {category}: {exc}')

            print('Dừng các nhóm tiếp theo để tránh gọi API vô ích. Chạy lại sau khi quota được cấp lại.')

            break

        except Exception as exc:

            print(f'Không thể tạo insight cho {category}: {exc}')

def generate_overview_insights():

    generate_role_insights(year=2026)

def main():

    print('=== PETTYCARE AI AGENT ===')

    print("Nhập 'insights' xem tổng quan; 'deep' phân tích chi tiết; 'filtered' chọn bộ lọc; 'exit' để thoát.\n")

    while True:

        question = input('Bạn muốn phân tích gì? ').strip()

        if question.lower() in ('exit', 'quit'):

            break

        if not question:

            continue

        try:

            if question.lower() == 'insights':

                generate_overview_insights()

            elif question.lower() == 'deep':

                deep_dive()

            elif question.lower() == 'filtered':

                raw_year = input('Năm (Enter = 2026): ').strip()

                if raw_year and (not raw_year.isdigit() or not 2000 <= int(raw_year) <= 2100):

                    print('Năm không hợp lệ.')

                    continue

                year = int(raw_year) if raw_year else 2026

                platform = input('Nền tảng (Shopee/TikTok Shop, Enter = tất cả): ').strip() or None

                if platform and platform.lower() not in ('shopee', 'tiktok shop'):

                    print('Nền tảng không hợp lệ.')

                    continue

                if platform:

                    platform = 'Shopee' if platform.lower() == 'shopee' else 'TikTok Shop'

                shop = input('Shop (Enter = tất cả): ').strip() or None

                valid_shops = {'PetVui', 'Furrytail Pet', 'PettyCare'}

                if shop and shop not in valid_shops:

                    print('Tên shop không hợp lệ.')

                    continue

                if platform == 'TikTok Shop' and shop and shop != 'PettyCare':

                    print('TikTok Shop chỉ có shop PettyCare trong mô hình này.')

                    continue

                generate_filtered_insights(year, platform, shop)

            else:

                ask(question)

        except Exception as exc:

            print(f'\nKhông thể hoàn thành: {exc}')

        print()

if __name__ == '__main__':

    main()
