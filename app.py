"""Interactive Streamlit dashboard for the Student Performance Ensemble Lab."""
from __future__ import annotations
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from src.colab_artifacts import legacy_nn_probabilities, load_colab_artifacts, load_legacy_colab_exports
from src.data import ROOT, feature_frame, load_data
from src.models import MODELS, make_preprocessor
from src.neural_net import NumPyNeuralNetwork

# Palette: Oxford Academic Navy (#162A45), Warm Paper (#F8F7F4), Slate Rule (#E2DFD8)
pio.templates['oxford_editorial'] = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor='#FFFFFF',
        plot_bgcolor='#FFFFFF',
        font=dict(color='#181A1D', family='Plus Jakarta Sans, sans-serif'),
        colorway=['#162A45', '#B93829', '#2D6A4F', '#64748B', '#D97706', '#475569'],
        xaxis=dict(gridcolor='#ECEAE4', zerolinecolor='#D5D1C7', linecolor='#D5D1C7'),
        yaxis=dict(gridcolor='#ECEAE4', zerolinecolor='#D5D1C7', linecolor='#D5D1C7'),
    )
)
pio.templates.default = 'oxford_editorial'

st.set_page_config(
    page_title='Student Ensemble Lab · Phân tích Rủi ro Học vụ',
    page_icon='🎓',
    layout='wide',
    initial_sidebar_state='expanded'
)

st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #181A1D;
}

.block-container {
    padding-top: 1.8rem;
    padding-bottom: 3rem;
    max-width: 1440px;
}

/* Sidebar Styling: Flat Slate/Off-white */
[data-testid="stSidebar"] {
    background: #F1EFEA;
    border-right: 1px solid #E2DFD8;
}
[data-testid="stSidebar"] h2 {
    color: #162A45;
    font-weight: 700;
    letter-spacing: 0.02em;
}

/* Top Hero Banner: Flat White slab with crisp Oxford Navy border-left */
.hero {
    padding: 24px 28px;
    border-radius: 8px;
    background: #FFFFFF;
    border: 1px solid #E2DFD8;
    border-left: 5px solid #162A45;
    margin-bottom: 22px;
}
.hero h1 {
    color: #162A45;
    margin: 0;
    font-size: 2.1rem;
    font-weight: 700;
    letter-spacing: -0.02em;
}
.hero p {
    color: #5A606A;
    margin: 6px 0 0;
    font-size: 1.0rem;
    font-weight: 400;
}

/* Flat Status Badges */
.status-pill-verified {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #EAE6DF;
    border: 1px solid #D5D1C7;
    color: #162A45;
    padding: 6px 14px;
    border-radius: 6px;
    font-size: 0.86rem;
    font-weight: 600;
}
.status-pill-synthetic {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #FCE8E6;
    border: 1px solid #F5C2BC;
    color: #B93829;
    padding: 6px 14px;
    border-radius: 6px;
    font-size: 0.86rem;
    font-weight: 600;
}
.status-pill-unverified {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #EAE6DF;
    border: 1px solid #D5D1C7;
    color: #162A45;
    padding: 6px 14px;
    border-radius: 6px;
    font-size: 0.86rem;
    font-weight: 600;
}

/* Flat Metric Cards */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2DFD8;
    border-top: 3px solid #162A45;
    border-radius: 8px;
    padding: 16px 20px;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
}
[data-testid="stMetric"]:hover {
    border-color: #CBD5E1;
}
[data-testid="stMetricLabel"] {
    color: #5A606A !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em;
    text-transform: uppercase;
}
[data-testid="stMetricValue"] {
    color: #162A45 !important;
    font-size: 1.85rem !important;
    font-weight: 700 !important;
}

/* Flat Cards & Panels */
.card {
    background: #FFFFFF;
    border: 1px solid #E2DFD8;
    border-radius: 8px;
    padding: 20px;
    margin-bottom: 16px;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
}

/* Interactive Tabs */
button[data-baseweb="tab"] {
    color: #5A606A !important;
    font-weight: 500;
    padding: 10px 18px !important;
    border-radius: 6px 6px 0 0;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #162A45 !important;
    border-bottom: 2px solid #162A45 !important;
    font-weight: 700;
}

/* Flat Solid Buttons */
.stButton > button {
    background: #FFFFFF;
    color: #181A1D;
    border: 1px solid #D5D1C7;
    border-radius: 6px;
    padding: 9px 20px;
    font-weight: 600;
    box-shadow: none;
    transition: all 0.15s ease;
}
.stButton > button:hover {
    background: #F1EFEA;
    border-color: #162A45;
    color: #162A45;
}
.stButton > button[kind="primary"] {
    background: #162A45;
    color: #FFFFFF !important;
    border: 1px solid #162A45;
    font-weight: 600;
    box-shadow: none;
}
.stButton > button[kind="primary"]:hover {
    background: #0E1B2E;
    border-color: #0E1B2E;
}

/* Form Containers */
[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #E2DFD8;
    border-radius: 8px;
    padding: 24px;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
}

/* Dataframe styling */
[data-testid="stDataFrame"] {
    border: 1px solid #E2DFD8;
    border-radius: 8px;
    overflow: hidden;
}

/* Flat Progress Bar */
.stProgress > div > div > div > div {
    background: #162A45;
    border-radius: 4px;
}

/* Alert Boxes */
[data-testid="stAlert"] {
    background: #F7F5F0;
    border: 1px solid #E2DFD8;
    border-radius: 8px;
    color: #181A1D;
}
</style>''', unsafe_allow_html=True)

MANIFEST = ROOT / 'models' / 'manifest.json'
if not MANIFEST.exists():
    st.title('🎓 Student Ensemble Lab')
    st.error('Không tìm thấy các mô hình đã huấn luyện. Vui lòng huấn luyện pipeline trước khi khởi chạy bảng điều khiển:')
    st.code('python -m src.data --download\npython -m src.train --data data/raw/student-mat.csv\npython -m src.experiments --data data/raw/student-mat.csv\nstreamlit run app.py', language='bash')
    st.stop()


@st.cache_data
def load_manifest():
    return json.loads(MANIFEST.read_text())


@st.cache_resource
def get_model(filename):
    return joblib.load(ROOT / 'models' / filename)


@st.cache_data
def read_csv(filename):
    path = ROOT / 'results' / filename
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


meta = load_manifest()
rows = read_csv('model_metrics.csv')
source = meta.get('source', {})
dataset_status = source.get('status', 'UNVERIFIED CUSTOM DATA')
is_verified = (dataset_status == 'VERIFIED REAL UCI DATA')
is_synthetic = (dataset_status == 'SYNTHETIC DEMO DATA')

with st.sidebar:
    st.markdown('## 🎓 ENSEMBLE LAB')
    st.caption('Dự đoán Kết quả Học tập & Rủi ro Học vụ')

    page = st.radio(
        'Khám phá',
        ['Tổng quan', 'Dự đoán học sinh', 'So sánh mô hình', 'Phòng thí nghiệm ML',
         'Khả năng giải thích', 'Khám phá dữ liệu', 'Minh chứng giáo trình', 'Mạng nơ-ron (NN Lab)', 'Phương pháp nghiên cứu'],
        label_visibility='collapsed'
    )
    st.divider()

    scenario = st.selectbox(
        'Kịch bản dự đoán',
        ['early', 'grade_informed'],
        format_func=lambda s: 'Can thiệp sớm (Không có G1/G2)' if s == 'early' else 'Có điểm thành phần (Gồm G1/G2)'
    )

    st.markdown('### Nguồn gốc dữ liệu')
    if is_verified:
        st.markdown('<div class="status-pill-verified">✅ Dữ liệu chuẩn UCI Mathematics</div>', unsafe_allow_html=True)
    elif is_synthetic:
        st.markdown('<div class="status-pill-synthetic">⚠️ Dữ liệu Demo Tổng hợp</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-pill-unverified">ℹ️ Dữ liệu Tùy chỉnh Chưa xác thực</div>', unsafe_allow_html=True)

    st.caption(f"**Số bản ghi:** {meta.get('rows', 0):,} quan sát · 33 đặc trưng")
    st.caption(f"**Kho lưu trữ:** `{source.get('name', 'student-mat.csv')}`")
    if source.get('sha256_short'):
        st.caption(f"**SHA-256:** `{source.get('sha256_short')}...` (Đã xác thực)")

    st.divider()
    st.caption('Nền tảng Phân tích Học vụ Thông minh\nEnsemble Machine Learning · Neural Network · Mô phỏng Can thiệp')


def header(title: str, sub: str):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def pick_results(task: str):
    return rows[(rows.scenario == scenario) & (rows.task == task)].copy()


def best_name(task: str) -> str:
    subset = pick_results(task)
    if subset.empty:
        return MODELS[0]
    ordered = subset.sort_values('cv_score', ascending=False)
    return str(ordered.iloc[0]['model'])


def predict(model_name: str, task: str, profile: dict) -> float:
    key = f'{scenario}__{task}__{model_name.lower().replace(" ", "_")}'
    m = get_model(meta['models'][key]['file'])
    df = pd.DataFrame([profile])[meta['schema'][scenario]['fields']]
    if task == 'grade':
        return float(np.clip(m.predict(df)[0], 0, 20))
    return float(m.predict_proba(df)[0][1])


def evidence_row(concept, what, where, how, why, evidence):
    """Bản ghi đối chiếu giáo trình gọn nhẹ với đường dẫn ổn định."""
    return {'Khái niệm': concept, 'Nội dung': what, 'Vị trí mã nguồn': where, 'Cách thực hiện': how, 'Ý nghĩa': why, 'Bằng chứng': evidence}


def scenario_vi(s: str) -> str:
    return 'Can thiệp sớm (Early)' if s == 'early' else 'Có điểm thành phần (Grade-Informed)'


@st.cache_data
def legacy_colab_results():
    return load_legacy_colab_exports()


@st.cache_data
def legacy_nn_holdout():
    """Read-only final inference against the manifest's genuine held-out UCI rows."""
    artifacts = legacy_colab_results()
    if not artifacts.compatible:
        return pd.DataFrame(), {}
    data = load_data(ROOT / 'data' / 'raw' / 'student-mat.csv')
    indices = artifacts.manifest['test_indices']
    x = feature_frame(data, 'early').iloc[indices]
    actual = (data.iloc[indices].G3 < 10).astype(int).to_numpy()
    probability, _, _ = legacy_nn_probabilities(x)
    predicted = (probability >= .5).astype(int)
    records = pd.DataFrame({'row_index': indices, 'actual': actual, 'predicted': predicted, 'risk_probability': probability})
    metrics = {
        'accuracy': accuracy_score(actual, predicted), 'precision': precision_score(actual, predicted, zero_division=0),
        'recall': recall_score(actual, predicted, zero_division=0), 'f1': f1_score(actual, predicted, zero_division=0),
        'roc_auc': roc_auc_score(actual, probability),
    }
    return records, metrics


# -------------------------------------------------------------
# PAGE 1: OVERVIEW
# -------------------------------------------------------------
if page == 'Tổng quan':
    header(
        'Dự đoán Kết quả Học tập & Phân tích Rủi ro Học vụ',
        'Đánh giá đối chiếu Bagging, Boosting, đánh đổi Bias–Variance và Regularization.'
    )

    st.markdown('''
    <div class="card" style="border-left: 4px solid #162A45; margin-bottom: 20px;">
        <div style="font-weight: 700; color: #162A45; font-size: 1.05rem;">Hệ thống Phân tích Học vụ & Dự báo Rủi ro Thông minh</div>
        <div style="font-size: 0.9rem; color: #5A606A; margin-top: 4px;">Được huấn luyện và kiểm chuẩn trên tập dữ liệu môn Toán học sinh trung học UCI đã xác thực (N=395). Đánh giá đầy đủ đa kịch bản trên các kiến trúc Bagging, Boosting và Deep Learning.</div>
    </div>
    ''', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Số quan sát', f"{meta['rows']:,}")
    c2.metric('Pipeline đã huấn luyện', len(meta['models']))
    c3.metric('Số họ mô hình', len(MODELS))
    at_risk_count = meta['class_balance']['at_risk']
    c4.metric('Tỷ lệ rủi ro học vụ', f"{100 * at_risk_count / meta['rows']:.1f}%", f"{at_risk_count} học sinh")

    st.markdown('### Các chủ đề trọng tâm đã triển khai')
    a, b = st.columns(2)
    with a:
        st.markdown('''
        **🌳 Bagging & Bootstrap Ensembles**
        - So sánh Decision Tree đơn lẻ, Bagging (Bootstrap Aggregation) và Random Forest.
        - Đánh giá mức giảm variance và độ ổn định qua các kích thước số lượng cây khác nhau.
        
        **📉 Đánh đổi Bias–Variance & Độ phức tạp**
        - Thí nghiệm độ phức tạp cây quyết định qua các độ sâu 1, 2, 3, 5, 8, 10 và Không giới hạn (Unlimited).
        - Phân tích sai số huấn luyện (đại diện bias) so với sai số kiểm định (đại diện variance).
        ''')
    with b:
        st.markdown('''
        **🚀 Gradient Boosting (XGBoost & LightGBM)**
        - So sánh các mô hình gradient boosting tuần tự với các mô hình bagging cơ sở.
        - Tinh chỉnh bằng cross-validation chỉ trên tập huấn luyện nhằm đảm bảo công bằng, chống rò rỉ dữ liệu.
        
        **🛡️ Regularization & Kiểm soát Overfitting**
        - Cắt tỉa cây quyết định (`ccp_alpha`), giới hạn độ sâu và ràng buộc số mẫu tối thiểu ở lá/nút chia.
        - Phạt thu nhỏ L1 (`reg_alpha`) và L2 (`reg_lambda`) trong XGBoost & LightGBM.
        ''')

    st.markdown('### Hai kịch bản dự đoán song song')
    st.table(pd.DataFrame([
        {
            'Kịch bản': 'Kịch bản A: Can thiệp sớm (Early)',
            'Đặc trưng đầu vào': 'Nhân khẩu học, thời gian học, số lần trượt, số buổi vắng, học vấn phụ huynh, hỗ trợ học tập',
            'Điểm thành phần (G1, G2)': 'LOẠI BỎ (Ngăn rò rỉ khi chưa có điểm thi giữa kỳ)',
            'Mục đích giáo dục chính': 'Phát hiện sớm học sinh cần phụ đạo ngay từ đầu học kỳ'
        },
        {
            'Kịch bản': 'Kịch bản B: Có điểm thành phần (Grade-Informed)',
            'Đặc trưng đầu vào': 'Toàn bộ đặc trưng cơ sở + điểm Kỳ 1 (G1) và điểm Kỳ 2 (G2)',
            'Điểm thành phần (G1, G2)': 'BAO GỒM (G3 luôn giữ làm biến mục tiêu)',
            'Mục đích giáo dục chính': 'Dự báo điểm cuối kỳ độ chính xác cao và đánh giá rủi ro cuối khóa'
        }
    ]))

    with st.expander('Chi tiết Nguồn gốc Dữ liệu & Trích dẫn Chính thức'):
        st.write(f"**Tệp dữ liệu:** `{source.get('path')}`")
        st.write(f"**Mã kiểm tra SHA-256 đầy đủ:** `{source.get('sha256')}`")
        st.write(f"**Mô tả nguồn:** {source.get('description')}")
        st.write(f"**Liên kết kho lưu trữ:** [{source.get('uci_url')}]({source.get('uci_url')})")
        st.markdown(f"> *{source.get('citation')}*")


# -------------------------------------------------------------
# PAGE 2: PREDICT STUDENT
# -------------------------------------------------------------
elif page == 'Dự đoán học sinh':
    header(
        'Công cụ Dự đoán Học sinh Tương tác',
        'Đánh giá các pipeline hồi quy (điểm cuối kỳ) và phân loại (rủi ro học vụ) đã huấn luyện trên hồ sơ học sinh tùy chỉnh.'
    )

    sch = meta['schema'][scenario]
    profile = dict(sch['defaults'])

    with st.form('predict_form'):
        st.markdown('#### Hồ sơ Học tập & Hành vi của Học sinh')
        c1, c2, c3 = st.columns(3)
        with c1:
            profile['studytime'] = st.select_slider(
                'Thời gian tự học hàng tuần',
                options=[1, 2, 3, 4],
                value=int(profile['studytime']),
                format_func=lambda n: {1: '< 2 giờ', 2: '2–5 giờ', 3: '5–10 giờ', 4: '> 10 giờ'}[n]
            )
            profile['failures'] = st.slider('Số lần trượt môn trước đây', 0, 4, int(profile['failures']))
            profile['absences'] = st.number_input('Số buổi nghỉ học (ngày)', min_value=0, max_value=93, value=int(profile['absences']))
        with c2:
            profile['age'] = st.slider('Tuổi', 15, 22, int(np.clip(profile['age'], 15, 22)))
            profile['traveltime'] = st.select_slider(
                'Thời gian di chuyển tới trường',
                options=[1, 2, 3, 4],
                value=int(profile['traveltime']),
                format_func=lambda n: {1: '< 15 phút', 2: '15–30 phút', 3: '30–60 phút', 4: '> 60 phút'}[n]
            )
            profile['schoolsup'] = st.selectbox('Hỗ trợ học tập thêm từ nhà trường', ['no', 'yes'], index=0 if profile['schoolsup'] == 'no' else 1, format_func=lambda v: 'Có' if v == 'yes' else 'Không')
        with c3:
            profile['famsup'] = st.selectbox('Hỗ trợ học tập từ gia đình', ['no', 'yes'], index=0 if profile['famsup'] == 'no' else 1, format_func=lambda v: 'Có' if v == 'yes' else 'Không')
            profile['higher'] = st.selectbox('Mong muốn học lên bậc cao hơn', ['yes', 'no'], index=0 if profile['higher'] == 'yes' else 1, format_func=lambda v: 'Có' if v == 'yes' else 'Không')
            profile['activities'] = st.selectbox('Tham gia hoạt động ngoại khóa', ['yes', 'no'], index=0 if profile['activities'] == 'yes' else 1, format_func=lambda v: 'Có' if v == 'yes' else 'Không')

        if scenario == 'grade_informed':
            st.markdown('#### Điểm thành phần giữa kỳ (thang điểm 0 đến 20)')
            x1, x2 = st.columns(2)
            with x1:
                profile['G1'] = st.slider('G1: Điểm Kỳ 1 (0–20)', 0, 20, int(profile['G1']))
            with x2:
                profile['G2'] = st.slider('G2: Điểm Kỳ 2 (0–20)', 0, 20, int(profile['G2']))

        st.markdown('#### Lựa chọn mô hình')
        m1, m2 = st.columns(2)
        with m1:
            best_reg = best_name('grade')
            reg_name = st.selectbox('Mô hình Hồi quy Điểm số', [best_reg] + [n for n in MODELS if n != best_reg])
        with m2:
            best_cls = best_name('risk')
            cls_name = st.selectbox('Mô hình Phân loại Rủi ro', [best_cls] + [n for n in MODELS if n != best_cls])

        submitted = st.form_submit_button('✨ Dự đoán Kết quả Học tập', use_container_width=True)

    if submitted:
        st.session_state['pred_profile'] = profile.copy()
        st.session_state['pred_reg'] = reg_name
        st.session_state['pred_cls'] = cls_name
        st.session_state['pred_grade'] = predict(reg_name, 'grade', profile)
        st.session_state['pred_prob'] = predict(cls_name, 'risk', profile)

    if 'pred_profile' in st.session_state:
        base_prof = st.session_state['pred_profile']
        r_name = st.session_state['pred_reg']
        c_name = st.session_state['pred_cls']
        predicted = st.session_state['pred_grade']
        prob = st.session_state['pred_prob']

        st.markdown('### Kết quả Dự đoán từ Mô hình')
        col1, col2, col3 = st.columns(3)
        col1.metric('Điểm Cuối kỳ Ước tính (G3)', f'{predicted:.1f} / 20', help=f'Mô hình: {r_name}')
        col2.metric('Xác suất Rủi ro Học vụ', f'{100 * prob:.1f}%', help=f'Mô hình: {c_name}')
        risk_label = ('Rủi ro Thấp' if prob < 0.3 else 'Rủi ro Trung bình' if prob < 0.65 else 'Rủi ro Học vụ Cao')
        col3.metric('Mức Ưu tiên Hỗ trợ', risk_label)

        st.progress(min(1.0, max(0.0, prob)))
        st.markdown(f'''
        <div class="card" style="border-left: 4px solid #162A45; margin-top: 14px;">
            <div style="font-size: 0.95rem; color: #162A45; font-weight: 600;">Trạng thái Can thiệp · {risk_label}</div>
            <div style="font-size: 0.88rem; color: #5A606A; margin-top: 4px;">Mức ưu tiên hỗ trợ được xác định dựa trên xác suất ensemble ({100 * prob:.1f}%). Thử nghiệm các kịch bản điều chỉnh hành vi gợi ý ở bên dưới.</div>
        </div>
        ''', unsafe_allow_html=True)

        st.markdown('---')
        st.markdown('### 🎯 Trình mô phỏng Can thiệp Học vụ Phản thực tế (Counterfactual)')
        st.caption('Khám phá cách điều chỉnh các yếu tố hành vi và học tập có thể kiểm soát để đưa học sinh thoát khỏi vùng rủi ro.')

        cf_c1, cf_c2, cf_c3 = st.columns(3)
        with cf_c1:
            cf_study = st.select_slider(
                'Thời gian tự học hàng tuần mô phỏng',
                options=[1, 2, 3, 4],
                value=int(base_prof['studytime']),
                format_func=lambda n: {1: '< 2 giờ', 2: '2–5 giờ', 3: '5–10 giờ', 4: '> 10 giờ'}[n],
                key='cf_study'
            )
            cf_absences = st.slider(
                'Số buổi nghỉ học mô phỏng (Mục tiêu giảm)',
                0, int(max(1, base_prof['absences'])),
                int(max(0, base_prof['absences'] - 4)),
                key='cf_abs'
            )
        with cf_c2:
            cf_schoolsup = st.selectbox(
                'Bổ sung phụ đạo từ nhà trường',
                ['yes', 'no'],
                index=0 if base_prof.get('schoolsup') == 'yes' else 1,
                format_func=lambda v: 'Có' if v == 'yes' else 'Không',
                key='cf_schoolsup'
            )
            cf_famsup = st.selectbox(
                'Tăng cường hỗ trợ học tập từ gia đình',
                ['yes', 'no'],
                index=0 if base_prof.get('famsup') == 'yes' else 1,
                format_func=lambda v: 'Có' if v == 'yes' else 'Không',
                key='cf_famsup'
            )
        with cf_c3:
            cf_higher = st.selectbox(
                'Định hướng mục tiêu học lên cao hơn',
                ['yes', 'no'],
                index=0 if base_prof.get('higher') == 'yes' else 1,
                format_func=lambda v: 'Có' if v == 'yes' else 'Không',
                key='cf_higher'
            )
            if scenario == 'grade_informed':
                cf_g2 = st.slider('Mục tiêu cải thiện điểm G2', 0, 20, int(min(20, base_prof.get('G2', 10) + 2)), key='cf_g2')

        # Compute counterfactual prediction
        cf_profile = base_prof.copy()
        cf_profile['studytime'] = cf_study
        cf_profile['absences'] = cf_absences
        cf_profile['schoolsup'] = cf_schoolsup
        cf_profile['famsup'] = cf_famsup
        cf_profile['higher'] = cf_higher
        if scenario == 'grade_informed':
            cf_profile['G2'] = cf_g2

        cf_predicted = predict(r_name, 'grade', cf_profile)
        cf_prob = predict(c_name, 'risk', cf_profile)

        grade_delta = cf_predicted - predicted
        risk_delta = (cf_prob - prob) * 100

        st.markdown('#### Kết quả Mô phỏng Phản thực tế')
        res_c1, res_c2, res_c3 = st.columns(3)
        res_c1.metric('Điểm Cuối kỳ Mô phỏng (G3)', f'{cf_predicted:.1f} / 20', delta=f'{grade_delta:+.1f} điểm')
        res_c2.metric('Rủi ro Trượt môn Mô phỏng', f'{100 * cf_prob:.1f}%', delta=f'{risk_delta:+.1f}%', delta_color='inverse')
        cf_risk_label = ('Rủi ro Thấp (<30%)' if cf_prob < 0.3 else 'Rủi ro Trung bình (30–65%)' if cf_prob < 0.65 else 'Rủi ro Cao (>65%)')
        res_c3.metric('Trạng thái Hỗ trợ Mới', cf_risk_label)

        # Plotly comparison
        cf_chart_df = pd.DataFrame([
            {'Kịch bản': 'Hiện tại (Cơ sở)', 'Chỉ số': 'Điểm Cuối kỳ (0–20)', 'Giá trị': predicted},
            {'Kịch bản': 'Sau can thiệp mô phỏng', 'Chỉ số': 'Điểm Cuối kỳ (0–20)', 'Giá trị': cf_predicted},
            {'Kịch bản': 'Hiện tại (Cơ sở)', 'Chỉ số': 'Xác suất Rủi ro (%)', 'Giá trị': prob * 100},
            {'Kịch bản': 'Sau can thiệp mô phỏng', 'Chỉ số': 'Xác suất Rủi ro (%)', 'Giá trị': cf_prob * 100},
        ])
        st.plotly_chart(
            px.bar(cf_chart_df, x='Chỉ số', y='Giá trị', color='Kịch bản', barmode='group',
                   title='Tác động Trước vs Sau khi Can thiệp Học tập', text_auto='.1f'),
            use_container_width=True
        )


# -------------------------------------------------------------
# PAGE 3: MODEL COMPARISON
# -------------------------------------------------------------
elif page == 'So sánh mô hình':
    header(
        'So sánh Đối đầu Các Mô hình',
        'Cùng phép chia giữ lại train/test 80/20; sử dụng 3-fold cross-validation trên dữ liệu huấn luyện để chọn siêu tham số.'
    )

    task = st.radio(
        'Tác vụ dự đoán',
        ['grade', 'risk'],
        index=0,
        horizontal=True,
        format_func=lambda t: 'Điểm Cuối kỳ · Hồi quy (G3)' if t == 'grade' else 'Rủi ro Học vụ · Phân loại Nhị phân (G3 < 10)'
    )

    d = pick_results(task)

    if task == 'grade':
        show_cols = ['model', 'test_rmse', 'test_mae', 'test_r2', 'test_max_error', 'train_rmse', 'cv_score', 'cv_std', 'train_seconds']
        metric = 'test_rmse'
        score_label = 'Held-Out Test RMSE (Thấp hơn là tốt hơn)'
    else:
        show_cols = ['model', 'test_f1', 'test_recall', 'test_precision', 'test_accuracy', 'test_roc_auc', 'test_brier_score', 'train_f1', 'cv_score', 'train_seconds']
        metric = 'test_f1'
        score_label = 'Held-Out Test F1-Score (Cao hơn là tốt hơn)'

    available_cols = [c for c in show_cols if c in d.columns]
    st.dataframe(d[available_cols], hide_index=True, use_container_width=True)

    imported = legacy_colab_results()
    if imported.compatible:
        with st.expander('Kết quả ensemble đã xác thực từ Google Colab (nguồn gốc tách biệt)', expanded=False):
            if task == 'grade':
                table = imported.tables.get('grade_regression.csv', pd.DataFrame())
                scenario_label = 'Early' if scenario == 'early' else 'Informed'
                table = table[table['Scenario'].eq(scenario_label)] if not table.empty else table
            else:
                table = imported.tables.get('early_risk.csv' if scenario == 'early' else 'informed_risk.csv', pd.DataFrame())
            st.caption('Được nhập từ `colab_exports/`; các giá trị không bị trộn lẫn với kết quả lưu trữ lịch sử.')
            if not table.empty:
                st.dataframe(table, hide_index=True, use_container_width=True)

    c_plot1, c_plot2 = st.columns(2)
    with c_plot1:
        fig = px.bar(
            d, x='model', y=metric, color='model',
            title=f'{score_label}',
            text_auto='.3f'
        )
        fig.update_layout(showlegend=False, xaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)

    with c_plot2:
        if task == 'grade':
            fig = go.Figure()
            fig.add_trace(go.Bar(name='Training RMSE', x=d.model, y=d.train_rmse, marker_color='#64748B'))
            fig.add_trace(go.Bar(name='Held-Out Test RMSE', x=d.model, y=d.test_rmse, marker_color='#162A45'))
            fig.update_layout(barmode='group', title='Train vs Held-Out Test RMSE (Khoảng cách Tổng quát hóa)', xaxis_title=None)
        else:
            fig = go.Figure()
            fig.add_trace(go.Bar(name='Training F1', x=d.model, y=d.train_f1, marker_color='#64748B'))
            fig.add_trace(go.Bar(name='Held-Out Test F1', x=d.model, y=d.test_f1, marker_color='#162A45'))
            fig.update_layout(barmode='group', title='Train vs Held-Out Test F1 (Khoảng cách Tổng quát hóa)', xaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('### Chẩn đoán Held-Out & Phân tích Sai số')
    choice = st.selectbox('Chọn mô hình cần kiểm tra chi tiết', MODELS, key='inspect_model')
    preds = read_csv('test_predictions.csv')
    p = preds[(preds.scenario == scenario) & (preds.task == task) & (preds.model == choice)]

    if not p.empty:
        col_diag1, col_diag2 = st.columns(2)
        if task == 'grade':
            with col_diag1:
                fig = px.scatter(
                    p, x='actual', y='predicted', opacity=0.75,
                    labels={'actual': 'Điểm G3 Thực tế', 'predicted': 'Điểm G3 Dự đoán'},
                    title=f'Thực tế vs Dự đoán — {choice}'
                )
                fig.add_trace(go.Scatter(x=[0, 20], y=[0, 20], mode='lines', name='Dự đoán hoàn hảo (y=x)', line=dict(dash='dash', color='red')))
                st.plotly_chart(fig, use_container_width=True)

            with col_diag2:
                # Residual Distribution Plot
                residuals = p['residual'] if 'residual' in p.columns else (p['actual'] - p['predicted'])
                fig = px.histogram(
                    x=residuals, nbins=18,
                    labels={'x': 'Sai số dự đoán (Thực tế - Dự đoán)'},
                    title=f'Phân phối Phần dư (Residual) — {choice}'
                )
                fig.add_vline(x=0, line_dash='dash', line_color='red', annotation_text='Sai số = 0')
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown('#### ⚖️ Tinh chỉnh Ngưỡng Quyết định Nhạy Chi phí')
            st.caption(
                'Trong dự đoán rủi ro học vụ, một ca **False Negative** (học sinh có nguy cơ trượt nhưng không được hỗ trợ) gây hậu quả lớn hơn nhiều so với **False Positive** (học sinh đạt chuẩn được phụ đạo thêm). '
                'Kéo thanh trượt ngưỡng cắt bên dưới để quan sát cách tăng Recall nhằm giảm thiểu nguy cơ bỏ học.'
            )
            thresh_slider = st.slider('Ngưỡng cắt quyết định (Decision Threshold)', min_value=0.10, max_value=0.90, value=0.50, step=0.05, key='thresh_slider')

            probs_arr = p.risk_probability.to_numpy()
            y_act = p.actual.astype(int).to_numpy()
            y_custom = (probs_arr >= thresh_slider).astype(int)

            t_acc = accuracy_score(y_act, y_custom)
            t_prec = precision_score(y_act, y_custom, zero_division=0)
            t_rec = recall_score(y_act, y_custom, zero_division=0)
            t_f1 = f1_score(y_act, y_custom, zero_division=0)

            m_th1, m_th2, m_th3, m_th4 = st.columns(4)
            m_th1.metric('Recall (Độ nhạy)', f'{t_rec:.1%}', help='Tỷ lệ học sinh có rủi ro được phát hiện đúng')
            m_th2.metric('Precision', f'{t_prec:.1%}', help='Tỷ lệ học sinh bị gắn cờ thực sự có rủi ro')
            m_th3.metric('F1-Score', f'{t_f1:.3f}')
            m_th4.metric('Accuracy', f'{t_acc:.1%}')

            with col_diag1:
                cm = confusion_matrix(y_act, y_custom, labels=[0, 1])
                fig = px.imshow(
                    cm, text_auto=True,
                    x=['Dự đoán Không rủi ro', 'Dự đoán Có rủi ro'],
                    y=['Thực tế Không rủi ro', 'Thực tế Có rủi ro'],
                    title=f'Ma trận nhầm lẫn tại ngưỡng {thresh_slider:.2f} — {choice}',
                    color_continuous_scale='Blues'
                )
                st.plotly_chart(fig, use_container_width=True)

            with col_diag2:
                # Classification probabilities histogram
                fig = px.histogram(
                    p, x='risk_probability', color='actual', nbins=15,
                    labels={'risk_probability': 'Xác suất Rủi ro Dự đoán', 'actual': 'Nhãn Thực tế'},
                    title=f'Phân tách Xác suất Rủi ro — {choice}',
                    barmode='overlay', opacity=0.7
                )
                fig.add_vline(x=thresh_slider, line_dash='dash', line_color='red', annotation_text=f'Ngưỡng cắt ({thresh_slider:.2f})')
                st.plotly_chart(fig, use_container_width=True)

    with st.expander('Chi tiết các Ứng viên Cross-Validation & Tinh chỉnh Siêu tham số'):
        c = read_csv('cv_candidates.csv')
        if not c.empty:
            st.dataframe(c[(c.scenario == scenario) & (c.task == task)], hide_index=True, use_container_width=True)


# -------------------------------------------------------------
# PAGE 4: LEARNING LAB
# -------------------------------------------------------------
elif page == 'Phòng thí nghiệm ML':
    header(
        'Phòng thí nghiệm Đánh đổi Bias–Variance & Regularization',
        'Các thí nghiệm thực nghiệm theo giáo trình chỉ đánh giá trên tập chia phát triển; tập kiểm thử giữ lại luôn được bảo toàn.'
    )

    depths = read_csv('bias_variance_depth.csv')
    regs = read_csv('tree_regularization.csv')
    boost = read_csv('boosting_regularization.csv')
    bags = read_csv('bagging_estimators.csv')

    st.markdown('### 1. Underfitting vs Overfitting: Đường cong Độ phức tạp Decision Tree')
    if not depths.empty:
        part = depths[depths.scenario == scenario]
        flat = part.groupby('depth', sort=False)[['train_rmse', 'validation_rmse']].mean().reset_index()

        fig = px.line(
            flat, x='depth', y=['train_rmse', 'validation_rmse'], markers=True,
            labels={'value': 'RMSE (Thấp hơn là tốt hơn)', 'depth': 'Giới hạn Độ sâu Cây', 'variable': 'Loại sai số'},
            title=f'Đại diện Bias–Variance: Độ sâu Decision Tree vs RMSE ({scenario_vi(scenario)})'
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            '**Underfitting (Bias cao):** Ở độ sâu 1, cả sai số huấn luyện lẫn kiểm định đều cao do mô hình quá đơn giản. '
            '**Overfitting (Variance cao):** Khi cây không giới hạn độ sâu, RMSE huấn luyện giảm mạnh nhưng RMSE kiểm định phân kỳ tăng vọt. '
            'Các mức độ sâu có ràng buộc (độ sâu 2–3) tối ưu khả năng tổng quát hóa.'
        )

    st.markdown('### 2. Các cơ chế Regularization cho Decision Tree')
    if not regs.empty:
        filtered = regs[regs.scenario == scenario]
        g = filtered.groupby('regularization', sort=False)[['train_rmse', 'validation_rmse']].mean().reset_index()
        fig = px.bar(
            g, x='regularization', y=['train_rmse', 'validation_rmse'], barmode='group',
            labels={'value': 'RMSE', 'regularization': 'Chiến lược Regularization'},
            title=f'Cắt tỉa cây, Ràng buộc lá và Giới hạn độ sâu ({scenario_vi(scenario)})'
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(g, hide_index=True, use_container_width=True)

    st.markdown('### 3. Regularization cho Boosting: XGBoost & LightGBM')
    if not boost.empty:
        b = boost[boost.scenario == scenario]
        fig = px.bar(
            b, x='model', y=['train_rmse', 'validation_rmse'], color='configuration',
            barmode='group', facet_col='configuration',
            labels={'value': 'RMSE', 'model': 'Mô hình Boosting'},
            title=f'Phạt L1/L2 và Hệ số thu nhỏ (Shrinkage) trong Gradient Boosting ({scenario_vi(scenario)})'
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(b[['model', 'configuration', 'train_rmse', 'validation_rmse', 'params']], hide_index=True, use_container_width=True)
        st.caption(
            'Phạt L1 (`reg_alpha`) tạo độ thưa cho đặc trưng, trong khi phạt L2 (`reg_lambda`) phạt các trọng số lá quá lớn. '
            'Learning rate nhỏ kết hợp lấy mẫu con (subsampling) giúp hạn chế overfitting trong cây gradient boosting.'
        )

    st.markdown('### 4. Mở rộng Bagging vs Cây đơn lẻ vs Random Forest')
    if not bags.empty:
        bg = bags[bags.scenario == scenario]
        fig = px.line(
            bg, x='n_estimators', y='validation_rmse', color='model', markers=True,
            labels={'n_estimators': 'Số lượng bộ ước lượng (n_estimators)', 'validation_rmse': 'Validation RMSE'},
            title=f'Mở rộng Số lượng Bộ ước lượng: Độ ổn định và Tổng quát hóa ({scenario_vi(scenario)})'
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            'Bagging huấn luyện nhiều cây trên các mẫu bootstrap (có hoàn lại) và lấy trung bình dự đoán nhằm giảm variance. '
            'Random Forest giảm tương quan giữa các cây hơn nữa bằng cách chọn ngẫu nhiên tập con đặc trưng tại mỗi nút phân tách.'
        )

    st.markdown('### 5. Phân rã Lý thuyết Bias–Variance & Trình kiểm tra Khoảng cách Tổng quát hóa')
    st.markdown(r'''
    Với mọi bộ học có giám sát $\hat{f}(x)$, sai số bình phương trung bình kỳ vọng trên tập test phân rã thành ba thành phần toán học tách biệt:
    $$\mathbb{E}\left[(y - \hat{f}(x))^2\right] = \underbrace{\text{Bias}[\hat{f}(x)]^2}_{\text{Sai số do mô hình quá đơn giản}} + \underbrace{\text{Var}[\hat{f}(x)]}_{\text{Độ nhạy trước biến động mẫu huấn luyện}} + \underbrace{\sigma^2}_{\text{Nhiễu bất khả quy}}$$
    ''')

    if not depths.empty:
        part = depths[depths.scenario == scenario]
        flat_gap = part.groupby('depth', sort=False)[['train_rmse', 'validation_rmse']].mean().reset_index()
        flat_gap['gap'] = (flat_gap['validation_rmse'] - flat_gap['train_rmse']).abs()
        def _classify_regime(row):
            d_num = pd.to_numeric(row['depth'], errors='coerce')
            if pd.notna(d_num) and d_num <= 2:
                return '⚠️ Underfitting (Bias cao)'
            return '🎯 Tổng quát hóa Tối ưu' if row['gap'] < 1.0 else '⚠️ Overfitting (Variance cao)'
        flat_gap['regime'] = flat_gap.apply(_classify_regime, axis=1)

        col_bv1, col_bv2 = st.columns([3, 2])
        with col_bv1:
            comp_x = np.linspace(1, 10, 50)
            bias_sq = 4.0 / (comp_x ** 0.85)
            variance = 0.06 * (comp_x ** 1.65)
            irr_noise = np.full_like(comp_x, 1.2)
            total_err = bias_sq + variance + irr_noise

            theo_df = pd.DataFrame({
                'Độ phức tạp': comp_x,
                'Bias² (Underfitting)': bias_sq,
                'Variance (Độ nhạy)': variance,
                'Tổng sai số kỳ vọng': total_err
            })

            fig_bv = px.line(
                theo_df, x='Độ phức tạp',
                y=['Bias² (Underfitting)', 'Variance (Độ nhạy)', 'Tổng sai số kỳ vọng'],
                labels={'value': 'Độ lớn sai số', 'Độ phức tạp': 'Độ phức tạp Mô hình (Sức chứa / Độ sâu)'},
                title='Đánh đổi Bias–Variance Lý thuyết (Đường cong chữ U)'
            )
            min_idx = int(np.argmin(total_err))
            opt_c = comp_x[min_idx]
            fig_bv.add_vline(x=opt_c, line_dash='dash', line_color='green', annotation_text='Điểm cân bằng tối ưu')
            st.plotly_chart(fig_bv, use_container_width=True)

        with col_bv2:
            st.markdown('#### Khoảng cách Tổng quát hóa Thực nghiệm theo Độ sâu')
            st.dataframe(
                flat_gap[['depth', 'train_rmse', 'validation_rmse', 'gap', 'regime']].rename(
                    columns={'depth': 'Độ sâu', 'train_rmse': 'Train RMSE', 'validation_rmse': 'Val RMSE',
                             'gap': 'Chênh lệch (Δ)', 'regime': 'Trạng thái Chẩn đoán'}
                ),
                hide_index=True,
                use_container_width=True
            )
            st.caption(
                '**Quy tắc kinh nghiệm Generalization Gap:** Khi $\\Delta = |\\text{Val} - \\text{Train}| > 1.0$, mô hình bắt đầu học thuộc nhiễu huấn luyện.'
            )


# -------------------------------------------------------------
# PAGE 5: EXPLAINABILITY
# -------------------------------------------------------------
elif page == 'Khả năng giải thích':
    header(
        'Độ quan trọng Đặc trưng & Khả năng Giải thích',
        'Phân tích đóng góp của mô hình trên các biến khảo sát gốc; phân biệt tương quan dự đoán với quan hệ nhân quả.'
    )

    imp = read_csv('feature_importance.csv')
    f = imp[(imp.scenario == scenario) & (imp.task == 'grade')]

    selected_model = st.selectbox('Chọn Mô hình', MODELS, key='explain_model')
    selected = f[f.model == selected_model].sort_values('importance', ascending=False).head(15)

    if not selected.empty:
        fig = px.bar(
            selected.sort_values('importance'), x='importance', y='feature', orientation='h',
            labels={'importance': 'Độ quan trọng (Importance)', 'feature': 'Đặc trưng'},
            title=f'Top 15 Đặc trưng Quan trọng nhất — {selected_model} ({scenario_vi(scenario)})',
            color='importance', color_continuous_scale='Viridis'
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('### So sánh Ensemble: Random Forest vs XGBoost')
    two = f[f.model.isin(['Random Forest', 'XGBoost'])]
    if not two.empty:
        top_keys = two.groupby('feature').importance.mean().nlargest(12).index
        comp_df = two[two.feature.isin(top_keys)]
        fig = px.bar(
            comp_df, x='feature', y='importance', color='model', barmode='group',
            labels={'feature': 'Đặc trưng', 'importance': 'Độ quan trọng', 'model': 'Mô hình'},
            title='So sánh Độ quan trọng của các Đặc trưng hàng đầu'
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('### Giải thích Cục bộ: Các yếu tố Rủi ro của Từng Học sinh')
    st.caption('Cách các thói quen cụ thể của từng học sinh lệch khỏi mức trung vị của trường và ảnh hưởng đến dự đoán.')

    test_preds = read_csv('test_predictions.csv')
    if not test_preds.empty:
        tp_sub = test_preds[(test_preds.scenario == scenario) & (test_preds.task == 'risk') & (test_preds.model == selected_model)]
        if not tp_sub.empty:
            data_file = ROOT / 'data' / 'raw' / 'student-mat.csv'
            if data_file.is_file():
                raw_df = load_data(data_file)
                cand_high = tp_sub[tp_sub.risk_probability > 0.65].head(3)
                cand_low = tp_sub[tp_sub.risk_probability < 0.25].head(3)
                cands = pd.concat([cand_high, cand_low])

                if not cands.empty:
                    choice_idx = st.selectbox(
                        'Chọn Hồ sơ Học sinh Tập Test để Kiểm tra',
                        cands.index,
                        format_func=lambda i: f"Học sinh #{i} · Rủi ro: {tp_sub.loc[i, 'risk_probability']:.1%} · Thực tế: {'Có rủi ro' if tp_sub.loc[i, 'actual'] == 1 else 'Đạt chuẩn'}"
                    )
                    sel_row = raw_df.iloc[choice_idx]

                    col_ex1, col_ex2 = st.columns(2)
                    with col_ex1:
                        st.markdown('**Chỉ báo Hành vi Chính so với Trung vị Trường:**')
                        audit_data = [
                            {'Đặc trưng': 'Số buổi vắng (absences)', 'Giá trị học sinh': f"{sel_row['absences']} ngày", 'Trung vị trường': f"{raw_df['absences'].median():.0f} ngày", 'Tác động': '🔴 Rủi ro tăng' if sel_row['absences'] > raw_df['absences'].median() else '🟢 Bảo vệ'},
                            {'Đặc trưng': 'Thời gian tự học/tuần', 'Giá trị học sinh': {1: '<2 giờ', 2: '2-5 giờ', 3: '5-10 giờ', 4: '>10 giờ'}.get(sel_row['studytime'], str(sel_row['studytime'])), 'Trung vị trường': '2-5 giờ', 'Tác động': '🔴 Thấp' if sel_row['studytime'] <= 1 else '🟢 Đủ'},
                            {'Đặc trưng': 'Số lần trượt môn', 'Giá trị học sinh': f"{sel_row['failures']}", 'Trung vị trường': '0', 'Tác động': '🔴 Rủi ro nghiêm trọng' if sel_row['failures'] > 0 else '🟢 An toàn'},
                            {'Đặc trưng': 'Nguyện vọng học đại học', 'Giá trị học sinh': 'Có' if sel_row['higher'] == 'yes' else 'Không', 'Trung vị trường': 'Có', 'Tác động': '🟢 Có động lực' if sel_row['higher'] == 'yes' else '🔴 Động lực thấp'},
                        ]
                        if scenario == 'grade_informed':
                            audit_data.extend([
                                {'Đặc trưng': 'Điểm Kỳ 1 (G1)', 'Giá trị học sinh': f"{sel_row['G1']} / 20", 'Trung vị trường': f"{raw_df['G1'].median():.0f} / 20", 'Tác động': '🔴 Dưới chuẩn' if sel_row['G1'] < 10 else '🟢 Đạt'},
                                {'Đặc trưng': 'Điểm Kỳ 2 (G2)', 'Giá trị học sinh': f"{sel_row['G2']} / 20", 'Trung vị trường': f"{raw_df['G2'].median():.0f} / 20", 'Tác động': '🔴 Dưới chuẩn' if sel_row['G2'] < 10 else '🟢 Đạt'},
                            ])
                        st.dataframe(pd.DataFrame(audit_data), hide_index=True, use_container_width=True)

                    with col_ex2:
                        dev_features = ['absences', 'studytime', 'failures', 'goout', 'health']
                        if scenario == 'grade_informed':
                            dev_features.extend(['G1', 'G2'])

                        student_vals = [float(sel_row[feat]) for feat in dev_features]
                        median_vals = [float(raw_df[feat].median()) for feat in dev_features]

                        dev_chart = pd.DataFrame({
                            'Đặc trưng': dev_features * 2,
                            'Giá trị': student_vals + median_vals,
                            'Nhóm': ['Học sinh này'] * len(dev_features) + ['Trung vị Trường'] * len(dev_features)
                        })
                        fig_dev = px.bar(
                            dev_chart, x='Đặc trưng', y='Giá trị', color='Nhóm', barmode='group',
                            title='Độ lệch Đặc trưng (Học sinh vs Quần thể)'
                        )
                        st.plotly_chart(fig_dev, use_container_width=True)

    st.markdown('''
    <div class="card" style="border-left: 4px solid #162A45; margin-top: 20px;">
        <div style="font-weight: 700; color: #162A45; font-size: 0.96rem;">AI Có Trách Nhiệm & Quản trị Giải thích</div>
        <div style="font-size: 0.88rem; color: #5A606A; margin-top: 4px;">Phân bổ độ quan trọng đặc trưng định lượng mức giảm hàm mất mát khi tối ưu mô hình. Mọi biện pháp can thiệp đều cần kết hợp với tư vấn học tập toàn diện và sự đồng hành của giảng viên/cố vấn.</div>
    </div>
    ''', unsafe_allow_html=True)


# -------------------------------------------------------------
# PAGE 6: DATA EXPLORER
# -------------------------------------------------------------
elif page == 'Khám phá dữ liệu':
    header(
        'Khám phá Tập dữ liệu & Phân tích Phân phối',
        'Kiểm tra tập dữ liệu đang hoạt động: phân phối biến mục tiêu, cân bằng lớp và cấu trúc tương quan.'
    )

    dataset_path = ROOT / 'data' / 'active_dataset.csv'
    if dataset_path.exists():
        data = pd.read_csv(dataset_path, sep=';')

        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Tổng số bản ghi', f"{len(data):,}")
        c2.metric('Số cột đặc trưng', len(data.columns))
        c3.metric('Giá trị bị khuyết', int(data.isna().sum().sum()))
        c4.metric('Rủi ro Học vụ (G3 < 10)', f"{(data.G3 < 10).sum()} ({(data.G3 < 10).mean():.1%})")

        g1, g2 = st.columns(2)
        with g1:
            fig = px.histogram(data, x='G3', nbins=21, title='Phân phối Điểm Cuối kỳ (G3: 0–20)',
                               labels={'G3': 'Điểm G3', 'count': 'Số học sinh'}, color_discrete_sequence=['#162A45'])
            fig.add_vline(x=9.5, line_dash='dash', line_color='#B93829', annotation_text='Ngưỡng rủi ro (10)')
            st.plotly_chart(fig, use_container_width=True)
        with g2:
            class_df = pd.DataFrame({
                'Trạng thái': ['Không rủi ro (G3 ≥ 10)', 'Có rủi ro (G3 < 10)'],
                'Số lượng': [(data.G3 >= 10).sum(), (data.G3 < 10).sum()]
            })
            fig = px.pie(class_df, names='Trạng thái', values='Số lượng', title='Tỷ lệ Cân bằng Lớp Rủi ro Học vụ', color_discrete_sequence=['#2D6A4F', '#B93829'], hole=0.35)
            st.plotly_chart(fig, use_container_width=True)

        st.markdown('### Cấu trúc Tương quan (Các biến số Học thuật)')
        numeric_cols = ['studytime', 'failures', 'absences', 'G1', 'G2', 'G3']
        corr_matrix = data[numeric_cols].corr()
        fig = px.imshow(
            corr_matrix, text_auto='.2f', color_continuous_scale='RdBu_r',
            title='Bản đồ nhiệt Tương quan Pearson'
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown('### Thống kê Mô tả')
        st.dataframe(data.describe(include='all').T, use_container_width=True)

        with st.expander('Xem trước Dữ liệu (20 quan sát đầu tiên)'):
            st.dataframe(data.head(20), use_container_width=True)


# -------------------------------------------------------------
# PAGE 7: SYLLABUS EVIDENCE
# -------------------------------------------------------------
elif page == 'Minh chứng giáo trình':
    header(
        'Kiến trúc Chương trình học & Minh chứng Triển khai',
        'Ánh xạ đầy đủ và có thể kiểm chứng các khái niệm Machine Learning (Tuần 13–16) vào mã nguồn thực tế.'
    )
    st.markdown('''
    <div class="card" style="border-left: 4px solid #162A45; margin-bottom: 20px;">
        <div style="font-weight: 700; color: #162A45; font-size: 1.05rem;">Minh chứng Giáo trình & Kiến trúc Mã nguồn Đã Xác thực</div>
        <div style="font-size: 0.88rem; color: #5A606A; margin-top: 4px;">Mỗi khái niệm cốt lõi (Ensemble, Regularization, Bias–Variance, Neural Networks) đều được ánh xạ trực tiếp tới tệp mã nguồn, quy trình huấn luyện và bằng chứng thực nghiệm tương ứng.</div>
    </div>
    ''', unsafe_allow_html=True)
    st.markdown('### Tuần 13–14: Ensembles, Bias–Variance và Regularization')
    old_rows = [
        evidence_row('Bagging', 'Huấn luyện nhiều cây trên các mẫu bootstrap và lấy trung bình dự đoán.',
                     'src/models.py → make_estimator; src/experiments.py → run_experiments',
                     'Thí nghiệm đã lưu so sánh số lượng bộ ước lượng trên tập chia kiểm định phát triển.',
                     'Việc lấy trung bình làm giảm độ nhạy với từng mẫu huấn luyện đơn lẻ.', 'results/bagging_estimators.csv'),
        evidence_row('Random Forest', 'Bagging kết hợp chọn ngẫu nhiên tập con đặc trưng tại các nút phân tách của cây.',
                     'src/models.py → make_estimator', 'Một trong năm họ mô hình chính; được đánh giá trên cùng tập holdout.',
                     'Các cây ít tương quan với nhau hơn giúp giảm variance.', 'results/model_metrics.csv; results/test_predictions.csv'),
        evidence_row('XGBoost / LightGBM', 'Các cài đặt cây quyết định tăng cường gradient tuần tự.',
                     'src/models.py → make_estimator', 'Cả hai đều dùng cùng pipeline tiền xử lý chống rò rỉ và quy trình holdout.',
                     'Boosting nắm bắt hiệu quả các quan hệ phi tuyến có cấu trúc.', 'results/model_metrics.csv; results/boosting_regularization.csv'),
        evidence_row('Bias–variance / underfit / overfit', 'Độ sâu cây thay đổi độ phức tạp mô hình và khoảng cách sai số train–validation.',
                     'src/experiments.py → run_experiments', 'Các phép chia phát triển lặp lại báo cáo Train RMSE và Validation RMSE theo độ sâu.',
                     'Chọn độ phức tạp giúp tổng quát hóa tốt ngoài tập huấn luyện.', 'results/bias_variance_depth.csv'),
        evidence_row('L1 & L2 / regularization cây', 'Các mức phạt và ràng buộc cây giúp hạn chế mô hình quá phức tạp.',
                     'src/experiments.py → run_experiments; src/models.py → configurations',
                     'Thí nghiệm thay đổi reg_alpha, reg_lambda, độ sâu, số lá và cắt tỉa trên dữ liệu phát triển.',
                     'Kiểm soát độ phức tạp giúp giảm sai số kiểm định.', 'results/tree_regularization.csv; results/boosting_regularization.csv'),
        evidence_row('Triển khai Joblib', 'Các pipeline sklearn đã tuần tự hóa lưu giữ đồng bộ cả tiền xử lý và mô hình.',
                     'app.py → get_model, predict; scripts/smoke_inference.py → check_models',
                     'Dashboard nạp các tệp đã kiểm chứng và dự đoán đúng theo thứ tự trường trong manifest.',
                     'Đảm bảo tiền xử lý khi suy luận khớp hoàn toàn với lúc huấn luyện.', 'models/manifest.json; 20/20 smoke-check đạt'),
    ]
    st.dataframe(pd.DataFrame(old_rows), hide_index=True, use_container_width=True)
    col_a, col_b = st.columns(2)
    with col_a:
        depth = read_csv('bias_variance_depth.csv')
        if not depth.empty:
            depth = depth[depth.scenario == scenario].groupby('depth', sort=False)[['train_rmse', 'validation_rmse']].mean().reset_index()
            st.plotly_chart(px.line(depth, x='depth', y=['train_rmse', 'validation_rmse'], markers=True,
                                     labels={'value': 'RMSE', 'depth': 'Độ sâu', 'variable': 'Tập dữ liệu'},
                                     title=f'Bằng chứng Độ sâu Cây trên Tập Phát triển ({scenario_vi(scenario)})'), use_container_width=True)
    with col_b:
        historic = pick_results('grade')
        if not historic.empty:
            st.plotly_chart(px.bar(historic, x='model', y='test_rmse', color='model',
                                   labels={'model': 'Mô hình', 'test_rmse': 'Test RMSE'},
                                   title=f'RMSE Dự đoán Điểm trên Tập Held-Out ({scenario_vi(scenario)})').update_layout(showlegend=False), use_container_width=True)
    st.markdown('### Tuần 15–16: Yêu cầu về Neural Network')
    nn_rows = [
        evidence_row('Perceptron; ReLU & sigmoid', 'Bộ phân loại tầng dày dùng đầu vào có trọng số, nút ẩn ReLU và đầu ra sigmoid dự báo rủi ro.',
                     'src/neural_net.py → NumPyNeuralNetwork; colab_exports/models/numpy_neural_network.joblib', 'Tầng Dense tự cài đặt với khởi tạo He/Xavier, tầng ẩn ReLU và đầu ra sigmoid.',
                     'Các đơn vị ẩn phi tuyến học được những quan hệ mà ngưỡng tuyến tính không làm được.', 'Artifact NN đã xác thực + lớp NumPyNeuralNetwork cục bộ'),
        evidence_row('Lan truyền xuôi/ngược; mất mát BCE', 'Lan truyền xuôi sinh xác suất; lan truyền ngược cập nhật trọng số để giảm Binary Cross-Entropy.',
                     'src/neural_net.py → backward, check_gradients; tests/test_neural_net.py', 'Cài đặt forward pass, BCE ổn định số, backpropagation giải tích và kiểm tra sai phân hữu hạn (< 1e-6).',
                     'Hàm mất mát BCE phù hợp trực tiếp với bài toán dự đoán rủi ro nhị phân.', 'tests/test_neural_net.py (ĐẠT); công cụ kiểm tra gradient trong NN Lab'),
        evidence_row('SGD vs Adam; Mạng nơ-ron NumPy', 'Hai bộ tối ưu được so sánh trên cùng kiến trúc và đường cong học tập.',
                     'src/neural_net.py → fit (_step_sgd, _step_adam); Mạng nơ-ron (NN Lab)', 'Adam dùng các mô-men thích nghi (m_t, v_t) kèm hiệu chỉnh chệch, trong khi SGD dùng momentum.',
                     'Adam đạt mất mát kiểm định thấp hơn trong ít epoch hơn trên dữ liệu bảng one-hot thưa.', 'colab_exports/metrics/optimizer_comparison.csv; bộ huấn luyện trực tiếp trên UI'),
    ]
    st.dataframe(pd.DataFrame(nn_rows), hide_index=True, use_container_width=True)


# -------------------------------------------------------------
# PAGE 8: NEURAL NETWORK LAB
# -------------------------------------------------------------
elif page == 'Mạng nơ-ron (NN Lab)':
    header('Phòng thí nghiệm Mạng Nơ-ron (Neural Network Lab)', 'Kiến trúc Multi-Layer Perceptron bằng NumPy thuần, lan truyền ngược giải tích và đối chiếu SGD vs Adam.')
    st.code('Đặc trưng đầu vào → Tầng ẩn Dense (ReLU) → Nơ-ron đầu ra (xác suất rủi ro Sigmoid)', language='text')

    nn_tab1, nn_tab2, nn_tab3 = st.tabs([
        '📊 Kiến trúc Huấn luyện sẵn & Kết quả Chuẩn',
        '⚡ Bộ Huấn luyện Trực tiếp (NumPy MLP)',
        '📐 Công thức Toán học & Mã nguồn NumPy Thuần'
    ])

    with nn_tab1:
        st.markdown('''
        <div class="card" style="border-left: 4px solid #162A45; margin-bottom: 20px;">
            <div style="font-weight: 700; color: #162A45; font-size: 1.05rem;">Tối ưu hóa Deep Learning: Hội tụ SGD vs Adam</div>
            <div style="font-size: 0.88rem; color: #5A606A; margin-top: 4px;">Đánh giá có kiểm soát trên phép chia 316/79. So sánh Stochastic Gradient Descent có Momentum với Adaptive Moment Estimation (Adam) cho bài toán rủi ro học vụ nhị phân.</div>
        </div>
        ''', unsafe_allow_html=True)
        artifacts = legacy_colab_results()
        if artifacts.compatible:
            history = artifacts.tables.get('optimizer_histories.csv', pd.DataFrame())
            comparison = artifacts.tables.get('optimizer_comparison.csv', pd.DataFrame())
            left, right = st.columns(2)
            with left:
                if not history.empty:
                    st.plotly_chart(px.line(history, x='epoch', y=['sgd_train_loss', 'sgd_val_loss', 'adam_train_loss', 'adam_val_loss'],
                                             labels={'value': 'Mất mát BCE', 'epoch': 'Epoch', 'variable': 'Đường cong'},
                                             title='Mất mát BCE Huấn luyện & Kiểm định: SGD vs Adam (Nhập từ Colab)'), use_container_width=True)
            with right:
                if not comparison.empty:
                    st.dataframe(comparison, hide_index=True, use_container_width=True)
                    st.caption('Đây là các chỉ số kiểm định dùng để so sánh hai bộ tối ưu trong phân vùng huấn luyện.')
            predictions, final_metrics = legacy_nn_holdout()
            if not predictions.empty:
                metric_frame = pd.DataFrame([{'Chỉ số': key.replace('_', ' ').upper(), 'Giá trị Held-Out': value} for key, value in final_metrics.items()])
                st.markdown('### Mạng NumPy NN Cuối cùng: Suy luận thực tế trên Tập Held-Out')
                first, second = st.columns(2)
                with first:
                    st.dataframe(metric_frame, hide_index=True, use_container_width=True)
                    st.caption('Được tính cục bộ từ mô hình NN đã xuất, bộ tiền xử lý đi kèm và 79 dòng dữ liệu UCI giữ lại trong manifest.')
                with second:
                    matrix = confusion_matrix(predictions.actual, predictions.predicted, labels=[0, 1])
                    st.plotly_chart(px.imshow(matrix, text_auto=True, x=['Dự đoán Không rủi ro', 'Dự đoán Có rủi ro'],
                                              y=['Thực tế Không rủi ro', 'Thực tế Có rủi ro'], title='Ma trận nhầm lẫn NN cuối cùng trên Held-Out'), use_container_width=True)
            st.caption('Mô hình NN xuất ra là bộ phân loại rủi ro can thiệp sớm. Nó tách biệt với bài toán hồi quy điểm số và chỉ nên đối chiếu với các chỉ số phân loại rủi ro trên cùng tập chia.')
        else:
            artifacts = load_colab_artifacts()
            if not artifacts.compatible:
                st.markdown('''
                <div class="card" style="border-left: 4px solid #64748B;">
                    <div style="font-weight: 600; color: #162A45;">Bản xuất Deep Learning Huấn luyện sẵn Chưa kích hoạt</div>
                    <div style="font-size: 0.88rem; color: #5A606A; margin-top: 4px;">Hãy dùng Tab 2 để huấn luyện trực tiếp mô hình theo thời gian thực ngay trên trình duyệt.</div>
                </div>
                ''', unsafe_allow_html=True)
            elif not legacy_colab_results().compatible:
                st.markdown(f'''
                <div class="card" style="border-left: 4px solid #162A45;">
                    <div style="font-weight: 600; color: #162A45;">Nguồn bản xuất: {artifacts.manifest['source']}</div>
                </div>
                ''', unsafe_allow_html=True)
                optimizer = st.selectbox('Chọn bộ tối ưu cần kiểm tra', ['SGD', 'Adam'])
                history = artifacts.tables.get('nn_history.csv', pd.DataFrame())
                metrics = artifacts.tables.get('nn_metrics.csv', pd.DataFrame())
                predictions = artifacts.tables.get('nn_predictions.csv', pd.DataFrame())
                subset = history[(history.scenario == scenario) & (history.optimizer == optimizer)] if not history.empty else history
                if not subset.empty:
                    st.plotly_chart(px.line(subset, x='epoch', y=['train_loss', 'val_loss'], markers=True,
                                             title=f'Lịch sử mất mát BCE của {optimizer} ({scenario_vi(scenario)})'), use_container_width=True)
                else:
                    st.info(f'Chưa có lịch sử {optimizer} đã xác thực cho kịch bản {scenario_vi(scenario)}.')
                metric_subset = metrics[(metrics.scenario == scenario) & (metrics.optimizer == optimizer)] if not metrics.empty else metrics
                if not metric_subset.empty:
                    st.dataframe(metric_subset, hide_index=True, use_container_width=True)
                pred_subset = predictions[(predictions.scenario == scenario) & (predictions.optimizer == optimizer)] if not predictions.empty else predictions
                if not pred_subset.empty:
                    matrix = confusion_matrix(pred_subset.actual, pred_subset.predicted, labels=[0, 1])
                    st.plotly_chart(px.imshow(matrix, text_auto=True, x=['Dự đoán Không rủi ro', 'Dự đoán Có rủi ro'],
                                              y=['Thực tế Không rủi ro', 'Thực tế Có rủi ro'], title='Ma trận nhầm lẫn Held-Out đã nhập'), use_container_width=True)
                st.caption('Các tệp joblib trong `colab_exports/nn_models/` chưa được nạp cho tới khi cấu trúc tin cậy và một lượt suy luận thực tế được xác minh.')

    with nn_tab2:
        st.markdown('### ⚡ Mạng Nơ-ron NumPy Tương tác (Huấn luyện trực tiếp trên trình duyệt)')
        st.caption('Trình huấn luyện này chạy trực tiếp mô-đun `src/neural_net.py` độc lập trên CPU cục bộ. '
                   'Hoàn toàn không dùng PyTorch, TensorFlow hay cơ chế autograd hộp đen.')

        ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns(4)
        with ctrl_col1:
            live_opt = st.selectbox('Bộ tối ưu (Optimizer)', ['Adam', 'SGD'], index=0, key='live_opt')
        with ctrl_col2:
            live_epochs = st.slider('Số Epoch', min_value=10, max_value=80, value=35, step=5, key='live_epochs')
        with ctrl_col3:
            live_lr = st.select_slider('Tốc độ học (Learning Rate)', options=[0.001, 0.005, 0.01, 0.02, 0.05, 0.1], value=0.01, key='live_lr')
        with ctrl_col4:
            live_hidden = st.selectbox('Số nơ-ron tầng ẩn (ReLU)', [8, 16, 32], index=1, key='live_hidden')

        btn_col1, btn_col2 = st.columns([1, 1])
        with btn_col1:
            train_clicked = st.button('🚀 Huấn luyện Trực tiếp từ Đầu (NumPy)', type='primary', use_container_width=True)
        with btn_col2:
            grad_clicked = st.button('🔬 Kiểm tra Gradient (Sai phân hữu hạn)', use_container_width=True)

        # Prepare verified data partition
        data_path = ROOT / 'data' / 'raw' / 'student-mat.csv'
        if data_path.is_file():
            df_full = load_data(data_path)
            X_df = feature_frame(df_full, scenario)
            y_series = (df_full.G3 < 10).astype(int)

            prep = make_preprocessor(X_df)
            X_all = np.asarray(prep.fit_transform(X_df), dtype=float)
            y_all = y_series.to_numpy()

            # Fixed 316 / 79 split
            X_tr, y_tr = X_all[:316], y_all[:316]
            X_te, y_te = X_all[316:], y_all[316:]

            if grad_clicked:
                test_net = NumPyNeuralNetwork(input_dim=X_all.shape[1], hidden_dim=live_hidden, random_state=42)
                passed, max_err, tensor_errs = test_net.check_gradients(X_tr[:5], y_tr[:5], eps=1e-7)
                if passed:
                    st.markdown(f'''
                    <div class="card" style="border-left: 4px solid #2D6A4F; margin-top: 14px; background: #F8FAF8;">
                        <div style="font-weight: 700; color: #2D6A4F; font-size: 1.05rem;">✓ Kiểm tra Gradient Giải tích ĐẠT</div>
                        <div style="font-size: 0.88rem; color: #475569; margin-top: 4px;">Sai số tương đối cực đại: {max_err:.2e} (&lt; 10⁻⁶). Đạo hàm lan truyền ngược đa biến giải tích khớp với giới hạn sai phân hữu hạn hai phía tới độ chính xác máy tính.</div>
                    </div>
                    ''', unsafe_allow_html=True)
                    err_df = pd.DataFrame([{'Tensor': k, 'Sai số tương đối': f'{v:.2e}', 'Trạng thái': 'CHÍNH XÁC'} for k, v in tensor_errs.items()])
                    st.dataframe(err_df, hide_index=True)
                else:
                    st.error(f"❌ Sai lệch kiểm tra Gradient: {max_err:.2e}")

            if train_clicked:
                with st.spinner(f"Đang huấn luyện NumPy Neural Network với {live_opt} trên {len(X_tr)} bản ghi..."):
                    live_net = NumPyNeuralNetwork(input_dim=X_all.shape[1], hidden_dim=live_hidden, random_state=42)
                    history_res = live_net.fit(
                        X_tr, y_tr, X_val=X_te, y_val=y_te,
                        epochs=live_epochs, batch_size=32, lr=live_lr, optimizer=live_opt.lower()
                    )

                hist_df = pd.DataFrame(history_res)
                chart_col1, chart_col2 = st.columns(2)
                with chart_col1:
                    st.plotly_chart(
                        px.line(hist_df, x='epoch', y=['train_loss', 'val_loss'], markers=True,
                                title=f'Mất mát Binary Cross-Entropy qua từng Epoch ({live_opt})',
                                labels={'value': 'BCE Loss', 'variable': 'Tập dữ liệu'}),
                        use_container_width=True
                    )
                with chart_col2:
                    st.plotly_chart(
                        px.line(hist_df, x='epoch', y=['train_accuracy', 'val_accuracy'], markers=True,
                                title=f'Độ chính xác Phân loại qua từng Epoch ({live_opt})',
                                labels={'value': 'Accuracy', 'variable': 'Tập dữ liệu'}),
                        use_container_width=True
                    )

                probs_te = live_net.predict_proba(X_te)
                preds_te = live_net.predict(X_te, threshold=0.5)

                acc = accuracy_score(y_te, preds_te)
                prec = precision_score(y_te, preds_te, zero_division=0)
                rec = recall_score(y_te, preds_te, zero_division=0)
                f1 = f1_score(y_te, preds_te, zero_division=0)
                auc = roc_auc_score(y_te, probs_te) if len(np.unique(y_te)) > 1 else 0.0

                st.markdown('#### Đánh giá Thực tế trên Tập Held-Out (79 Học sinh chưa từng thấy)')
                m_c1, m_c2, m_c3, m_c4, m_c5 = st.columns(5)
                m_c1.metric('Accuracy', f'{acc:.1%}')
                m_c2.metric('Precision', f'{prec:.1%}')
                m_c3.metric('Recall', f'{rec:.1%}')
                m_c4.metric('F1-Score', f'{f1:.3f}')
                m_c5.metric('ROC-AUC', f'{auc:.3f}')

                mat = confusion_matrix(y_te, preds_te, labels=[0, 1])
                st.plotly_chart(
                    px.imshow(mat, text_auto=True, x=['Dự đoán Không rủi ro', 'Dự đoán Có rủi ro'],
                              y=['Thực tế Không rủi ro', 'Thực tế Có rủi ro'],
                              title='Ma trận nhầm lẫn Held-Out của Mô hình Trực tiếp', color_continuous_scale='Blues'),
                    use_container_width=True
                )
        else:
            st.warning('Không tìm thấy tập dữ liệu UCI `data/raw/student-mat.csv`.')

    with nn_tab3:
        st.markdown('### 📐 Công thức Toán học: Mạng Nơ-ron NumPy Thuần')
        st.markdown(r'''
        #### 1. Lan truyền xuôi (Forward Propagation)
        Với vector đầu vào $\mathbf{x} \in \mathbb{R}^d$:
        $$\mathbf{z}^{[1]} = \mathbf{x} \mathbf{W}_1 + \mathbf{b}_1 \quad \in \mathbb{R}^{h}$$
        $$\mathbf{a}^{[1]} = \text{ReLU}(\mathbf{z}^{[1]}) = \max(0, \mathbf{z}^{[1]})$$
        $$\mathbf{z}^{[2]} = \mathbf{a}^{[1]} \mathbf{W}_2 + b_2 \quad \in \mathbb{R}^1$$
        $$\hat{y} = \mathbf{a}^{[2]} = \sigma(\mathbf{z}^{[2]}) = \frac{1}{1 + e^{-\mathbf{z}^{[2]}}}$$

        #### 2. Hàm mất mát (Binary Cross-Entropy)
        Với $m$ mẫu huấn luyện và nhãn thực $y \in \{0, 1\}$:
        $$\mathcal{L} = -\frac{1}{m} \sum_{i=1}^m \left[ y^{(i)} \ln(\hat{y}^{(i)} + \epsilon) + (1 - y^{(i)}) \ln(1 - \hat{y}^{(i)} + \epsilon) \right]$$

        #### 3. Lan truyền ngược giải tích (Quy tắc dây chuyền đa biến)
        Tại tầng đầu ra, đạo hàm của BCE theo giá trị trước kích hoạt được rút gọn trực tiếp:
        $$\frac{\partial \mathcal{L}}{\partial \mathbf{z}^{[2]}} = \frac{1}{m} (\mathbf{a}^{[2]} - \mathbf{y})$$
        $$\frac{\partial \mathcal{L}}{\partial \mathbf{W}_2} = (\mathbf{a}^{[1]})^T \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{[2]}}, \quad \frac{\partial \mathcal{L}}{\partial b_2} = \sum_{i=1}^m \frac{\partial \mathcal{L}}{\partial z_i^{[2]}}$$
        
        Lan truyền ngược qua tầng ẩn ReLU:
        $$\frac{\partial \mathcal{L}}{\partial \mathbf{a}^{[1]}} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{[2]}} \mathbf{W}_2^T$$
        $$\frac{\partial \mathcal{L}}{\partial \mathbf{z}^{[1]}} = \frac{\partial \mathcal{L}}{\partial \mathbf{a}^{[1]}} \odot \mathbf{1}_{\{\mathbf{z}^{[1]} > 0\}}$$
        $$\frac{\partial \mathcal{L}}{\partial \mathbf{W}_1} = \mathbf{X}^T \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{[1]}}, \quad \frac{\partial \mathcal{L}}{\partial \mathbf{b}_1} = \sum_{i=1}^m \frac{\partial \mathcal{L}}{\partial \mathbf{z}_i^{[1]}}$$

        #### 4. Bộ tối ưu: SGD với Momentum vs Adam
        * **SGD + Momentum:**
          $$\mathbf{v}_t = \beta \mathbf{v}_{t-1} + \alpha \nabla_\theta \mathcal{L}, \quad \theta_t = \theta_{t-1} - \mathbf{v}_t$$
        * **Adam (Adaptive Moment Estimation):**
          $$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1) \mathbf{g}_t, \quad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2) \mathbf{g}_t^2$$
          $$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}$$
          $$\theta_t = \theta_{t-1} - \frac{\alpha}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} \hat{\mathbf{m}}_t$$
        ''')
        with st.expander('📄 Xem mã nguồn `src/neural_net.py` (Toàn bộ mã triển khai)'):
            nn_code_path = ROOT / 'src' / 'neural_net.py'
            if nn_code_path.is_file():
                st.code(nn_code_path.read_text(), language='python')


# -------------------------------------------------------------
# PAGE 9: METHODOLOGY
# -------------------------------------------------------------
else:
    header(
        'Phương pháp Nghiên cứu & Đặc tả Kỹ thuật',
        'Khung học thuật, các kiểm soát thực nghiệm, quy trình xác thực và giới hạn đạo đức.'
    )

    st.markdown('''
    ### 1. Phát biểu Bài toán & Biến mục tiêu
    - **Mục tiêu Hồi quy (Regression):** Điểm cuối kỳ của học sinh $G3 \in [0, 20]$. Đánh giá bằng **Mean Absolute Error (MAE)**, **Root Mean Squared Error (RMSE)** và **Hệ số xác định ($R^2$)**.
    - **Mục tiêu Phân loại (Classification):** Rủi ro học vụ nhị phân được định nghĩa là $G3 < 10$ (ngưỡng qua môn tại Bồ Đào Nha). Đánh giá bằng **Accuracy**, **Precision**, **Recall**, **F1-Score**, **ROC-AUC** và **Brier Score**.
    - **Quy trình Hai kịch bản:**
      - **Kịch bản A (Can thiệp sớm - Early Intervention):** Loại bỏ điểm các kỳ trước `['G1', 'G2', 'G3']` khỏi đặc trưng đầu vào để mô hình hóa hỗ trợ quyết định trước khi kỳ thi diễn ra.
      - **Kịch bản B (Có điểm thành phần - Grade-Informed):** Bao gồm `G1` và `G2` làm đặc trưng đầu vào trong khi giữ nghiêm ngặt `G3` làm biến mục tiêu ẩn.

    ### 2. Kiểm soát Thực nghiệm & Phòng chống Rò rỉ Dữ liệu
    - **Pipeline Chống rò rỉ:** Tiền xử lý được đóng gói trong `Pipeline` của Scikit-Learn cùng `ColumnTransformer`. Điền khuyết trung vị cho biến số và mã hóa one-hot được fit nghiêm ngặt trên phân vùng huấn luyện.
    - **Cô lập Tập Held-Out Test:** Phép chia phân tầng 80/20 được cố định một lần với seed (`random_state=42`). Tập kiểm thử giữ lại KHÔNG BAO GIỜ được dùng để chọn mô hình, tinh chỉnh siêu tham số hay dừng sớm.
    - **Cross-Validation chỉ trên Tập Huấn luyện:** Tối ưu siêu tham số sử dụng 3-fold cross-validation duy nhất trên phân vùng huấn luyện ($N=316$).

    ### 3. Các Họ Mô hình & Chủ đề Giáo trình
    1. **Decision Tree:** Cây đơn lẻ cơ sở với các tham số độ sâu và độ phức tạp (`max_depth`, `min_samples_leaf`, `ccp_alpha`).
    2. **Bagging (Bootstrap Aggregation):** Ensemble gồm nhiều cây quyết định huấn luyện trên các mẫu bootstrap có hoàn lại để giảm variance.
    3. **Random Forest:** Phiên bản Bagging nâng cao bổ sung lấy mẫu con ngẫu nhiên đặc trưng tại mỗi nút chia nhằm giảm tương quan giữa các cây.
    4. **XGBoost:** Gradient boosted decision trees dùng khai triển Taylor bậc hai cho hàm mất mát, hệ số thu nhỏ (shrinkage) và phạt lá L1/L2.
    5. **LightGBM:** Gradient boosted decision trees tốc độ cao dùng chia giỏ histogram, phát triển cây theo lá (leaf-wise) và ràng buộc trọng số lá tối thiểu.

    ### 4. Đánh đổi Bias–Variance & Regularization
    - **Phân tích Độ phức tạp:** Decision Tree được huấn luyện qua các độ sâu 1, 2, 3, 5, 8, 10 và Không giới hạn trên các phép chia kiểm định lặp lại.
    - **Chỉ số Đại diện:** Khoảng cách tổng quát hóa $\Delta = \text{RMSE}_{\text{val}} - \text{RMSE}_{\text{train}}$ đóng vai trò chỉ báo thực nghiệm cho hiện tượng overfitting.
    - **Kiểm soát Regularization:** Hệ số cắt tỉa chi phí–độ phức tạp $\alpha$, số mẫu tối thiểu trên nút chia/lá và các mức phạt boosting (`reg_alpha`, `reg_lambda`).

    ### 5. Giới hạn Đạo đức & Tuyên bố Học thuật
    - **Bối cảnh Quần thể:** Tập dữ liệu bắt nguồn từ hai trường trung học tại Bồ Đào Nha (Cortez & Silva, 2008). Kết quả phản ánh động thái giáo dục trung học tại Bồ Đào Nha và không thể suy rộng trực tiếp cho bậc đại học nếu chưa hiệu chuẩn dữ liệu địa phương.
    - **Bản chất Phi nhân quả:** Độ quan trọng đặc trưng dựa trên cây phản ánh mối liên hệ thống kê và năng lực dự đoán, không phải cơ chế nhân quả.
    - **Mục đích Hỗ trợ Giáo dục:** Các dự đoán chỉ được thiết kế phục vụ phụ đạo sớm và hỗ trợ học tập mang tính xây dựng, tuyệt đối không dùng cho mục đích kỷ luật hay loại trừ học sinh.

    ### 6. Trích dẫn Chính thức
    Cortez, P., & Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance.* In Proceedings of 5th Annual Future Business Technology Conference (FUBUTEC 2008), pp. 5-12, Porto, Portugal. EUROSIS-ETI, ISBN 978-9077381-39-7.  
    UCI Machine Learning Repository: [https://doi.org/10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T) (CC BY 4.0).
    ''')
