# 🎓 Phòng thí nghiệm Ensemble (Student Ensemble Lab)
### Dự báo Học tập Sinh viên & Rủi ro Học tập Sử dụng Bagging, XGBoost, LightGBM và Thực nghiệm Độ lệch–Phương sai

Dự án mini học máy học kỳ 5 hoàn chỉnh, **máy cục bộ trước (local-first), Python + scikit-learn + Streamlit**. Chứa hai tác vụ dự báo, hai kịch bản an toàn chống rò rỉ dữ liệu (leakage-safe), năm họ mô hình, kiểm tra chéo chỉ trên tập huấn luyện, chẩn đoán sai số so sánh, nghiên cứu độ lệch–phương sai và chuẩn hóa, bốn notebook hướng dẫn, và bảng điều khiển web đa trang.

> **Trạng thái tập dữ liệu:** Đã chuyển sang hoàn toàn tập dữ liệu **UCI Student Performance thực tế đã xác minh** (`student-mat.csv`, $N=395$). Tập dữ liệu được xác minh bằng mã hóa đối với kho lưu trữ chính thức của UC Irvine Machine Learning Repository (SHA-256: `e47f9ee225e1...`). Tất cả 20 ống dẫn mô hình và tệp CSV thử nghiệm đã được huấn luyện và đánh giá trên các quan sát thực tế. Các phương án dự phòng dữ liệu tổng hợp lặng đã được loại bỏ hoàn toàn.

## 1) Điều kiện tiên quyết

- Hỗ trợ **Python 3.9, 3.11, hoặc 3.12**. MacBook Air (M1/M2/M3) hoặc Windows/Linux.
- Kết nối internet để cài đặt gói ban đầu.
- Không cần khóa API trả phí, GPU, TensorFlow, **không cần huấn luyện trước thủ công**.
- Khoảng 500 MB dung lượng ổ cứng trống cho môi trường ảo cục bộ.

## 2) Khởi động nhanh trên Mac (Apple Silicon)

Mở **Terminal** và chuyển đến thư mục dự án:

```bash
cd ~/Downloads/student_performance_ensemble_project
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Ứng dụng sẽ mở trong trình duyệt tại **http://localhost:8501**. Gói đã có **mô hình demonstration đã huấn luyện**, vì vậy bảng điều khiển mở ngay sau khi cài đặt gói.

> Nếu `lightgbm` báo lỗi về **libomp.dylib** trên Mac Apple Silicon, hãy cài đặt [Homebrew](https://brew.sh/) nếu cần và chạy `brew install libomp`. Sau đó thử `python -c "import lightgbm; print(lightgbm.__version__)"`.
>
> Nếu `python3` trỏ đến phiên bản không được hỗ trợ, hãy sử dụng `python3.12` cho môi trường ảo thay vào đó. Không sử dụng `sudo pip install` toàn cục.

### Đối lập trên Windows (PowerShell)

```powershell
cd "$HOME\Downloads\student_performance_ensemble_project"
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Nếu PowerShell chặn kích hoạt, hãy sử dụng Command Prompt thay vào đó: `.venv\Scripts\activate.bat`.

## 3) Thay thế mô hình demonstration bằng dữ liệu THỰC (khuyên dùng cho bài nộp)

Sử dụng các lệnh này từ thư mục gốc dự án **sau khi cài đặt các yêu cầu**:

```bash
# 1. Tải xuống các tệp CSV thực của Toán học VÀ Bồ Đào Nha UCI vào data/raw/
python -m src.data --download

# 2. Huấn luyện 20 ống dẫn, với kiểm tra chéo 3 lớp chỉ trên tập huấn luyện và 3 ứng viên tham số/mô hình
python -m src.train --data data/raw/student-mat.csv

# 3. Chạy các thử nghiệm độ lệch–phương sai lặp lại và chuẩn hóa cây/booster
python -m src.experiments --data data/raw/student-mat.csv

# 4. Khởi động bảng điều khiển với kết quả dữ liệu thực
streamlit run app.py
```

Khởi động lại máy chủ Streamlit sau khi huấn luyện lại để làm mới mô hình được cache. Đối với tập dữ liệu Bồ Đào Nha lớn hơn, hãy thay `student-mat.csv` bằng `student-por.csv` trong **cả hai** lệnh huấn luyện. Đ **không** kết hợp hai tập dữ liệu khóa học mù quáng, vì cùng một sinh viên có thể xuất hiện trong cả hai.

### Nếu tải xuống từ UCI thất bại

1. Truy cập https://archive.ics.uci.edu/dataset/320/student+performance
2. Tải xuống và giải nén `student.zip` (thỉnh thoảng nằm bên trong ZIP bên ngoài).
3. Đặt `student-mat.csv` hoặc `student-por.csv` vào `data/raw/`.
4. Chạy các bước 2–4 trên. Các tệp phải giữ định dạng CSV **cách nhau bởi dấu chấm phẩy**.

### Huấn luyện demonstration ngoại tuyến (hoàn toàn tổng hợp)

```bash
python -m src.data --demo
python -m src.train --data data/demo/student-demo-SYNTHETIC.csv --fast
python -m src.experiments --data data/demo/student-demo-SYNTHETIC.csv
streamlit run app.py
```

Cờ `--fast` chạy **một ứng viên/mô hình được quy định trước** với kiểm tra chéo thay vì chọn từ ba ứng viên. Nó lý tưởng cho các kiểm tra hợp lý. Đối với bài thuyết trình, hãy **bỏ qua `--fast`** khi huấn luyện trên dữ liệu UCI.

### Chạy các kiểm tra tự động

Chạy bộ kiểm tra đơn vị và tích hợp tập trung:

```bash
python -m pytest -v
```

### Xác minh sẵn sàng cho giảng viên và chạy artefact hiện tại

Các artefact lịch sử được đóng gói đã được huấn luyện trên tập dữ liệu Toán học UCI đã xác minh và được bảo lưu bằng bằng chứng lưu trữ. Không huấn luyện lại chúng trong quá trình biểu diễn. Chạy xác minh cục bộ hoàn chỉnh trước khi trình bày:

```bash
bash scripts/verify_demo.sh
source .venv/bin/activate
streamlit run app.py
```

`scripts/smoke_inference.py` tải từng trong số 20 ống dẫn lịch sử đáng tin cậy, kiểm tra vân tay SHA-256 của UCI và thực hiện dự báo thực. Bảng điều khiển cần scikit-learn `1.6.1`, XGBoost `2.1.4`, và LightGBM `4.6.0`, phù hợp với các artefact đã xác minh trong kho lưu trữ này.

### Phân handoff mạng nơ-ron Google Colab

**Phòng thí nghiệm Mạng Nơ-ron** cố ý là một trình xem cho đến khi các đầu ra Colab đã xác minh được sao chép vào `colab_exports/`. Nó không hiển thị các chỉ số, biểu đồ, dự báo, hoặc trạng thái đã huấn luyện được phát minh ra của NN. Xuất `experiment_manifest.json` trước, sau đó `nn_history.csv` và `nn_metrics.csv` thực tế; thêm `nn_predictions.csv` để hiển thị ma trận nhầm lẫn giữ ra ngoài. Các quy tắc xác minh và cột chính xác nằm trong [docs/COLAB_CONTRACT.md](docs/COLAB_CONTRACT.md). Sau handoff đó, Codex có thể kiểm tra định dạng mô hình đáng tin cậy và chạy kiểm tra suy luận cục bộ thực trước khi bật dự báo NN.

Tệp `hack_o_week_exports.zip` đã được tích hợp dưới `colab_exports/` dưới dạng xuất kế thừa đã xác minh. Manifest của nó tuyên bố phân chia thực tế của Toán học UCI 316/79 với hạt giống 42; tất cả 20 ống dẫn ensemble và Mạng Nơ-ron NumPy đã vượt qua kiểm tra suy luận cục bộ. Phòng thí nghiệm Mạng Nơ-ron hiển thị lịch sử thực của SGD/Adam, sự so sánh xác thực của chúng, và ma trận nhầm lẫn thực 79 hàng giữ ra ngoài được tạo từ NN đã xuất và artefacts tiền xử lý.

### Kiểm toán và báo cáo dự án hoàn chỉnh trong `docs/`

- [docs/FINAL_AUDIT_REPORT.md](file:///Users/yashkhadgi/Downloads/student_performance_ensemble_project/docs/FINAL_AUDIT_REPORT.md) — Kiểm toán toàn diện theo yêu cầu
- [docs/REAL_DATA_STATUS.md](file:///Users/yashkhadgi/Downloads/student_performance_ensemble_project/docs/REAL_DATA_STATUS.md) — Báo cáo xác minh mã hóa tập dữ liệu UCI chính thức
- [docs/IMPLEMENTATION_LOG.md](file:///Users/yashkhadgi/Downloads/student_performance_ensemble_project/docs/IMPLEMENTATION_LOG.md) — Nhật ký chi tiết về mã và kỹ thuật
- [docs/TEST_RESULTS.md](file:///Users/yashkhadgi/Downloads/student_performance_ensemble_project/docs/TEST_RESULTS.md) — Nhật ký thực thi kiểm tra Pytest và bằng chứng xác thực
- [docs/ML_EXPERIMENT_FINDINGS.md](file:///Users/yashkhadgi/Downloads/student_performance_ensemble_project/docs/ML_EXPERIMENT_FINDINGS.md) — Kết quả nghiên cứu sâu về chương trình giảng dạy Ensembles, Độ lệch–Phương sai, và Chuẩn hóa
- [docs/FINAL_PROJECT_READINESS.md](file:///Users/yashkhadgi/Downloads/student_performance_ensemble_project/docs/FINAL_PROJECT_READINESS.md) — Ma trận hỏi đáp bảo vệ luận văn và đánh giá sẵn sàng
- [docs/NEXT_TASK_READINESS.md](file:///Users/yashkhadgi/Downloads/student_performance_ensemble_project/docs/NEXT_TASK_READINESS.md) — Phéquyệt cuối cùng và các bước tiếp theo tùy chọn

## 4) Các chủ đề chương trình học máy đã triển khai

| Chủ đề | Triển khai hoạt động | Bằng chứng đầu ra |
|---|---|---|
| Underfitting (Học kém) | So sánh độ sâu cây 1 và 2 với cây sâu hơn | `results/bias_variance_depth.csv` và biểu đồ độ sâu |
| Overfitting (Học quá khớp) | Cây không giới hạn, khoảng cách train-vs-validation | Tệp CSV tương tự và biểu đồ Phòng thí nghiệm Học tập |
| Bias–variance tradeoff (Độ đòi Verlust–Phương sai) | Các phân chia 80/20 *phát triển* lặp lại, độ ổn định độ sâu/sai số | Bốn lần lặp lại theo mặc định; không tuyên bố phân tích độ lệch chính xác |
| Bagging | `BaggingRegressor` / `BaggingClassifier` với cây bootstrap | Chỉ số mô hình bagging riêng và dự báo kiểm tra |
| Random Forest | Bootstrap + lấy mẫu tính năng mỗi phân chia | Mô hình RF và so sánh |
| Boosting | `XGBRegressor`, `XGBClassifier`, `LGBMRegressor`, `LGBMClassifier` | Tất cả các mô hình đã được huấn luyện và so sánh |
| Chuẩn hóa | Cây `max_depth`, `min_samples_leaf`, `ccp_alpha`; booster leaf/depth, L1/L2 | `tree_regularization.csv`, `boosting_regularization.csv` |
| Chọn mô hình | Kiểm tra chéo 3 lớp trên 80% dữ liệu huấn luyện | `cv_candidates.csv` |
| Hồi quy | Dự báo `G3` (0 đến 20) | MAE, RMSE, R²; biểu đồ phân tán thực-dự báo |
| Phân loại | Dự báo `G3 < 10` | Precision, recall, F1, ROC-AUC, ma trận nhầm lẫn |
| Giải thích | Tầm quan trọng tính năng cây có nhận thức one-hot | `feature_importance.csv`, trang Giải thích |

### Thiết lập khoa học và rò rỉ dữ liệu

- **Can thiệp sớm** sử dụng tất cả các cột trừ `G1`, `G2`, `G3`.
- **Thông báo điểm** sử dụng `G1` và `G2`, nhưng không bao giờ sử dụng `G3` làm đầu vào.
- Nhãn là: `G3` số cho hồi quy; `1` nếu `G3 < 10`, ngược lại `0` cho phân loại rủi ro.
- Các chỉ mục phân chia **80% huấn luyện / 20% kiểm tra giữ ra ngoài** cùng nhau với hạt giống, phân tầng được sử dụng cho mọi mô hình và kịch bản.
- `ColumnTransformer` và `Pipeline`_fit_ nội suy và mã hóa one-hot *bên trong các lớp huấn luyện*, không phải toàn cục.
- CV chọn ứng viên; tập kiểm tra được báo cáo **chỉ sau khi chọn**. Điều này không phải kiểm tra chéo lồng (nested CV), vì vậy chỉ số chọn mô hình từ CV có thể lạc quan và điểm kiểm tra có độ ồn trên mẫu nhỏ.
- Các thử nghiệm độ lệch–phương sai và chuẩn hóa được giới hạn trong các phân chia bổ sung của tập phát triển.
- Các dải hỗ trợ học tập từ xác suất rủi ro chỉ có tính mô tả và **chưa được đo lường xác suất**.

## 5) Bảng điều khiển Streamlit

**Tổng quan:** Dự án, kích thước dân số, ánh xạ chương trình học, sự khác biệt kịch bản.

**Dự báo Sinh viên:** Hồ sơ học tập giả định; điểm số dự báo và xác suất rủi ro thất bại từ các mô hình đã chọn. Đầu vào chưa được chỉnh sửa được điền bằng giá trị trung vị hoặc phổ biến nhất từ tập dữ liệu huấn luyện; không phải là đánh giá thực.

**So sánh Mô hình:** Chỉ số train/test/CV và thời gian tương thích cho tất cả năm mô hình, ma trận nhầm lẫn, biểu đồ thực/dự báo và ứng viên kiểm tra chéo.

**Phòng thí nghiệm Học tập:** Đường cong độ sâu cây quyết định, so sánh cắt tỉa/kích thước lá, hiệu ứng chuẩn hóa XGBoost so với LightGBM.

**Giải thích:** Tầm quan trọng tính năng dựa trên cây cho tất cả năm thuật toán và so sánh RF/boosting.

**Khám phá Dữ liệu:** Phân phối điểm và lớp, thống kê tóm tắt.

**Phương pháp luận:** Các quy tắc và giới hạn rò rỉ rõ ràng.

## 6) Cấu trúc thư mục

```text
student_performance_ensemble_project/
├── app.py                     # Ứng dụng Streamlit (7 trang)
├── src/
│   ├── data.py                # Tải xuống UCI, xác thực, dự phòng tổng hợp
│   ├── models.py              # 5 nhà máy mô hình + tiền xử lý + cấu hình có thể điều chỉnh
│   ├── train.py               # 20 ống dẫn, chọn CV, chỉ số giữ ra ngoài
│   └── experiments.py         # Độ sâu, phân chia lặp lại, cắt tỉa, chuẩn hóa XGB/LGBM
├── data/
│   ├── raw/                   # Đặt các tệp CSV thực của UCI đã tải xuống tại đây
│   ├── demo/                  # Tệp CSV kiểm tra tổng hợp được đánh dấu rõ ràng
│   └── active_dataset.csv     # Tập dữ liệu chính xác được sử dụng lần cuối trong huấn luyện
├── models/                    # 20 artefact demonstration đã huấn luyện + manifest.json
├── results/                   # CV, chỉ số, dự báo, tầm quan trọng, tệp CSV thử nghiệm
│   └── figures/               # Biểu đồ PNG thử nghiệm đã tạo
├── notebooks/                 # 4 hướng dẫnduc dục có thể tái lập
├── docs/                      # Trích dẫn tập dữ liệu, hướng dẫn báo cáo và hỏi đáp bảo vệ
├── tests/                     # 13 kiểm tra tự động
├── requirements.txt
└── README.md
```

**Notebooks** có thể được chạy từ thư mục gốc dự án bằng `jupyter lab` (JupyterLab đã bao gồm trong requirements). Chúng tham chiếu các kết quả đã lưu để bạn có thể học các khái niệm mà không cần chạy lại mọi mô hình. Các kịch bản huấn luyện vẫn là nguồn thực tế đơn nhất cho việc tạo thử nghiệm.

## 7) Nên nói gì trong buổi bảo vệ luận văn (viva)

> "Chúng tôi đã huấn luyện Cây Quyết định, Bagging, Rừng Ngẫu nhiên, XGBoost và LightGBM trên cùng một phân chia phát triển và kiểm tra giữ ra ngoài. Hai thử nghiệm riêng biệt đánh giá điểm cuối cùng theo số và rủi ro học tập nhị phân. Chúng tôi đo lỗi train/validation cho các độ sâu cây khác nhau để minh họa học kém, học quá khớp, và độ đòi Verlust–Phương sai. Sau đó chúng tôi so sánh cắt tỉa cây và chuẩn hóa boosting kiểu L1/L2, và sử dụng kiểm tra chéo chỉ trên tập huấn luyện để chọn lựa. Kết quả UCI và giới hạn generalized của chúng được báo minh bạch."

## 8) Trích dẫn và đạo đức tập dữ liệu

**Cortez, P. (2008). Student Performance.** UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. Giấy phép tập dữ liệu: **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Nó được lấy từ hai trung học trung học Bồ Đào Nha; nó **không phải** là nghiên cứu về sinh viên đại học Ấn Độ hiện đại. Siêu dữ liệu: https://archive.ics.uci.edu/dataset/320/student+performance.

Đây là một trình trưng bày hỗ trợ giáo dục. Dữ liệu bao gồm các biến dân số và kinh tế - xã hội, và hệ thống có thể nhúng độ tendency. Không sử dụng ứng dụng này cho điểm sinh viên thực, lựa chọn, quyết định hình cách tự động, hay can thiệp mà không cần xem xét quyền riêng tư, xác thực bên ngoài, kiểm tra công bằng và giám sát con người.

## 9) Xử lý sự cố

| Lỗi | Cách sửa |
|---|---|
| `zsh: command not found: streamlit` | Kích hoạt `.venv`, sau đó `pip install -r requirements.txt`, hoặc chạy `python -m streamlit run app.py` |
| `No module named src` | Thực hiện các lệnh từ thư mục gốc chứa `app.py` |
| `libomp.dylib not loaded` | Trên Apple Silicon: `brew install libomp`; mở lại terminal và kích hoạt `.venv` |
| `UCI download failed` | Tải CSV thủ công từ UCI và đặt vào `data/raw/` |
| `model not found` | Chạy `python -m src.train --data ...` và khởi động lại Streamlit |
| `Streamlit port already in use` | `streamlit run app.py --server.port 8502` |
| Tất cả đều nói tổng hợp | Bạn đang sử dụng các mô hình demonstration có sẵn. Huấn luyện trên `data/raw/student-mat.csv` sau đó khởi động lại. |
| Lỗi cài đặt module Python | Sử dụng Python 3.11 hoặc 3.12, nâng cấp pip, sử dụng venv mới |

---

**Không yêu cầu các mô hình foundation đã được huấn luyện trước, cuộc gọi API LLM, hoặc cơ sở dữ liệu bên ngoài.** Huấn luyện hoàn toàn cục bộ và thân thiện với CPU.

## 10) Bản đồ bằng chứng cho giảng viên

| Tuần/chủ đề | Nên trình bày | Mã / bằng chứng thực tế |
|---|---|---|
| 13–14 ensembles | Bagging, Rừng Ngẫu nhiên, XGBoost và LightGBM trên các kịch bản phổ biến | `src/models.py`, `results/model_metrics.csv`, `results/test_predictions.csv` |
| Độ lệch–phương sai / học quá khớp | Lỗi train so với lỗi xác thực phát triển ở nhiều độ sâu cây | `src/experiments.py`, `results/bias_variance_depth.csv` |
| L1/L2 / ràng buộc | Phạt booster và ràng buộc cắt tỉa/lá cây | `results/boosting_regularization.csv`, `results/tree_regularization.csv` |
| Triển khai | Các ống dẫn đã được tuần tự hóa lịch sử và suy luận thực | `app.py`, `models/manifest.json`, `scripts/smoke_inference.py` |
| 15–16 Mạng Nơ-ron NumPy | Perceptron, ReLU/sigmoid, BCE, backprop, SGD so với Adam | Phòng thí nghiệm Mạng Nơ-ron; chờ bằng chứng huấn luyện Colab đã xác minh |

Sử dụng [docs/FACULTY_DEMO.md](docs/FACULTY_DEMO.md) cho trình bày ngắn gọn. Trang **Bằng chứng Chương trình học** của bảng điều khiển trình bày ý nghĩa của từng khái niệm, nơi nó được triển khai, cách nó được đánh giá, tại sao nó hữu ích, và bằng chứng có sẵn.