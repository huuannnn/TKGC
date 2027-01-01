# QUY TẮC THIẾT KẾ, HIỆN THỰC & THỬ NGHIỆM MÔ HÌNH (RELATE - TKGC)

Mọi đề xuất cải tiến, phân tích toán học và hiện thực code trong dự án BẮT BUỘC phải tuân thủ tuyệt đối các quy tắc dưới đây. Bất kỳ giải pháp nào vi phạm dù chỉ một mục đều không được chấp nhận.

## 1. Ràng buộc cứng về Cấu hình & Tính Công bằng (Fairness)
1. **Khóa chặt quy mô biểu diễn:** Giữ cố định `d = 32` (chiều nhúng), `L = 2` (độ dài cửa sổ lịch sử cục bộ), `K = 16` (độ trễ hạt nhân quan hệ toàn cục), `num_same_modes = 128`. Không tăng chiều hay mở rộng cửa sổ để lấy điểm.
2. **Công bằng tuyệt đối trên cửa sổ cục bộ `L = 2`:** Bộ mã hóa đồ thị cục bộ (R-GCN) chỉ được phép quan sát đúng các lát cắt thời gian trong `[t - L, t - 1]` (tức `[G_{t-2}, G_{t-1}]`). Cấm tuyệt đối việc truy xuất lén các snapshot hoạt động cũ hơn ngoài `[t-2, t-1]` theo từng thực thể để đưa vào nhánh cục bộ (vì vi phạm tính công bằng khi so sánh với các baseline TKGC cùng `L = 2`).
3. **Tính nhân quả nghiêm ngặt (`< t`):** Mọi phép cập nhật trạng thái, lịch sử sự kiện, thống kê quan hệ và bước lọc đáp án trong huấn luyện/suy luận phải tuân thủ nhân quả nghiêm ngặt (chỉ dùng dữ liệu ở thời điểm `< t`, không rò rỉ thông tin tại `>= t`).

## 2. Nguyên lý Kiến trúc: Pure Neural Network & Cơ sở Toán học
4. **Zero Heuristics (Không luật tay):** Không dùng các điều kiện `if-else` gán ghép theo dữ liệu, không áp đặt hằng số/ngưỡng cứng như thể đã biết trước quy luật. Mô hình phải tự học được quy luật từ dữ liệu.
5. **Không thêm siêu tham số vô căn cứ:** Không tự ý đưa thêm các hệ số điều chỉnh (`lambda`, `alpha`, `tau`, nhiệt độ, hệ số phạt, trọng số pha trộn thủ công...) nếu không được suy ra trực tiếp và bắt buộc từ cơ sở toán học/hình học.
6. **Không đưa scalar hay thống kê thô làm đầu vào mạng nơ-ron:** Cấm đưa các đại lượng vô hướng hoặc thống kê đếm thô (bậc nút, tần suất xuất hiện, tỷ lệ lặp, khoảng cách thời gian dạng scalar, tổng trọng số...) ghép vào đầu vào của các lớp neural (`nn.Linear` / MLP). Mọi điều biến và cổng phải hoạt động bằng biểu diễn vector trong không gian `R^d` / mặt cầu `S_d`.
7. **Không chồng chất chuẩn hóa (No Stacked Normalizations):** Không xếp chồng nhiều lớp chuẩn hóa (`LayerNorm`, `L2-norm`, `spherical_project`) nối tiếp nhau gây méo hình học, mất biên độ hoặc tắt đạo hàm trên đa tạp cầu `S_d` (`||x||_2 = sqrt(d)`).
8. **Không dùng Attention:** Không tự ý thêm các khối Self-Attention / Multi-Head Attention / Cross-Attention vào mô hình.
9. **Chống Over-engineering & Công thức chắp vá:** Không chắp vá nhiều kỹ thuật/mẹo nhỏ lẻ (`micro-tricks`). Mọi phép toán cộng/trừ/nhân đưa vào kiến trúc phải có ý nghĩa hình học hoặc xác suất rõ ràng, hợp nhất trong một nguyên lý thống nhất thay vì viết công thức ép buộc để đạt mục tiêu cục bộ.

## 3. Tiêu chuẩn Sạch về Khởi tạo, Đạo hàm & Mã nguồn PyTorch
10. **Không khởi tạo bằng 0 (`No Zero-Init Hacks`):** Cấm tự ý dùng `torch.zeros` hoặc `nn.init.zeros_` trên trọng số để "khóa" nhánh mới về bằng baseline lúc đầu huấn luyện.
11. **Không dùng biểu thức giả `* 0.0` (`No Dummy Autograd Touch`):** Cấm tuyệt đối việc cộng tổng các tham số rồi nhân `0.0` để qua mặt kiểm tra gradient. Mọi tham số được khai báo phải thực sự tham gia vào dòng tính toán có nghĩa; nếu dư thừa phải xóa bỏ hoàn toàn.
12. **Chuẩn hóa lớp tuyến tính & Phép toán Out-of-place:**
    - Các lớp `nn.Linear` phải bật `bias=True` và không bóp nghẹt chiều đầu vào dưới `d` (`in_features >= embedding_dim`).
    - Toàn bộ phép toán trong `forward` phải là out-of-place (không dùng `+=`, `*=`, `.add_()`, gán đè slice tại chỗ) để giữ đồ thị autograd an toàn.
    - Không dùng `F.linear` rời rạc trên tensor thô thay cho cấu trúc tham số chuẩn của mô hình.
13. **Không để mã chết / tham số thừa:** Khi thay thế hoặc loại bỏ một cơ chế, phải dọn sạch toàn bộ code, tham số và cấu hình liên quan, không để sót nhánh thừa.

## 4. Hiệu năng (Tốc độ & VRAM)
14. **Vector hóa toàn phần & Không rò rỉ bộ nhớ:**
    - Không dùng vòng lặp Python duyệt qua truy vấn/cực; tránh tách/ghép (`attach/detach`) hoặc cấp phát lặp lại các ma trận lớn `[Q, |V|]` không cần thiết.
    - Không giữ tham chiếu đồ thị tính toán qua các bước/epoch gây phình `Reserved VRAM`. Mọi thay đổi phải bảo toàn tốc độ huấn luyện/suy luận nhanh và mức tiêu thụ VRAM thấp hiện tại.

## 5. Quy trình Nghiên cứu, Thử nghiệm & Thảo luận
15. **Tư duy phản biện khoa học (Devil's Advocate):** Khi thảo luận giả thuyết (của người dùng hoặc của agent), phải phân tích theo hướng **phản biện thẳng thắn**, chỉ ra lỗ hổng toán học, nguy cơ lệch phân phối hoặc đánh đổi ngầm, không hùa theo ủng hộ một chiều và không đập bỏ toàn bộ hướng tiếp cận hiện tại một cách tùy tiện.
16. **Chỉ thử nghiệm trên bản nhỏ & Dừng sau tối đa 2 lần chạy:**
    - Mọi kiểm chứng thực nghiệm ban đầu chỉ được chạy trên tập dữ liệu nhỏ / sub-TKG nhỏ (chạy nhanh), không tự ý chạy benchmark lớn tốn thời gian khi chưa được yêu cầu.
    - **Giới hạn tối đa 2 lần thử nghiệm:** Nếu sau tối đa 2 lần chạy thử nhỏ mà phát hiện lỗi, mâu thuẫn giả thuyết hoặc sự đánh đổi giữa các chế độ (`repeat` vs `inductive / unseen`), BẮT BUỘC **dừng lại ngay**, không sửa repo và không lặp thí nghiệm thử–sai liên tục; phải báo cáo trung thực số liệu và mổ xẻ nguyên nhân để thảo luận trước.

17. **Giới hạn số phương án:** Khi đề xuất giải pháp, chỉ trình bày từ 1 đến 3 phương án tốt nhất.

---

Các hướng dẫn bổ sung bên dưới chỉ áp dụng khi phù hợp với 17 quy tắc bắt buộc ở trên.

# RELATE research guidelines

## Research freedom

Respect the user's constraints for each task. Treat the [current architecture](docs/report.md) as a baseline. Propose simpler or novel alternatives, state a testable hypothesis, and isolate changes where possible. Keep unrelated behavior stable.

## Design defaults

- Learn end to end. Fuse structural, temporal, and historical evidence into representations before a single scoring pass. Keep gradients flowing from prediction loss through the encoder. Avoid Facet and additive corrections to prediction logits. ConvTransE and PredictionNLL are replaceable.
- Prefer learned vector interactions and biased neural layers. Avoid heuristics, embedding concatenation, scalar or summary-statistic input features, redundant normalization, and unjustified hyperparameters. Explain exceptions, such as bias-free maps that preserve zero input.
- For Riemannian operations, check base points, tangency, norms, and degenerate cases.

## Scientific integrity

- Use only history strictly before the target time, including cached and inverse events. Keep target labels out of inference. Select checkpoints on validation data when available.
- Compare identical query populations and filtering rules. Report coverage, missing groups, uncertainty, and reproducibility details. For full evaluations, include filtered MRR, Hits@k, regime counts and metrics, and Macro-MRR.
- Prefer forward tensors. Verify reconstructions numerically. Preserve model state, gradients, and optimizer behavior during diagnostics.
- Write precisely. Distinguish hypotheses, proofs, and observations. Label schematics and disclose sample selection. Never distort measurements.

## Engineering

Follow the [project layout](README.md). Prefer batched operations. Profile GPU synchronization and copies before optimizing. Check output equivalence after refactors and flag checkpoint incompatibilities.

Run relevant tests from the repository root. Use `python3 -m unittest discover -s tests` for the full suite. Check gradients after model changes and restart the kernel for notebook checks. Report what was verified and what remains untested.
