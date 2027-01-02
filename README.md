# RELATE — Dự đoán thực thể trên đồ thị tri thức theo thời gian

RELATE ước lượng phân phối xác suất của thực thể đích cho truy vấn $(s,r,?,t)$ từ các đồ thị đã quan sát trước $t$. Mô hình biểu diễn thực thể và quan hệ trên mặt cầu bán kính $\sqrt d$. Một bộ giải mã song tuyến bảo toàn tọa độ (`SphericalQueryDecoder`) xếp hạng toàn bộ thực thể bằng cùng một bảng biểu diễn ứng viên.

[Notebook thực nghiệm](main.ipynb) dùng YAGO, $d=32$, $L=2$, $K=16$ và tối đa 128 cực trong danh sách chung của Same, Cross và Peer.

## Phương pháp

Các bản [báo cáo](docs/report.md) và [phân tích lý thuyết](docs/METHODOLOGY_CONTRIBUTIONS.md) mô tả kiến trúc trước ROET. Mục 4.2 trong [tài liệu phương pháp và thực nghiệm](docs/contribution.md) trình bày phép truyền bằng chứng hiện tại.

1. **Tiến hóa thực thể.** Hai lớp RGCN xử lý nghiêm ngặt $L=2$ đồ thị cục bộ gần nhất $[G_{t-2},G_{t-1}]$ mà không cuộn trạng thái ngoài cửa sổ hay dùng cơ chế tự chú ý. Mô hình vận chuyển thông điệp từ không gian tiếp tuyến tại cực quan hệ đến không gian tiếp tuyến tại thực thể đích. Cổng chuyển trạng thái, bước truyền theo vai trò đã chuẩn hóa bậc và cổng neo định danh cầu $E^0$ cập nhật bảng thực thể mà không làm các thực thể cùng vai trò co cụm về một điểm.
2. **Động lực quan hệ.** RATK chuyên trách động lực học cấp quan hệ, mã hóa chuỗi sự kiện bằng bốn toán tử Short, Long, Burst và Periodic để xác định trạng thái quan hệ $R_r(t)$, vận tốc dịch chuyển $\Delta R_r$ và trọng số theo độ trễ $K_r(\tau)$.
3. **Bằng chứng lịch sử & Phân phối đối tượng LSO hợp nhất.** Module 3 dùng chung một biểu diễn tương tác cặp truy vấn $p_q$ và một phân phối đối tượng loại trừ chủ thể (LSO) $\mu_r^{(-s)}$ duy nhất cho cả điều chỉnh tiếp tuyến quan hệ đã đổi khung $b_q=\Pi_{R_r(t)}(L_F(\tilde r_q^E))$ lẫn dải vai trò quy nạp $(\tilde r_q,\tilde r_q^E)$. [ROET](roet.py) dùng toán tử truyền trực giao thuận nghịch bộ nhớ $\mathcal O(1)$ (không cần tái tính toán `checkpoint` trong `backward`) để truyền bằng chứng từ đích về chủ thể qua một, hai hoặc ba cạnh.
4. **Dự đoán.** Module 3 đưa toàn bộ ứng viên trong $\mathcal U_q$ vào `SphericalQueryDecoder` mà không cắt ngọn Hard Top-K hay zero hóa cực đuôi. Phân phối nội bộ hồ cực lịch sử giữ nguyên $\alpha_{q,h}=\operatorname{softmax}_h(\xi_{q,h})>0$ kết hợp định tuyến sinh tồn tự trọng số Rényi-2 $\bar\Xi_{q,H}=\operatorname{LSE}(2\xi_q)-\operatorname{LSE}(\xi_q)$ (giữ sống $100\%$ gradient hậu nghiệm trên `new_tail`, bảo toàn đa đích `1-to-N`, bất biến bội số và chống kéo đuôi âm trên `cross_relation`). Mỗi cực lịch sử được tâm hóa thuần khiết tại định danh cầu $E_{o_h}^*\in\mathcal S_d$ ($z_{o_h}^{\rm pole}=\phi_+(\kappa_{\rm ref}+L_{\kappa,{\rm sh}}(E_{o_h}^*))\odot E_{o_h}^*$) trong khi ngữ cảnh–bằng chứng cấp cặp điều khiển năng lượng $\xi_{q,h}$, cho phép phân rã đại số chính xác hằng số chuẩn hóa log-partition và phép nhân GEMM theo tập thực thể ứng viên duy nhất $\mathcal V_{\rm cand}$ ($8\times$–$42\times$ ít GEMM hơn, $0$ sai số xấp xỉ, Peak VRAM $<0.9\text{ GB}$). `PredictionNLL` tính mất mát theo từng đáp án.

**Checkpoint.** ROET thay thế bốn ma trận `uni_ev_same`, `uni_ev_cross`, `uni_ev_peer`, `uni_hop2_vec`. Checkpoint trước thay đổi không tương thích khi tải nghiêm ngặt. Cần huấn luyện bản mới để so sánh hiệu năng. Khi dùng Jupyter, khởi động lại kernel và chạy từ đầu để nạp cả notebook và `roet.py`.

## Cấu trúc mã nguồn

[main.ipynb](main.ipynb) chứa các lớp mô hình, cấu hình và trình tự thực nghiệm. Chạy notebook và các lệnh Python từ thư mục gốc của kho mã.

| Thư mục | Chức năng |
|---|---|
| [datasets/](datasets/) | Đọc dữ liệu, biểu diễn sự kiện, tạo đồ thị và cửa sổ lịch sử |
| [training/](training/) | Huấn luyện, hàm mất mát, đánh giá, ghi nhật ký và theo dõi gradient |
| [diagnostics/](diagnostics/) | Kiểm tra bộ nhớ đối tượng, truy xuất lịch sử và kết quả xác thực |
| [analysis/](analysis/) | Phân tích truy vấn, động lực quan hệ, hình học và thí nghiệm đối chứng |
| [profiling/](profiling/) | Đo thời gian, bộ nhớ và chi phí tính toán |
| [tests/](tests/) | Kiểm thử hồi quy và tính đúng của các phép tính |
| [data/](data/) | Dữ liệu gốc của từng tập thực nghiệm |
| [docs/](docs/) | Báo cáo và phân tích phương pháp |

[datasets/history_ops.py](datasets/history_ops.py) cung cấp các phép toán lịch sử dùng chung. Các script bên ngoài cần nhập lớp theo đường dẫn mới, chẳng hạn `from datasets.dataset import TKGDataset` và `from training.trainer import Trainer`. Để phân tích bộ nhớ đối tượng trên YAGO, chạy `python3 -m diagnostics.audit_object_memory SAVE/version_N/chkpt/best.pt` với N là số phiên bản của lần huấn luyện YAGO. Để chạy 3 chẩn đoán bottleneck (Component Ranking, Mixture Responsibility, Candidate Coverage) trong một lượt trên tập Validation mà không đụng tập Test, gọi `from diagnostics.audit_bottlenecks import audit_bottlenecks; audit_bottlenecks(trainer, valid_loader)`.

## Tái lập thí nghiệm

Dùng môi trường Python 3.11 có Jupyter. Nếu cần CUDA, cài bản PyTorch phù hợp với máy chủ trước khi chạy lệnh cài đặt từ thư mục gốc của kho mã.

```sh
sh setup.sh
python3 -m unittest discover -s tests
```

Mở [main.ipynb](main.ipynb) trong cùng môi trường, chọn tập dữ liệu tại `dataset_config` và chạy các ô theo thứ tự. [Trình đọc dữ liệu](datasets/dataset.py) đọc trực tiếp bốn cột đầu của mỗi dòng theo thứ tự chủ thể, quan hệ, đối tượng và thời điểm. Thư mục [data](data/) chứa YAGO, WIKI, ICEWS14, ICEWS18 và GDELT. Bản ICEWS14 trong kho thiếu `valid.txt`.

[Trainer](training/trainer.py) lưu cấu hình và trọng số dưới `SAVE/version_*/`. Khi có tập xác thực, quy trình mặc định chọn `chkpt/best.pt` theo MRR thực thể đã lọc. Nếu thiếu tệp này, notebook đánh giá trạng thái cuối. Khi so sánh các kiến trúc, cần ghi lại phiên bản mã nguồn và huấn luyện riêng từng cấu hình. Hai mô hình có thể dùng tham số cùng kích thước nhưng khác công thức tính.

## Đánh giá

[Bộ đánh giá](training/evaluation.py) báo cáo độ phủ, MRR và Hits@1, Hits@3, Hits@10. Năm nhóm lịch sử loại trừ lẫn nhau gồm lặp trong cửa sổ, lặp ngoài cửa sổ, đã gặp dưới quan hệ khác, đích mới của cặp đã biết và cặp chưa xuất hiện. MRR toàn tập tính theo truy vấn. Macro-MRR cho mỗi nhóm có quan sát trọng số bằng nhau.

Ô cuối của notebook tạo các cấu hình loại lần lượt Same, Cross và Peer. Các cấu hình này cần được huấn luyện riêng. [Phân tích RATK](analysis/profiles.py) mô tả trọng số theo độ trễ và độ lớn của các dịch chuyển. [Phân tích hình học](analysis/relation_geometry.py) minh họa biến thiên giữa hai thời điểm theo quy tắc chọn mẫu trong notebook.

Để kiểm tra đường huấn luyện trên một mô hình tạm thời, chạy lệnh sau. Có thể đổi `cpu` thành `cuda` trên máy có GPU.

```sh
python3 -m profiling.benchmark_training --dataset ICEWS18 --device cpu --steps 1
```
