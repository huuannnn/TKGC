# RELATE — Dự đoán thực thể trên đồ thị tri thức theo thời gian

RELATE ước lượng phân phối xác suất của thực thể đích cho truy vấn $(s,r,?,t)$ từ các đồ thị đã quan sát trước $t$. Mô hình biểu diễn thực thể và quan hệ trên mặt cầu bán kính $\sqrt d$. Một bộ giải mã song tuyến bảo toàn tọa độ (`SphericalQueryDecoder`) xếp hạng toàn bộ thực thể bằng cùng một bảng biểu diễn ứng viên.

[Notebook thực nghiệm](main.ipynb) trình bày công thức, cấu hình và quy trình đánh giá. Cấu hình mặc định dùng YAGO, số chiều $d=32$, cửa sổ cục bộ $L=2$, cửa sổ toàn cục $K=16$, $M=84$ cực ứng viên trực tiếp không pha trộn phân bậc theo bội số đích và $M_p=8$ khu vực cực đồng cấp tích hợp luồng chuyển dịch đích.

## Phương pháp

[Báo cáo phương pháp](docs/report.md) trình bày chi tiết các phép biến đổi. [Phân tích lý thuyết và thiết kế đối chứng](docs/METHODOLOGY_CONTRIBUTIONS.md) nêu các tính chất hình học và giả thuyết thực nghiệm.

1. **Tiến hóa thực thể.** Hai lớp RGCN xử lý từng đồ thị cục bộ. Mô hình vận chuyển thông điệp từ không gian tiếp tuyến tại cực quan hệ đến không gian tiếp tuyến tại thực thể đích. Cổng chuyển trạng thái, bước truyền theo vai trò đã chuẩn hóa bậc và cổng neo định danh cầu $E^0$ cập nhật bảng thực thể mà không làm các thực thể cùng vai trò co cụm về một điểm.
2. **Động lực quan hệ.** RATK mã hóa chuỗi sự kiện bằng bốn toán tử Short, Long, Burst và Periodic. Các dịch chuyển thành phần xác định trạng thái quan hệ và trọng số theo độ trễ. Bộ nhớ đối tượng loại phần đóng góp trực tiếp của chủ thể truy vấn và chuẩn hóa theo tổng khối lượng nhân của các chủ thể khác trước khi điều chỉnh quan hệ.
3. **Phổ vai trò trực giao trên mặt cầu, điều biến dấu sống sót thuần cấp quan hệ và hồi quy đồng cấp tích hợp luồng chuyển dịch đích.** Mọi bộ ba lịch sử tích hợp biểu diễn độ trễ RATK, quỹ đạo khởi phát/chấm dứt, tích hậu tố duy trì liên tục đến bước gần nhất cùng ba tín hiệu chuẩn hóa trung bình loại trừ chủ thể trên $(j,o)$ gồm chuyển đối tác, tải đồng hoạt động và chữ ký sống sót nội tại của đích $q_{-u,jo}^{\rm ro}$, đồng thời trích xuất chữ ký bền bỉ so với đổi ngôi theo quan hệ $v_r^{\rm pers}$ trên các chuyển tiếp liên tiếp. Mô hình xây dựng phổ vai trò trực giao chiếu chuẩn lên mặt cầu $\Phi\in\mathcal S_d^{|\mathcal E|\times d}$ tách biệt tương thích vai trò với định danh điểm $E^*$ mà không pha loãng thực thể đa vai trò theo $1/|\text{roles}(v)|$. Same kết hợp tương thích cấu trúc bộ ba, điều biến dấu sống sót thuần cấp quan hệ $\psi_{sro}^{\rm surv}=\frac{1}{\sqrt d}\langle\tanh(L_{\psi,r}(R_r(t))+W_{\psi,p}v_r^{\rm pers}),h_{sro}^{\rm surv}\rangle$ (cho phép đảo dấu sinh tồn riêng theo từng quan hệ thuận/nghịch đảo mà không gây khớp quá mức theo định danh chủ thể), điều biên đẳng hướng vô hướng dương bảo toàn góc $0^\circ$ với $E_o^*$ và gán trực tiếp tối đa $M=84$ cực ứng viên đơn lẻ không pha trộn $\tilde s_q^{(h)}=\frac{1+\beta_{sro_h}}{2}E_{o_h}^*$ kèm log-tiên nghiệm sống sót chính xác $\bar\ell_q^{(h)}=\log\alpha_{sro_h}^{(0)}$ (mọi khe dư thừa $h>k_q$ bằng $0$ và không làm tăng tham số theo $M$). Cross truyền cả ngữ cảnh và chuyển giao tọa độ có dấu trên $E^*$; Peer kết hợp truyền ngữ cảnh cộng tác với hồi quy nhân đồng cấp khử chính chủ thể chính xác kép (`float64`) dọc $(s,j,a)\leftarrow(p,j,a)\rightarrow(p,r,o)$ ($p\ne s$) và luồng chuyển dịch đích cùng quan hệ $(s,r,a_{\rm old})\leftarrow(p,r,a_{\rm old})\rightsquigarrow(p,r,o_{\rm new})$ tạo ước lượng vai trò chuẩn hóa trên $\Phi$, $M_p=8$ khu vực cực trực giao không suy giảm trên $E^*$ cùng cặp vector miền đích loại trừ chủ thể $(\tilde r_q,\tilde r_q^E)$.
4. **Dự đoán.** `SphericalQueryDecoder` kết hợp tương tác song tuyến phân rã hạng với hỗn hợp đa cực von Mises–Fisher chia sẻ tham số chuẩn hóa hàm phân hoạch theo từng cực và gom nhóm khít theo ba bậc bội số đích $\tilde k_q\in\{[2,4],[5,16],[17,M]\}$: trên truy vấn đa đích ($k_q\ge 2$), mô hình loại bỏ hoàn toàn tâm khối trung bình mờ và chỉ trộn trực tiếp trên $\tilde k_q$ cực ứng viên đơn lẻ chấm điểm toàn cục trên bảng định danh điểm $E^*$; họ quy nạp kế thừa trực tiếp nền cấu trúc dùng chung, tích hợp vector miền đích nhạy khởi phát $\tilde r_q^{E,\perp}$ kèm lực đẩy chống lặp trơn theo $v_r^{\rm pers}$ và kết hợp hỗn hợp con đa khu vực đồng cấp trên $E^*$ với phổ vai trò $z_q^{\rm sig}$ trên $\Phi$. Tầng trộn họ hai chiều bất biến với $M$ và bội số đích, trong khi phân phối nội bộ tự động tắt các cực rỗng và bảo toàn thứ tự tiên nghiệm sống sót. Các hàng có cùng cặp $(s,r)$ tại một thời điểm dùng chung điểm dự đoán. [PredictionNLL](training/losses.py) giữ lại đích của từng hàng và loại các đáp án đúng khác tại cùng thời điểm khỏi mẫu số.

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

[datasets/history_ops.py](datasets/history_ops.py) cung cấp các phép toán lịch sử dùng chung. Các script bên ngoài cần nhập lớp theo đường dẫn mới, chẳng hạn `from datasets.dataset import TKGDataset` và `from training.trainer import Trainer`. Để phân tích bộ nhớ đối tượng trên YAGO, chạy `python3 -m diagnostics.audit_object_memory SAVE/version_N/chkpt/best.pt` với N là số phiên bản của lần huấn luyện YAGO.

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
