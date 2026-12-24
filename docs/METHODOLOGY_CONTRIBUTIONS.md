# RELATE — Bốn thành phần phương pháp và giả thuyết thực nghiệm

[Báo cáo phương pháp](report.md) trình bày luồng tính toán của [mô hình hiện tại](../main.ipynb). Các tính chất dưới đây suy ra từ công thức trong số học chính xác. Mỗi giả thuyết về chất lượng dự đoán cần được kiểm tra bằng thí nghiệm đối chứng.

## 1. Tiến hóa thực thể và vận chuyển song song

Mỗi quan hệ xác định một cực $u$ trên mặt cầu bán kính $\sqrt d$. RGCN biểu diễn thực thể nguồn tại cực này rồi vận chuyển thông điệp đến thực thể đích $x$. Cổng chuyển trạng thái kết hợp trạng thái trước đó với dịch chuyển cục bộ. Bước truyền theo vai trò lấy trung bình dịch chuyển của các thực thể theo từng vai trò hoạt động và trung bình thông điệp theo bậc vai trò lịch sử của nút nhận, sau đó bảng thực thể sau tích hợp quan hệ được neo về định danh cầu ban đầu $E^0$ qua cổng chuyển tiếp Riemann để ngăn hiện tượng co cụm mặt cầu giữa các thực thể cùng vai trò.

**Tính chất hình học.** Giả sử $\|u\|^2=\|x\|^2=d$, $\langle m,u\rangle=0$ và $D=d+\langle u,x\rangle>0$. Với $a=\langle m,x\rangle/D$ và $m'=m-a(u+x)$, ta có

$$
\langle m',x\rangle=\langle m,x\rangle-aD=0,\qquad
\|m'\|^2=\|m\|^2-2a\langle m,x\rangle+2a^2D=\|m\|^2.
$$

Phép vận chuyển bảo toàn chuẩn và đưa thông điệp vào đúng không gian tiếp tuyến. Công thức áp dụng cho nhánh vận chuyển thông thường. Gần điểm đối cực, chương trình dùng nhánh ổn định số được mô tả trong báo cáo.

**Giả thuyết.** Căn chỉnh không gian tiếp tuyến trước khi gộp thông điệp có thể cải thiện xếp hạng. Cần so sánh với cấu hình tắt vận chuyển trong khi giữ phép chiếu tiếp tuyến.

## 2. Động lực quan hệ và bộ nhớ đối tượng

Short và Long tích lũy cùng chuỗi sự kiện với hai hệ số duy trì có thứ tự. Burst so sánh quan sát hiện tại với nền dài hạn của bước trước. Periodic mô tả biến thiên theo pha. RATK tổng hợp các dịch chuyển để tạo quan hệ động và trọng số độ trễ.

**Thứ tự duy trì.** Theo từng tọa độ, $\rho_S=\rho_L\sigma(z)$ nên $0\leq\rho_S\leq\rho_L\leq1$. Sau $h$ bước có đầu vào bằng không, tỷ lệ trạng thái được giữ lại là $\rho^h$. Do đó $\rho_S^h\leq\rho_L^h$. Kết quả này chỉ ràng buộc tốc độ suy giảm của bộ nhớ. Trọng số độ trễ cuối cùng còn phụ thuộc vào các toán tử khác và phép chiếu học được.

**Loại đóng góp trực tiếp và chuẩn hóa theo khối lượng nhân.** Gọi $B_{pr}$ và $M_{pr}$ lần lượt là tổng ghi có trọng số và tổng khối lượng nhân của chủ thể $p$ cho quan hệ $r$. Phép đọc loại phần ghi của $s$ qua $B_{-s,r}=\sum_{p\ne s} B_{pr}$ và chia cho $M_{-s,r}=\sum_{p\ne s}M_{pr}$ khi có ít nhất một sự kiện từ chủ thể khác. Chuẩn hóa theo khối lượng nhân giữ chuẩn tiếp tuyến bất biến với tần suất sự kiện của quan hệ. Trạng thái thực thể và trọng số thời gian được tính chung nên các sự kiện của $s$ vẫn có thể tác động gián tiếp.

## 3. Biểu diễn lịch sử gắn với từng đích và căn chỉnh tọa độ quy nạp

Mọi bộ ba phân biệt $(u,j,o)$ trong cửa sổ kết hợp biểu diễn độ trễ có trọng số nhân $a_{ujo}=\sum_{\tau\in T_{ujo}}K_j(\tau)\ell_{i(\tau)}$, quỹ đạo hiện diện/khởi phát/chấm dứt $z_{ujo}$, vector duy trì liên tục đến bước gần nhất $z_{ujo}^{\rm surv}$ cùng hai tín hiệu loại trừ chủ thể trên $(j,o)$ gồm chuyển đối tác $q_{-u,jo}^{\rm sw}$ và tải đồng hoạt động $q_{-u,jo}^{\rm load}$ vào nội dung sự kiện $c_{ujo}$. Same điều biên đẳng hướng từng ứng viên bằng hệ số vô hướng dương $\beta_{sro}\in(0,1)$ để bảo toàn góc $0^\circ$ với $E_o^*$ trên $\mathcal S_d$, đồng thời chuẩn hóa cạnh tranh trên cả nhánh chính $H_S$ lẫn $M$ hướng bóc tách tuần tự $\tilde s_q^{(1)},\dots,\tilde s_q^{(M)}$ để ngăn đám mây ứng viên cũ tích lũy nhiễu ở các cặp bậc cao. Cross hoạt động ở hai chế độ: truyền ngữ cảnh sang $h_q$ và chuyển giao tọa độ có dấu $\tilde c_q=S(H_C^{\rm align})$. Peer tổng hợp ngữ cảnh cộng tác cùng vai trò vào $h_q$, đồng thời trích xuất đề xuất tọa độ đồng cấp liên quan hệ $\tilde p_q=S(H_P^{\rm align})$ dọc đường đi $(s,j,a)\leftarrow(p,j,a)\rightarrow(p,r,o)$ ($p\ne s$) kết hợp với tâm miền đích loại trừ chủ thể $\tilde r_q=S(H_R^{\rm align})$ của quan hệ $r$.

**Bảo toàn hướng đẳng hướng, khả năng phân biệt lịch sử và trực giao hóa.** Với mọi ứng viên $o$, phép gắn kết vô hướng $\tilde e_{sro}=\beta_{sro}E_o^*$ ($\beta_{sro}>0$) thỏa mãn $\langle\tilde e_{sro},E_o^*\rangle/(\|\tilde e_{sro}\|\,\|E_o^*\|)=1$, giữ nguyên phương cầu của $E_o^*$ mà không gây quay lệch tọa độ. Khi hoán đổi thứ tự thời gian của các đích trong khi giữ cố định bảng embedding và trọng số RATK đồng nhất, các biểu diễn $a_{sro},z_{sro},z_{sro}^{\rm surv},q_{-s,ro}^{\rm sw},q_{-s,ro}^{\rm load}$ làm thay đổi trọng số cạnh tranh của từng đích trong khi vector hoạt động cấp cặp $a_q$ vẫn bất biến; khi triệt tiêu các phép chiếu thời gian và quỹ đạo, kênh Same khôi phục đúng tổng trọng số khối lượng nhân đã chuẩn hóa chỉ phụ thuộc nội dung. Ngoài ra, phép chiếu trực giao $\mathcal P_{\tilde s_q}^\perp$ bảo đảm $\langle\tilde c_q^\perp,\tilde s_q\rangle=\langle\tilde p_q^\perp,\tilde s_q\rangle=\langle\tilde r_q^\perp,\tilde s_q\rangle=0$ khi $\tilde s_q\ne 0$ và bảo toàn nguyên vẹn từng vector khi $\tilde s_q=0$. [Kiểm thử](../tests/test_relation_messages.py) kiểm tra các bất biến này cùng tính loại trừ chủ thể của $\tilde p_q,\tilde r_q$.

## 4. Giải mã song tuyến bảo toàn tọa độ và hỗn hợp von Mises–Fisher trên mặt cầu

SphericalQueryDecoder nhận biểu diễn chủ thể, quan hệ đã điều kiện hóa theo bộ nhớ, nội dung lịch sử, động lực thời gian và các nhánh căn chỉnh tọa độ $(\tilde s_q,\{\tilde s_q^{(h)}\}_{h=1}^M,\tilde c_q^\perp,\tilde p_q^\perp,\tilde r_q^\perp)$, kết hợp tương tác song tuyến phân rã hạng với hỗn hợp $(M+2)$ thành phần von Mises–Fisher trên cùng bảng thực thể $E^*$: $(M+1)$ hướng lặp trực tiếp $z_q^{(0..M)}$ hoàn toàn không bị pha tạp bởi đích của chủ thể khác, và một thành phần quy nạp độc lập $z_q^{({\rm ind})}$ dành riêng cho đề xuất tọa độ đồng cấp và miền đích $(\tilde p_q^\perp,\tilde r_q^\perp)$ với trọng số trộn phụ thuộc ngữ cảnh, hoạt động cặp và nồng độ vector của từng thành phần. Khi cặp truy vấn có tối đa một đích lịch sử trực tiếp, $(M+1)$ hướng Same gộp chính xác thành một hướng đơn đỉnh duy nhất hợp nhất với $z_q^{({\rm ind})}$.

**Tương đương khi lọc.** Gọi $f(v)$ là điểm của ứng viên $v$ và $D_i$ là miền giữ lại cho hàng $i$. Xác suất sau khi lọc thỏa mãn

$$
\frac{P(o_i)}{\sum_{v\in D_i}P(v)}
=\frac{\exp f(o_i)}{\sum_{v\in D_i}\exp f(v)}.
$$

Hằng số chuẩn hóa toàn miền triệt tiêu. Vì vậy, các hàng dùng chung điểm vẫn có thể sử dụng miền lọc riêng. Hàm mất mát lấy trung bình theo hàng, nên cặp có nhiều đáp án đóng góp nhiều số hạng.

## Thiết kế đối chứng

| Câu hỏi | Thay đổi duy nhất so với mô hình đầy đủ | Đại lượng cần báo cáo |
|---|---|---|
| Vận chuyển song song đóng góp bao nhiêu trên toàn mô hình? | Đặt `use_parallel_transport=False` | MRR, Hits@10 và sai lệch tiếp tuyến |
| Trọng số độ trễ học được có hữu ích? | Đặt `use_adaptive_lag_kernel=False` | MRR theo nhóm và độ phủ |
| Mỗi nguồn lịch sử đóng góp bao nhiêu? | Huấn luyện riêng `without_same`, `without_cross`, `without_peer` | MRR lặp, MRR không lặp và MRR từng nhóm |
| Việc dùng chung điểm có giữ nguyên mục tiêu? | So sánh hai đường tính PredictionNLL trên cùng điểm và nhãn | Sai lệch giá trị mất mát và gradient |

Hai đối chứng đầu tác động tới mọi đường tính dùng cờ tương ứng. Đối chứng bỏ Same vẫn giữ hoạt động theo thời gian của cặp. Đối chứng cuối kiểm tra tính đúng của phép tính và không cần huấn luyện lại.

Dùng cùng phân hoạch, cùng tập hạt giống và cùng tiêu chí chọn mô hình cho các biến thể. Chọn cấu hình trên tập xác thực trước khi đánh giá tập kiểm thử. Báo cáo số truy vấn và số thời điểm thực sự được đánh giá, các nhóm rỗng và độ biến thiên qua các lần huấn luyện. Không suy diễn mức cải thiện từ một lần chạy đơn lẻ.
