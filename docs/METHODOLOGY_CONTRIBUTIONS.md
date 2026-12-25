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

## 3. Phổ vai trò trực giao trên mặt cầu và hồi quy nhân đồng cấp song không gian

Mọi bộ ba phân biệt $(u,j,o)$ trong cửa sổ kết hợp biểu diễn độ trễ có trọng số nhân $a_{ujo}=\sum_{\tau\in T_{ujo}}K_j(\tau)\ell_{i(\tau)}$, quỹ đạo hiện diện/khởi phát/chấm dứt $z_{ujo}$, vector duy trì liên tục đến bước gần nhất $z_{ujo}^{\rm surv}$ cùng hai tín hiệu loại trừ chủ thể trên $(j,o)$ gồm chuyển đối tác $q_{-u,jo}^{\rm sw}$ và tải đồng hoạt động $q_{-u,jo}^{\rm load}$ vào nội dung sự kiện $c_{ujo}$. Để giải quyết xung đột hình học trên $\mathcal S_d$ chiều thấp giữa tán xạ định danh cá nhân và gom cụm tương thích vai trò mà không pha loãng thực thể đa vai trò theo $1/|\text{roles}(v)|$, mỗi thực thể $v\in\mathcal E$ có thêm tọa độ phổ vai trò cầu $\Phi_v\in\mathcal S_d$ tích lũy cộng tính trên cơ sở vai trò khởi tạo trực giao $P_j(t)\in\mathcal S_d$ rồi chiếu trở lại $\mathcal S_d$. Same kết hợp tương thích cấu trúc bộ ba $\chi_{sro}$, điều biên đẳng hướng từng ứng viên bằng hệ số vô hướng dương $\beta_{sro}\in(0,1)$ để bảo toàn góc $0^\circ$ với $E_o^*$ trên $\mathcal S_d$, giữ nguyên biên độ tổ hợp lồi trên cả nhánh chính $\tilde s_q=H_S$ lẫn $M$ hướng bóc tách khung trực giao $\tilde s_q^{(1)},\dots,\tilde s_q^{(M)}$ và trích xuất log-tiên nghiệm tồn tại kỳ vọng $\bar\ell_q^{(m)}$. Cross truyền ngữ cảnh sang $h_q$ và chuyển giao tọa độ có dấu $\tilde c_q=S(H_C^{\rm align})$ trong $E^*$. Peer tổng hợp ngữ cảnh cộng tác cùng vai trò vào $h_q$, đồng thời thực hiện hồi quy nhân đồng cấp phân rã hạng $K_p$ song hành trên cả $\Phi$ và $E^*$ với nhân bậc hai chuẩn hóa $\mathcal K(s,p)=\langle\psi(s),\psi(p)\rangle\in(0,1]$, trọng số độ đặc hiệu neo $d_{ja}^{-1/2}$ và trọng số đích nhạy khởi phát dọc $(s,j,a)\leftarrow(p,j,a)\rightarrow(p,r,o)$ ($p\ne s$) để tạo $\tilde p_q=S(H_P^{\rm align})$, $\tilde p_q^E=S(H_{P,E}^{\rm align})$ cùng tâm miền đích loại trừ chủ thể $\tilde r_q=S(H_R^{\rm align})$.

**Bảo toàn hướng đẳng hướng, bất biến chuẩn phổ vai trò và tính chọn lọc nhân đồng cấp tuyến tính.** Với mọi ứng viên $o$, phép gắn kết vô hướng $\tilde e_{sro}=\beta_{sro}E_o^*$ ($\beta_{sro}>0$) thỏa mãn $\langle\tilde e_{sro},E_o^*\rangle/(\|\tilde e_{sro}\|\,\|E_o^*\|)=1$, giữ nguyên phương cầu của $E_o^*$ và giữ $\|\tilde s_q^{(h)}\|_2\le\sqrt d$ mà không chịu suy giảm $1/\sqrt 2$. Phép chiếu mặt cầu sau tổng phổ vai trò giữ $\|\Phi_v\|_2=\sqrt d$ cho mọi thực thể hoạt động lẫn tĩnh ngoài cửa sổ, loại bỏ thiên lệch chuẩn của các nút bậc cao. Phép khử chính chủ thể trên tensor tích ngoài hạng $K_p$ thu đúng ước lượng nhân Nadaraya–Watson loại trừ chủ thể song hành trong cả $\Phi$ và $E^*$ với thời gian tuyến tính theo số cạnh của cửa sổ, đồng thời phép chiếu trực giao $\mathcal P_{\tilde s_q}^\perp$ bảo đảm $\langle\tilde c_q^\perp,\tilde s_q\rangle=\langle\tilde p_q^{E,\perp},\tilde s_q\rangle=0$ khi $\tilde s_q\ne 0$. [Kiểm thử](../tests/test_relation_messages.py) xác minh toàn bộ các bất biến này.

## 4. Giải mã song tuyến không gian kép và hỗn hợp von Mises–Fisher chuẩn hóa phân cấp

SphericalQueryDecoder nhận biểu diễn chủ thể, chữ ký phổ vai trò chủ thể $\Phi_s$, quan hệ đã điều kiện hóa theo bộ nhớ, nội dung lịch sử, động lực thời gian và các nhánh căn chỉnh tọa độ $(\tilde s_q,\{\tilde s_q^{(h)}\}_{h=1}^M,\tilde c_q^\perp,\tilde p_q^{E,\perp},\tilde p_q,\tilde r_q)$, kết hợp tương tác song tuyến phân rã hạng với hỗn hợp $(M+2)$ thành phần von Mises–Fisher chuẩn hóa hàm phân hoạch theo từng cực $p_{q,m}(v)=\operatorname{softmax}_v(s_{q,m}(v))$: $(M+1)$ hướng lặp trực tiếp $z_q^{(0..M)}$ chấm điểm thuần túy trên bảng định danh điểm $E^*$, và một thành phần quy nạp độc lập (`m = ind`) chấm điểm song hành qua cả hướng định danh điểm chuyên biệt $z_q^{\rm ind,ent}$ trên $E^*$ lẫn hướng phổ vai trò $z_q^{\rm sig}$ trên $\Phi$. Trọng số trộn hai tầng phân cấp giữ tổng khối lượng xác suất họ lặp $\pi_{q,{\rm same}}$ bất biến với bội số đích đồng thời, trong khi phân phối nội bộ $\tilde\pi_{q,m}$ trên $(M+1)$ cực lặp tích hợp log-tiên nghiệm tồn tại kỳ vọng $\bar\ell_q^{(m)}$ để ưu tiên ứng viên còn duy trì hoạt động. Khi cặp truy vấn có tối đa một đích lịch sử trực tiếp, $(M+1)$ hướng Same gộp chính xác thành một hướng đơn đỉnh duy nhất hợp nhất với thành phần quy nạp.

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
