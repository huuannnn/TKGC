# RELATE — Dự đoán thực thể trên đồ thị tri thức theo thời gian

Báo cáo mô tả cấu hình mặc định trong [notebook thực nghiệm](../main.ipynb). Các phương trình trình bày cơ chế tính toán. Hiệu quả dự đoán cần được đánh giá bằng thực nghiệm theo giao thức ở mục 7–9.

## 1. RELATE và bài toán dự đoán thực thể

Cho chuỗi đồ thị $G_\tau$ đã quan sát tại các thời điểm $\tau<t$, RELATE ước lượng phân phối $P(o\mid s,r,t,\mathcal H_t)$ trên tập thực thể $\mathcal E$. Mỗi cạnh $(s,r,o)$ có một cạnh nghịch đảo $(o,r^{-1},s)$. Hai hướng có vai trò riêng trong quá trình truyền thông điệp.

Mô hình dùng tối đa $L=4$ đồ thị gần nhất để cập nhật trạng thái thực thể và tối đa $K=16$ đồ thị để mô tả lịch sử quan hệ và truy vấn. Ký hiệu $E_L$ chỉ bảng thực thể sau tiến hóa, $R^0$ là bảng quan hệ cơ sở và $E^*$ là bảng thực thể sau khi tích hợp động lực quan hệ. Bộ giải mã bảo toàn hệ tọa độ trên mặt cầu và dùng chung $E^*$ cho chủ thể cùng mọi ứng viên.

## 2. Tiến hóa thực thể trên mặt cầu

Trong cấu hình mặc định, các trạng thái không suy biến thuộc $\mathcal S_d=\{x\in\mathbb R^d:\|x\|^2=d\}$. Phép chiếu lên không gian tiếp tuyến tại $x$ và phép co về mặt cầu được xác định bởi

$$
\Pi_x(v)=v-\frac{\langle x,v\rangle}{d}x,\qquad
\operatorname{Retr}_x(v)=\frac{x+\Pi_x(v)}{\sqrt{1+\|\Pi_x(v)\|^2/d}}.
$$

Do $x$ vuông góc với $\Pi_x(v)$, bình phương chuẩn của tử số bằng $d+\|\Pi_x(v)\|^2$. Do đó phép co bảo toàn bán kính $\sqrt d$ trong số học chính xác.

### 2.1. Truyền thông điệp theo quan hệ

Với cạnh $j\xrightarrow{r}i$, mỗi lớp RGCN xác định cực $u_r$ bằng cách chiếu $W_nR_r^0$ lên mặt cầu. Ánh xạ logarit biểu diễn trạng thái nguồn trong không gian tiếp tuyến tại cực. Cổng vector điều tiết thông điệp theo trạng thái đích.

$$
v_{jr}=L_v(\operatorname{Log}_{u_r}x_j),\qquad
m_{jri}=\Pi_{u_r}\big[v_{jr}\odot\sigma(W_vv_{jr}+W_ix_i+b)\big].
$$

Với $m\in T_u\mathcal S_d$ và $d+\langle u,x\rangle>0$, phép vận chuyển song song dọc đường trắc địa ngắn nhất có dạng

$$
\operatorname{PT}_{u\to x}(m)
=m-\frac{\langle m,x\rangle}{d+\langle u,x\rangle}(u+x).
$$

Lớp lấy trung bình các thông điệp đã vận chuyển theo bậc vào. Khi mẫu số không vượt quá $d\varepsilon_{\rm mach}$, chương trình giữ nguyên vector để tránh phép chia gần suy biến. Khi hướng logarit tại điểm đối cực không xác định được, chương trình trả về vector không và đánh dấu trường hợp đó trong dữ liệu chẩn đoán.

### 2.2. Cập nhật trạng thái theo thời gian

Hai lớp RGCN liên tiếp tạo trạng thái đề xuất $\tilde x$. Lớp thứ nhất áp dụng GELU và dropout trước phép co. Với $\delta=\operatorname{Log}_x\tilde x$, trạng thái cục bộ sau mỗi bước là

$$
x'=\operatorname{Retr}_x\big(\sigma(W_xx+W_\delta\delta+b)\odot\delta\big).
$$

RolePropagation tổng hợp dịch chuyển của các thực thể theo vai trò có hướng đang hoạt động. Mỗi thực thể đủ điều kiện nhận thông điệp từ vai trò tương ứng và vai trò nghịch đảo. Tập thành viên chỉ gồm những thực thể đã đảm nhiệm vai trò đó đến bước đang xét. RATK đọc bảng $E_L$ sau bước cập nhật cuối.

## 3. Động lực quan hệ và trọng số theo độ trễ

RATK sử dụng cùng một bảng $E_L$ để mã hóa các sự kiện trong cửa sổ toàn cục. Với $x_{ir}=\operatorname{Log}_{R_r^0}E_{L,i}$, mỗi sự kiện đóng góp một vector $f_{sro}$. Thống kê của quan hệ tại thời điểm $\tau$ là $u_{r,\tau}$.

$$
f_{sro}=\operatorname{softplus}\big(L_s(x_{sr})\odot L_o(x_{or})\big),\qquad
u_{r,\tau}=\log\left(1+\sum_{(s,r,o)\in G_\tau}f_{sro}\right).
$$

Mỗi sự kiện gốc được mã hóa một lần theo mỗi hướng. Các lần quan sát lặp lại đều tham gia tổng. Khi quan hệ vắng mặt, đầu vào tại bước đó bằng không.

### 3.1. Bốn toán tử thời gian

- **Short và Long** cùng dùng truy hồi $M_\tau=\rho\odot M_{\tau-1}+(1-\rho)\odot u_{r,\tau}$ với trạng thái đầu bằng không. Các hệ số $\rho_L=\sigma(L_L(R_r^0))$ và $\rho_S=\rho_L\odot\sigma(L_S(R_r^0))$ bảo đảm $\rho_S\leq\rho_L$ theo từng chiều.
- **Burst** dùng hệ số $\rho_S$ với đầu vào $u_{r,\tau}\odot\sigma(W_+u_{r,\tau}-W_-M^L_{\tau-1}+b)$. Hai ma trận có phần tử dương nhờ Softplus. Trạng thái Long được đọc trước khi tiếp nhận quan sát hiện tại.
- **Periodic** chiếu chuỗi lên các thành phần sin và cos với pha $2\pi k(t-\tau)/(K\Delta t)$, $1\leq k\leq\lfloor K/2\rfloor$. Cổng học từ hai hệ số Fourier và quan hệ cơ sở điều tiết từng tần số. $\Delta t$ là khoảng thời gian tham chiếu của tập dữ liệu.

### 3.2. Tổng hợp dịch chuyển và ước lượng trọng số

Ký hiệu $S(v)=v/\sqrt{1+\|v\|^2/d}$. Với trạng thái cuối của toán tử $k$, đặt $d_k=S(W_kM^k)$. Mỗi toán tử đóng góp một vector tiếp tuyến.

$$
\Delta R_r=\sum_k\Pi_{R_r^0}\big[\sigma(L_{g,k}(R_r^0)+W_hd_k)\odot d_k\big],\qquad
R_r(t)=\operatorname{Retr}_{R_r^0}(\Delta R_r).
$$

Hai phép chiếu của $R_r^0$ và $\Delta R_r$ tạo điểm theo vị trí trễ. Softmax trên các vị trí có quan hệ $r$ cho trọng số $K_r(\tau)$. Nếu $r$ vắng trong cả cửa sổ, miền chuẩn hóa gồm mọi vị trí hiện có. Nếu cửa sổ rỗng, vector trọng số rỗng. Hệ số duy trì của Short và Long mô tả bộ nhớ nội tại. Hình dạng của $K_r$ còn phụ thuộc vào cả bốn toán tử và phép chiếu đầu ra.

### 3.3. Bộ nhớ đối tượng theo quan hệ

Với từng cặp chủ thể và quan hệ, bộ nhớ tích lũy tổng có trọng số độ trễ và tổng khối lượng nhân thời gian:

$$
B_{sr}=\sum_\tau K_r(\tau)\sum_{o:(s,r,o)\in G_\tau}\sigma(L_b(f_{sro}))\odot x_{or},\qquad
M_{sr}=\sum_\tau K_r(\tau)\,|\{o:(s,r,o)\in G_\tau\}|.
$$

Khi đọc cho truy vấn $(s,r)$, mô hình loại bỏ phần ghi trực tiếp của chủ thể đang xét và chuẩn hóa theo tổng khối lượng nhân của các chủ thể khác ($B_{-s,r}=\sum_{p\ne s}B_{pr}$, $M_{-s,r}=\sum_{p\ne s}M_{pr}$):

$$
\bar B_{-s,r}=\begin{cases}B_{-s,r}/M_{-s,r},& N_{-s,r}>0,\\ 0,& N_{-s,r}=0.\end{cases}
$$

Chuẩn hóa theo khối lượng nhân giữ độ lớn vector tiếp tuyến ổn định giữa các quan hệ thưa và các quan hệ tần suất cao. Vector $\bar B_{-s,r}$ được chiếu tại $R_r^0$ rồi vận chuyển song song đến $R_r(t)$ để tạo $b_q$. Các quan sát của $s$ vẫn có thể ảnh hưởng gián tiếp qua $E_L$ và $K_r$.

## 4. Tích hợp động lực quan hệ và mã hóa lịch sử

### 4.1. Bảng thực thể dùng chung

Với thực thể $i$ và vai trò có hướng $j$, đặt $w_{ij}=\sum_{\tau:\,i\text{ giữ vai trò }j}K_j(\tau)$. Mỗi vai trò được tính một lần trong một đồ thị, bất kể số cạnh tương ứng. Đặt $e_i=E_{L,i}$ và $v_{ij}=\operatorname{PT}_{R_j^0\to e_i}(\Delta R_j)$. Bảng thực thể sau tích hợp được xác định bởi

$$
E_i^*=\operatorname{Retr}_{e_i}\left(\sum_j w_{ij}\,\sigma(W_e e_i\odot W_v v_{ij})\odot v_{ij}\right).
$$

### 4.2. Ba nguồn thông tin lịch sử

Mỗi bộ ba phân biệt $(u,j,o)$ trong cửa sổ có tập thời điểm xuất hiện $T_{ujo}$, khối lượng nhân thời gian $w_{ujo}=\sum_{\tau\in T_{ujo}}K_j(\tau)$ và biểu diễn $c_{ujo}=\operatorname{GELU}(L_o(E_o^*)+L_J(R_j(t)))$. Hệ số truyền từ quan hệ $j$ đến $r$ là $m_{rj}=L_m(L_s(R_j(t))\odot\sigma(L_t(R_r(t))))$. Các phép chiếu trong phần này có tham số riêng với RATK.

**Same.** Vector $\ell_{i(\tau)}$ mã hóa vị trí của đồ thị trong cửa sổ, với chỉ số 0 ứng với đồ thị gần nhất. Nội dung và thời gian cùng điều tiết một cổng vector.

$$
a_{sro}=\sum_{\tau\in T_{sro}} K_r(\tau)\ell_{i(\tau)},\qquad
H_S=\sum_{o:T_{sro}\ne\varnothing}E_o^*\odot\sigma(L_c(c_{sro})+L_a(a_{sro})).
$$

Mỗi đích đóng góp một lần. Cạnh trùng trong cùng một đồ thị chỉ đặt một chỉ báo hiện diện. Phép nhân theo tọa độ giữ căn chỉnh trực tiếp với hệ cơ sở của $E^*$.

**Cross.** Kênh này tổng hợp các đích của chính chủ thể dưới những quan hệ khác theo khối lượng nhân RATK:

$$
H_C=\sum_{j\ne r}m_{rj}\odot\sum_{o:T_{sjo}\ne\varnothing}w_{sjo}\,c_{sjo}.
$$

**Peer.** Xét các đường $(s,j,a),(p,j,a),(p,j,b)$ với $p\ne s$ và $b\ne a$. Đặt $D_{ujo}=\operatorname{GELU}(c_{ujo})$. Mỗi đường được trọng số hóa theo khối lượng nhân thời gian của ba chặng và đóng góp vào $H_P$ một vector

$$
m_{rj}\odot\big(w_{sja}\,\sigma(W_A D_{sja})\big)\odot\big(w_{pja}\,\sigma(W_B D_{pja})\big)\odot\big(w_{pjb}\,D_{pjb}\big).
$$

### 4.3. Điều kiện hóa theo truy vấn và nguyên mẫu miền đích trực giao

**Role Prototype.** Tận dụng mật độ xuất hiện cao của quan hệ $r$ trên toàn bộ các chủ thể khác $p\ne s$ trong cửa sổ $K$, mô hình trích xuất nguyên mẫu miền đích của quan hệ trực tiếp trong cơ sở của $E^*$:

$$
a_{pro}=\sum_{\tau\in T_{pro}}K_r(\tau)\ell_{i(\tau)},\qquad
P_{-s,r}=\sum_{p\ne s}\sum_{o:T_{pro}\ne\varnothing}w_{pro}\,E_o^*\odot\sigma(L_p(c_{pro})+L_\tau(a_{pro})),\qquad
W_{-s,r}=\sum_{p\ne s}\sum_{o:T_{pro}\ne\varnothing}w_{pro}.
$$

Khi có ít nhất một bộ ba từ chủ thể khác ($N_{-s,r}>0$), trung bình chuẩn hóa theo khối lượng nhân $\bar P_{-s,r}=P_{-s,r}/W_{-s,r}$ được co hướng tâm thành $\tilde r_q=S(\bar P_{-s,r})$ (ngược lại $\tilde r_q=0$).

Đặt $p_q=W_sE_s^*\odot\tanh(W_rR_r(t))$. Với $k\in\{S,C,P\}$, mô hình co từng tổng $H_k$ một lần qua $S(H_k)$ rồi tính $u_k=U_kS(H_k)$. Biểu diễn ngữ cảnh lịch sử và hai nhánh căn chỉnh tọa độ trong cơ sở $E^*$ là

$$
h_q=\sum_k u_k\odot\sigma((V_kp_q)\odot u_k),\qquad \tilde s_q=S(H_S),\qquad
\tilde r_q^\perp=\tilde r_q-\frac{\langle\tilde r_q,\tilde s_q\rangle}{\max(\|\tilde s_q\|^2,\varepsilon)}\tilde s_q.
$$

Kênh không có quan sát đóng góp vector không. Phép chiếu trực giao $\tilde r_q^\perp\in\operatorname{span}(\tilde s_q)^\perp$ bảo đảm nguyên mẫu miền đích của quan hệ cung cấp tín hiệu suy diễn cho đích mới và cặp mới mà không làm suy giảm biên độ phân biệt của $\tilde s_q$ trên các sự kiện lặp.

## 5. Biểu diễn thời gian, giải mã và hàm mục tiêu

Gọi $\mathcal A_{sr}=\bigcup_o T_{sro}$. Kênh thời gian đếm mỗi thời điểm hoạt động của cặp $(s,r)$ một lần, kể cả khi có nhiều đích đồng thời. Same giữ riêng tập thời điểm của từng đích.

$$
u_q=\sum_{\tau\in\mathcal A_{sr}}K_r(\tau)\ell_{i(\tau)},\qquad
T_q=\sigma(L_B(p_q))\odot\Delta R_r+\sigma(L_C(p_q))\odot u_q.
$$

Cặp chưa xuất hiện có $u_q=0$ và vẫn có thể nhận tín hiệu từ quan hệ. Mô hình tính $p_q$ trước khi đọc bộ nhớ đối tượng. Quan hệ cấp truy vấn được xác định bởi

$$
R_q^{\rm obj}=\operatorname{Retr}_{R_r(t)}\big(\sigma(L_Q(p_q))\odot b_q\big).
$$

SphericalQueryDecoder giải mã truy vấn bằng tương tác song tuyến phân rã hạng $m=4d$ trên mặt cầu, không dùng tích chập một chiều trên chỉ số tọa độ hay chuẩn hóa theo lô:

$$
u_q=\operatorname{GELU}(U_sE_s^*+U_hh_q+b_u),\qquad
v_q=\tanh(V_rR_q^{\rm obj}+V_tT_q+b_v),
$$

$$
g_q=W_o\,\operatorname{Drop}(u_q\odot v_q)+W_d(E_s^*\odot R_q^{\rm obj})+W_rR_q^{\rm obj}+W_hh_q+W_tT_q,\qquad
c_q=\operatorname{GELU}(C_sE_s^*+C_rR_q^{\rm obj}+C_tT_q+b_c),
$$

$$
z_q=\operatorname{softplus}(L_\kappa(c_q))\odot\operatorname{LN}(g_q)
+\operatorname{softplus}(L_\beta(c_q)+W_\beta\tilde r_q^\perp)\odot\tilde r_q^\perp
+\operatorname{softplus}(L_\alpha(c_q)+W_\alpha\tilde s_q)\odot\tilde s_q,\qquad
f_q(v)=\frac{\langle z_q,E_v^*\rangle}{\sqrt d}.
$$

Với hàng đích $i$, gọi $A_t(s_i,r_i)$ là tập đáp án đúng tại thời điểm $t$ và $D_i=\mathcal E\setminus(A_t(s_i,r_i)\setminus\{o_i\})$. PredictionNLL lấy trung bình trên $N_t$ hàng của đồ thị đích.

$$
\mathcal L_t=\frac{1}{N_t}\sum_{i=1}^{N_t}
\left[\log\sum_{v\in D_i}\exp f_{q_i}(v)-f_{q_i}(o_i)\right].
$$

Các hàng có cùng cặp dùng chung phân phối log-xác suất cấp cặp trên toàn miền. Khi tính mất mát ở chế độ cấp cặp, chương trình tách tổng xác suất của toàn bộ tập đáp án đúng $A_t(s_i,r_i)$ ra khỏi hằng số chuẩn hóa một lần cho mỗi cặp, rồi ghép lại $\exp f_{q_i}(o_i)$ cho từng hàng $i$ qua $\log\big(\exp f_{q_i}(o_i)+\sum_{v\notin A_t(s_i,r_i)}\exp f_{q_i}(v)\big)-f_{q_i}(o_i)$ để thu đúng giá trị $\mathcal L_t$ mà không cần nhân bản ma trận điểm theo từng hàng.

## 6. Trình tự suy luận và điều kiện nhân quả

Mô hình kiểm tra thứ tự thời gian của cả hai cửa sổ trước khi mã hóa. Mọi đồ thị lịch sử đều có thời điểm nhỏ hơn $t$. Evolution nhận $R^0$, RATK đọc $E_L$, sau đó bước tích hợp tạo $E^*$. Các bước này dùng chung kết quả cho toàn bộ truy vấn tại $t$.

Mô hình nhóm truy vấn theo $(s,r)$, tổng hợp biểu diễn truy vấn cho mỗi cặp và ánh xạ kết quả về thứ tự hàng ban đầu. Nhãn $o$ được dùng để tính hàm mất mát và thứ hạng đã lọc.

## 7. Thiết kế thực nghiệm

Cấu hình mặc định sử dụng YAGO, $d=32$, $L=4$, $K=16$ và dropout 0,2. Mỗi lô ứng với một đồ thị theo thời gian. AdamW cập nhật tham số với tốc độ học ban đầu $10^{-3}$. Khi có tập xác thực, MRR thực thể đã lọc quyết định việc lưu mô hình và điều chỉnh tốc độ học.

Đồ thị mất mát biểu diễn trung bình theo các bước thời gian. Trong huấn luyện, tham số thay đổi sau mỗi bước và dropout hoạt động. Trên tập xác thực, mô hình dùng một bộ tham số cố định trong mỗi lượt đánh giá.

### 7.1. Đánh giá trên tập xác thực và tập kiểm thử

Nếu có tập xác thực, quy trình phân tích riêng các nhóm truy vấn trước khi đánh giá trên tập kiểm thử. Khi có tệp `best.pt`, notebook nạp lại trạng thái đã chọn. Nếu thiếu tệp này, quy trình dùng trạng thái cuối và ghi cảnh báo.

## 8. Phân tích kết quả theo lịch sử quan sát

Các truy vấn được phân nhóm theo điều kiện đầu tiên thỏa mãn trong bảng. Lịch sử dùng để phân nhóm chỉ gồm các sự kiện trước $t$.

| Nhóm | Điều kiện |
|---|---|
| `repeat_in_window` | Bộ ba $(s,r,o)$ đã xuất hiện trong cửa sổ đánh giá. |
| `repeat_out_window` | Bộ ba đã xuất hiện trước cửa sổ. |
| `cross_relation` | Cặp $(s,o)$ đã xuất hiện dưới quan hệ khác. |
| `new_tail` | Cặp $(s,r)$ đã xuất hiện với đích khác. |
| `unseen_pair` | Cặp $(s,r)$ chưa xuất hiện. |

MRR là trung bình nghịch đảo thứ hạng của từng truy vấn. Macro-MRR lấy trung bình đều trên các nhóm có quan sát. Hits@$k$ đo tỷ lệ đích có thứ hạng không vượt quá $k$. Báo cáo cần kèm số truy vấn dự kiến, đã đọc, đã đánh giá và đã bỏ qua. Sai số chuẩn theo truy vấn mang tính mô tả vì các cửa sổ có thể chồng lấn.

### 8.1. Biến thiên hình học và động lực quan hệ

Mỗi ô biểu diễn hai vector $\operatorname{Log}_{u_r}(x_{j,\tau})$ của cùng một thực thể nguồn, quan hệ và lớp RGCN tại hai thời điểm liên tiếp. Độ dài hiển thị bằng chuẩn vector chia cho $\sqrt d$ rồi đổi sang độ. Trục ngang trùng với hướng của vector trước. Phép biểu diễn bảo toàn độ dài và góc trong từng cặp. Hướng tuyệt đối giữa các ô phụ thuộc vào hệ trục cục bộ.

Mẫu số gồm các cặp nguồn và cửa sổ có hai đồ thị, với nguồn xuất hiện ở ít nhất một đồ thị. Một cặp đủ điều kiện khi có ít nhất hai quan hệ chung với vector logarit xác định và khác không ở cả hai lớp và hai thời điểm. Quy trình chọn cặp có nhiều quan hệ chung nhất, ưu tiên thời điểm dự báo sớm hơn rồi mã nguồn nhỏ hơn. Hình hiển thị tối đa ba quan hệ theo mã tăng dần. Đây là một trường hợp minh họa.

Biểu đồ RATK trình bày trọng số theo độ trễ của bốn quan hệ thuận có hoạt động đầu tiên theo mã. Bản đồ nhiệt dùng chuẩn trung bình của từng dịch chuyển thành phần trên các cửa sổ hoạt động, sau đó chuẩn hóa tổng theo hàng. Tỷ lệ này mô tả độ lớn tương đối. Các vector có thể triệt tiêu nhau khi cộng.

## 9. Thí nghiệm loại bỏ từng nguồn lịch sử

Ô cuối tạo năm cấu hình gồm mô hình đầy đủ và bốn biến thể lần lượt bỏ Same, Cross, Peer hoặc Role Prototype. Mỗi cấu hình cần được khởi tạo và huấn luyện độc lập với cùng phân hoạch dữ liệu, tập hạt giống ngẫu nhiên và quy tắc chọn mô hình. Việc bỏ Same vẫn giữ kênh thời gian cấp truy vấn. So sánh MRR chung và MRR từng nhóm để đánh giá ảnh hưởng của mỗi nguồn.
