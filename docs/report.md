# RELATE — Dự đoán thực thể trên đồ thị tri thức theo thời gian

Báo cáo mô tả cấu hình mặc định trong [notebook thực nghiệm](../main.ipynb). Các phương trình trình bày cơ chế tính toán. Hiệu quả dự đoán cần được đánh giá bằng thực nghiệm theo giao thức ở mục 7–9.


## 1. RELATE và bài toán dự đoán thực thể

Cho chuỗi đồ thị $G_\tau$ đã quan sát tại các thời điểm $\tau<t$, RELATE ước lượng phân phối $P(o\mid s,r,t,\mathcal H_t)$ trên tập thực thể $\mathcal E$. Mỗi cạnh $(s,r,o)$ có một cạnh nghịch đảo $(o,r^{-1},s)$. Hai hướng có vai trò riêng trong quá trình truyền thông điệp.

Mô hình dùng tối đa $L=2$ đồ thị gần nhất để cập nhật trạng thái thực thể và tối đa $K=16$ đồ thị để mô tả lịch sử quan hệ và truy vấn. Ký hiệu $E_L$ chỉ bảng thực thể sau tiến hóa, $R^0$ là bảng quan hệ cơ sở và $E^*$ là bảng thực thể sau khi tích hợp động lực quan hệ. Bộ giải mã bảo toàn hệ tọa độ trên mặt cầu và dùng chung các biểu diễn ứng viên cho toàn bộ tập thực thể.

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

RolePropagation tổng hợp dịch chuyển trung bình của các thực thể theo từng vai trò có hướng đang hoạt động để quy mô tín hiệu không bị phình đại theo tần suất vai trò, rồi lấy trung bình các thông điệp nhận được theo số vai trò lịch sử đủ điều kiện của từng nút. Tập thành viên chỉ gồm những thực thể đã đảm nhiệm vai trò đó đến bước đang xét. RATK đọc bảng $E_L$ sau bước cập nhật cuối.

## 3. Động lực quan hệ và trọng số theo độ trễ

RATK sử dụng cùng một bảng $E_L$ để mã hóa các sự kiện trong cửa sổ toàn cục. Với $x_{ir}=\operatorname{Log}_{R_r^0}E_{L,i}$, mỗi sự kiện đóng góp một vector $f_{sro}$. Thống kê của quan hệ tại thời điểm $\tau$ là $u_{r,\tau}$.

$$
f_{sro}=\phi_+\big(L_s(x_{sr})\odot L_o(x_{or})\big),\qquad
u_{r,\tau}=\log\left(1+\sum_{(s,r,o)\in G_\tau}f_{sro}\right).
$$

Mỗi sự kiện gốc được mã hóa một lần theo mỗi hướng. Các lần quan sát lặp lại đều tham gia tổng. Khi quan hệ vắng mặt, đầu vào tại bước đó bằng không.

### 3.1. Bốn toán tử thời gian

- **Short và Long** cùng dùng truy hồi $M_\tau=\rho\odot M_{\tau-1}+(1-\rho)\odot u_{r,\tau}$ với trạng thái đầu bằng không. Các hệ số $\rho_L=\sigma(L_L(R_r^0))$ và $\rho_S=\rho_L\odot\sigma(L_S(R_r^0))$ bảo đảm $\rho_S\leq\rho_L$ theo từng chiều.
- **Burst** dùng hệ số $\rho_S$ với đầu vào $u_{r,\tau}\odot\sigma(W_+u_{r,\tau}-W_-M^L_{\tau-1}+b)$. Hai ma trận có phần tử dương qua ánh xạ trơn $\phi_+(x)=\log(1+\exp x)$. Trạng thái Long được đọc trước khi tiếp nhận quan sát hiện tại.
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

### 4.1. Bảng thực thể dùng chung và neo định danh cầu

Với thực thể $i$ và vai trò có hướng $j$, đặt $w_{ij}=\sum_{\tau:\,i\text{ giữ vai trò }j}K_j(\tau)$. Mỗi vai trò được tính một lần trong một đồ thị, bất kể số cạnh tương ứng. Đặt $e_i=E_{L,i}$ và $v_{ij}=\operatorname{PT}_{R_j^0\to e_i}(\Delta R_j)$. Trạng thái thực thể sau khi tích hợp chuyển động quan hệ $\tilde E_i$ được neo trở lại định danh cầu ban đầu $E_i^0=\operatorname{proj}_{\mathcal S_d}(E_{\text{in},i})$ qua cổng chuyển tiếp Riemann học được để ngăn các thực thể cùng vai trò co cụm về một điểm trên $\mathcal S_d$:

$$
\tilde E_i=\operatorname{Retr}_{e_i}\left(\sum_j w_{ij}\,\sigma(W_e e_i\odot W_v v_{ij})\odot v_{ij}\right),\qquad
\delta_i^0=\operatorname{Log}_{E_i^0}\tilde E_i,\qquad
E_i^*=\operatorname{Retr}_{E_i^0}\big(\sigma(W_0 E_i^0+W_\delta^0\delta_i^0+b_0)\odot\delta_i^0\big).
$$

Thực thể chưa xuất hiện trong cả hai cửa sổ có $\tilde E_i=E_i^0$ ($\delta_i^0=0$) nên giữ nguyên $E_i^*=E_i^0$.

### 4.2. Phổ vai trò trực giao trên mặt cầu, chữ ký bền bỉ quan hệ và ba nguồn thông tin lịch sử

Vector $\ell_{i(\tau)}$ mã hóa vị trí của đồ thị trong cửa sổ, với chỉ số 0 ứng với đồ thị gần nhất. Mỗi bộ ba phân biệt $(u,j,o)$ trong cửa sổ có chỉ báo hiện diện nhị phân $p_{ujo}(\tau)\in\{0,1\}$ tại khe $\tau$ ($p_{ujo}(-1)=0$), tập thời điểm xuất hiện $T_{ujo}$, khối lượng nhân thời gian $w_{ujo}=\sum_{\tau\in T_{ujo}}K_j(\tau)$ và biểu diễn độ trễ có trọng số nhân $a_{ujo}=\sum_{\tau\in T_{ujo}}K_j(\tau)\ell_{i(\tau)}$.

Để phân biệt ứng viên đang hoạt động liên tục đến sát thời điểm truy vấn với ứng viên cũ đã đứt quãng hoặc đã bị đối tác khác chiếm dụng, mô hình trích xuất khởi phát $p_{ujo}^+(\tau)=p_{ujo}(\tau)(1-p_{ujo}(\tau-1))$, chấm dứt $p_{ujo}^-(\tau)=p_{ujo}(\tau-1)(1-p_{ujo}(\tau))$ và tích hậu tố duy trì liên tục đến bước gần nhất $p_{ujo}^{\rm surv}(\tau)=\prod_{s=\tau}^{H-1}p_{ujo}(s)$ bằng bốn bảng nhúng độ trễ không trộn nhân $\ell^{\rm slot},\ell^{\rm on},\ell^{\rm off},\ell^{\rm surv}$, đồng thời tính vector chuyển đối tác loại trừ chủ thể $q_{-u,jo}^{\rm sw}$ cùng vector tải đối tác đồng hoạt động $q_{-u,jo}^{\rm load}$ trên các chủ thể khác $u'\ne u$ cùng chia sẻ $(j,o)$:

$$
z_{ujo}^{\rm slot}=\sum_\tau p_{ujo}(\tau)\,\ell_{i(\tau)}^{\rm slot},\qquad
z_{ujo}^{\rm on}=\sum_\tau p_{ujo}^+(\tau)\,\ell_{i(\tau)}^{\rm on},\qquad
z_{ujo}=z_{ujo}^{\rm slot}+z_{ujo}^{\rm on}-\sum_\tau p_{ujo}^-(\tau)\,\ell_{i(\tau)}^{\rm off},\qquad
z_{ujo}^{\rm surv}=\sum_\tau p_{ujo}^{\rm surv}(\tau)\,\ell_{i(\tau)}^{\rm surv},
$$

$$
q_{-u,jo}^{\rm sw}=\begin{cases}\dfrac{1}{N_{-u,jo}}\sum_{u'\ne u:\,T_{u'jo}\ne\varnothing}z_{u'jo}^{\rm on},& N_{-u,jo}>0,\\ 0,& N_{-u,jo}=0,\end{cases}\qquad
q_{-u,jo}^{\rm load}=\begin{cases}\dfrac{1}{N_{-u,jo}}\sum_{u'\ne u:\,T_{u'jo}\ne\varnothing}z_{u'jo}^{\rm slot},& N_{-u,jo}>0,\\ 0,& N_{-u,jo}=0,\end{cases}
$$

$$
c_{ujo}=\operatorname{GELU}\big(L_o(E_o^*)+L_J(R_j(t))+W_\tau a_{ujo}+W_z z_{ujo}+W_{\rm sw}q_{-u,jo}^{\rm sw}+W_{\rm surv}z_{ujo}^{\rm surv}+W_{\rm load}q_{-u,jo}^{\rm load}\big).
$$

**Chữ ký bền bỉ so với đổi ngôi theo quan hệ $v_r^{\rm pers}\in\mathbb R^d$.** Các quan hệ trong đồ thị tri thức thời gian phân cực rõ rệt giữa quan hệ trạng thái bền bỉ (lặp lại qua nhiều khe liên tiếp) và quan hệ sự kiện tức thời một lần (luôn chuyển sang đích mới). Trên mọi bước chuyển tiếp $\tau-1\to\tau$ trong cửa sổ ($1\le\tau<H$), mô hình nhúng trực tiếp hiệu giữa tự duy trì $p_{ujo}(\tau)p_{ujo}(\tau-1)$ và đổi ngôi $p_{ujo}(\tau)(1-p_{ujo}(\tau-1))$ qua hai bảng nhúng độ trễ $\ell^{\rm pers},\ell^{\rm turn}$ rồi chuẩn hóa trung bình trên tập bộ ba hoạt động của từng vai trò $j$:

$$
v_j^{\rm pers}=\begin{cases}S\!\left(\dfrac{1}{N_j^{\rm tri}}\sum_{(u,o):T_{ujo}\ne\varnothing}\sum_{\tau=1}^{H-1}\Big(p_{ujo}(\tau)p_{ujo}(\tau-1)\,\ell_{i(\tau)}^{\rm pers}-p_{ujo}(\tau)(1-p_{ujo}(\tau-1))\,\ell_{i(\tau)}^{\rm turn}\Big)\right),& H>1\land N_j^{\rm tri}>0,\\ 0,& \text{ngược lại}.\end{cases}
$$

**Phổ vai trò trực giao trên mặt cầu $\Phi\in\mathcal S_d^{|\mathcal E|\times d}$.** Trên mặt cầu chiều thấp $\mathcal S_d$, bảng định danh điểm $E^*$ phân tán đều các thực thể cùng loại để kênh lặp trực tiếp phân giải chính xác từng cá nhân; đồng thời một thực thể đa vai trò không nên bị pha loãng chữ ký theo hệ số trung bình $1/|\text{roles}(v)|$. Với cơ sở phổ vai trò khởi tạo từ khung trực giao $P_j^0\in\mathcal S_d$ được điều biến bởi trạng thái quan hệ động $P_j(t)=\operatorname{proj}_{\mathcal S_d}(P_j^0+L_{\phi,{\rm role}}(R_j(t)))$, trung bình đối tác $\bar p_{vj}=\operatorname{GELU}\!\left(\frac{1}{M_{vj}}\sum_{u:T_{vju}\ne\varnothing}w_{vju}(L_{\phi,{\rm prt}}(E_u^*)+W_{\phi,\tau}a_{vju}+W_{\phi,{\rm surv}}z_{vju}^{\rm surv})\right)$ cùng cường độ hoạt động bị chặn dương $a_{vj}\in(0,2)$ trên từng nhóm $M_{vj}=\sum_{u:T_{vju}\ne\varnothing}w_{vju}>0$, mô hình tích lũy cộng tính phổ vai trò rồi chiếu trở lại $\mathcal S_d$ để giữ chuẩn $\|\Phi_v\|_2=\sqrt d$ cho mọi ứng viên mà không gây thiên lệch chuẩn nút bậc cao:

$$
a_{vj}=2\tanh\big(\log(1+M_{vj})\big)\,\sigma\big(L_{\phi,t}(\bar a_{vj})+w_{\phi,s}^\top\bar z_{vj}^{\rm surv}+w_{\phi,p}^\top\bar p_{vj}\big),\qquad
\Phi_v=\begin{cases}\operatorname{proj}_{\mathcal S_d}\!\Big(\sigma(L_{\phi,0}(E_v^*))\odot\Phi_v^0+\sum_{j:M_{vj}>0}a_{vj}\big(P_j(t)+S(\bar p_{vj})\big)\Big),& \sum_j M_{vj}>0,\\ \Phi_v^0,& \sum_j M_{vj}=0.\end{cases}
$$

Cạnh trùng trong cùng một đồ thị chỉ đặt một chỉ báo hiện diện. Hệ số truyền ngữ cảnh từ quan hệ $j$ sang $r$ là $m_{rj}=L_m(L_s(R_j(t))\odot\sigma(L_t(R_r(t))))$.

**Same và bóc tách đa cực bất biến hoán vị có cổng dung lượng dư ($M=80$).** Với độ tương thích cấu trúc bộ ba $\chi_{ujo}=\frac{1}{\sqrt d}\langle L_{\chi,s}(E_u^*)\odot\tanh(L_{\chi,r}(R_j(t))),\,W_{\chi,o}E_o^*\rangle$, kênh lặp trực tiếp điều biên đẳng hướng từng ứng viên bằng hệ số vô hướng dương $\beta_{sro}=\sigma\big(L_\beta(c_{sro})+w_{\beta,a}^\top a_{sro}+w_{\beta,z}^\top z_{sro}+w_{\beta,{\rm surv}}^\top z_{sro}^{\rm surv}+w_{\beta,{\rm sw}}^\top q_{-s,ro}^{\rm sw}+w_{\beta,{\rm load}}^\top q_{-s,ro}^{\rm load}+\chi_{sro}\big)\in(0,1)$ để bảo toàn góc $0^\circ$ với $E_o^*$ ($\tilde e_{sro}=\beta_{sro}E_o^*$). Bên cạnh cực tiên nghiệm tồn tại chính $H_S$, tối đa $M_{\rm eff}=\min(M,\,\max_{(u,j)}|\{o:T_{ujo}\ne\varnothing\}|)$ hướng bóc tách tuần tự ($h=1,\dots,M_{\rm eff}$) dùng chung một bộ trọng số chấm điểm bất biến hoán vị kết hợp khung dò đơn vị trực giao $\hat u_h=u_h/\|u_h\|_2$ ($\tau_{\rm peel}>4.5$, $\gamma_{\rm rep}>6\sqrt d$). Mỗi bước $h$ được chặn bởi dung lượng chưa bóc tách còn lại $r_{sro}^{(h)}=\max\big(0,\,1-C_{sro}^{(h-1)}\big)$ ($C_{sro}^{(0)}=0$) sao cho mọi cực dư thừa $h>|\{o:T_{sro}\ne\varnothing\}|$ tự động triệt tiêu chuẩn về $0$ mà không gây chất chồng cực trùng lặp hay phình tham số theo $M$:

$$
\eta_{sro}^{(0)}=w_\rho^\top a_{sro}+w_{\rho,z}^\top z_{sro}+w_{\rho,{\rm sw}}^\top q_{-s,ro}^{\rm sw}+w_{\rho,{\rm surv}}^\top z_{sro}^{\rm surv}+w_{\rho,{\rm load}}^\top q_{-s,ro}^{\rm load}+\chi_{sro}+\log w_{sro},\qquad
\alpha_{sro}^{(0)}=\frac{\exp\eta_{sro}^{(0)}}{\sum_{o':T_{sro'}\ne\varnothing}\exp\eta_{sro'}^{(0)}},\qquad
H_S=\sum_{o:T_{sro}\ne\varnothing}\alpha_{sro}^{(0)}\,\tilde e_{sro},
$$

$$
\pi_{sro}^{(h)}=\big\langle E_o^*\odot\tanh(L_{\rm mod}(R_r(t))),\,\hat u_h\big\rangle,\qquad
\eta_{sro}^{(h)}=w_{\eta,c}^\top c_{sro}+w_{\eta,a}^\top a_{sro}+w_{\eta,z}^\top z_{sro}+w_{\eta,{\rm sw}}^\top q_{-s,ro}^{\rm sw}+w_{\eta,{\rm surv}}^\top z_{sro}^{\rm surv}+w_{\eta,{\rm load}}^\top q_{-s,ro}^{\rm load}+\chi_{sro}+\log w_{sro}+\tau_{\rm peel}\pi_{sro}^{(h)}-\gamma_{\rm rep}C_{sro}^{(h-1)},
$$

$$
\tilde\alpha_{sro}^{(h)}=\frac{\exp\eta_{sro}^{(h)}}{\sum_{o':T_{sro'}\ne\varnothing}\exp\eta_{sro'}^{(h)}},\qquad
\alpha_{sro}^{(h)}=\tilde\alpha_{sro}^{(h)}\,\max\big(0,\,1-C_{sro}^{(h-1)}\big),\qquad
C_{sro}^{(h)}=\min\big(1,\,C_{sro}^{(h-1)}+\alpha_{sro}^{(h)}\big),
$$

$$
H_S^{(h)}=\sum_{o:T_{sro}\ne\varnothing}\alpha_{sro}^{(h)}\,\tilde e_{sro},\qquad
\bar\ell_q^{(0)}=\sum_{o:T_{sro}\ne\varnothing}\alpha_{sro}^{(0)}\log\alpha_{sro}^{(0)},\qquad
\bar\ell_q^{(h)}=\frac{\sum_{o:T_{sro}\ne\varnothing}\alpha_{sro}^{(h)}\log\alpha_{sro}^{(0)}}{\max\!\big(\varepsilon,\,\sum_{o:T_{sro}\ne\varnothing}\alpha_{sro}^{(h)}\big)}.
$$

**Cross.** Khác với kênh lặp trực tiếp, chuyển giao giữa hai quan hệ khác nhau $j\ne r$ cần biến đổi theo từng tọa độ trên $E^*$. Với cổng tọa độ $g_{ujo}=\sigma(L_c(c_{ujo})+L_a(a_{ujo}))$, $\hat e_{ujo}=E_o^*\odot g_{ujo}$ và hệ số truyền có dấu $T_{rj}^{\rm align}=\tanh\big(W_m^{\rm align}(\sigma(L_t^{\rm align}(R_r(t)))\odot L_s^{\rm align}(R_j(t)))\big)$, kênh này gồm tổng ngữ cảnh $H_C$ và tổng căn chỉnh tọa độ $H_C^{\rm align}$:

$$
H_C=\sum_{j\ne r}m_{rj}\odot\sum_{o:T_{sjo}\ne\varnothing}w_{sjo}\,c_{sjo},\qquad
H_C^{\rm align}=\sum_{j\ne r}T_{rj}^{\rm align}\odot\sum_{o:T_{sjo}\ne\varnothing}w_{sjo}\,\hat e_{sjo}.
$$

**Peer và hồi quy nhân đồng cấp đa khu vực không suy giảm.** Trong không gian ngữ cảnh, xét các đường cộng tác cùng vai trò $(s,j,a),(p,j,a),(p,j,b)$ với $p\ne s$ và $b\ne a$, chuẩn hóa theo tổng khối lượng nhân của các đích khác tại đồng cấp $(p,j)$ và tại neo chung $(j,a)$:

$$
M_{pj,-a}^{\rm tgt}=\sum_{b\ne a}w_{pjb},\qquad
\bar c_{pj,-a}=\begin{cases}\frac{1}{M_{pj,-a}^{\rm tgt}}\sum_{b\ne a}w_{pjb}\,c_{pjb},& N_{pj,-a}^{\rm tgt}>0,\\ 0,& N_{pj,-a}^{\rm tgt}=0,\end{cases}
$$

$$
M_{-s,ja}^{\rm anc}=\sum_{p\ne s}w_{pja},\qquad
\bar q_{-s,ja}=\begin{cases}\frac{1}{M_{-s,ja}^{\rm anc}}\sum_{p\ne s}\big(w_{pja}\,\sigma(W_Bc_{pja})\big)\odot\bar c_{pj,-a},& N_{-s,ja}^{\rm anc}>0,\\ 0,& N_{-s,ja}^{\rm anc}=0,\end{cases}\qquad
H_P=\sum_j m_{rj}\odot\sum_{a:T_{sja}\ne\varnothing}\big(w_{sja}\,\sigma(W_Ac_{sja})\big)\odot\bar q_{-s,ja}.
$$

Để suy diễn quy nạp cho truy vấn đích mới (`new_tail`) và cặp mới (`unseen_pair`) mà không làm hàng chục ứng viên đồng cấp triệt tiêu nhau thành một tâm khối mờ hay bị suy giảm chuẩn nhiều tầng, mô hình thực hiện **hồi quy nhân đồng cấp khử chính chủ thể trong số học chính xác kép (`float64`)** dọc theo đường đi $(s,j,a)\leftarrow(p,j,a)\rightarrow(p,r,o)$ ($p\ne s$), đồng thời phân hoạch đích đồng cấp trên $E^*$ thành $M_p=8$ khu vực cực trực giao $\hat v_1,\dots,\hat v_{M_p}\in\mathbb S^{d-1}$. Với trọng số đặc hiệu bậc neo nghịch đảo $\hat w_{uja}=d_{ja}^{-1}(0.5+\sigma(L_{\rm anc}(c_{uja})))$, ánh xạ nhân dương chuẩn hóa $\psi(u)\in\mathbb R_+^{K_p}$ và cổng phân khu vực $g_{pro,k}^{\rm sec}=\operatorname{softmax}_k\big(\tau_{\rm sec}\langle E_o^*/\sqrt d,\,\hat v_k\rangle\big)$, mỗi truy vấn thu được vector vai trò chuẩn hóa $\tilde p_q\in\mathbb R^d$ cùng $M_p$ cực khu vực đồng cấp $\tilde p_{q,k}^E\in\mathbb R^d$ và khối lượng khu vực $m_{q,k}^{\rm sec}\ge 0$:

$$
\bar\phi_{pr}=\frac{\sum_{o:T_{pro}\ne\varnothing}\tilde w_{pro}\,\Phi_o}{\sum_{o:T_{pro}\ne\varnothing}\tilde w_{pro}},\qquad
\bar e_{pr,k}=\frac{\sum_{o:T_{pro}\ne\varnothing}\tilde w_{pro}\,g_{pro,k}^{\rm sec}\,E_o^*}{\sum_{o:T_{pro}\ne\varnothing}\tilde w_{pro}},\qquad
\bar\mu_{pr,k}=\frac{\sum_{o:T_{pro}\ne\varnothing}\tilde w_{pro}\,g_{pro,k}^{\rm sec}}{\sum_{o:T_{pro}\ne\varnothing}\tilde w_{pro}},
$$

$$
\Omega_q(X)=\sum_j\gamma_{rj}^{\rm peer}\sum_{a:T_{sja}\ne\varnothing}\hat w_{sja}\sum_{p\ne s:\,T_{pja}\ne\varnothing,\,T_{pr}\ne\varnothing}\hat w_{pja}\,\langle\psi(s),\psi(p)\rangle\,X_{pr},
$$

$$
\tilde p_q=\begin{cases}S\!\left(\dfrac{\Omega_q(\bar\phi)}{\Omega_q(1)}\right),& \Omega_q(1)>\varepsilon,\\ 0,& \text{ngược lại},\end{cases}\qquad
m_{q,k}^{\rm sec}=\Omega_q(\bar\mu_{\cdot,k}),\qquad
\tilde p_{q,k}^E=\begin{cases}S\!\left(\dfrac{\Omega_q(\bar e_{\cdot,k})}{m_{q,k}^{\rm sec}}\right),& m_{q,k}^{\rm sec}>\varepsilon,\\ 0,& \text{ngược lại},\end{cases}
$$

$$
H_R^{\rm align}=\begin{cases}\dfrac{\sum_{p\ne s}\sum_{o:T_{pro}\ne\varnothing}w_{pro}\,\sigma(L_{\rm rng}(c_{pro}))\,\Phi_o}{\sum_{p\ne s}\sum_{o:T_{pro}\ne\varnothing}w_{pro}},& \exists p\ne s:\,T_{pr}\ne\varnothing,\\ 0,& \text{ngược lại}.\end{cases}
$$

### 4.3. Điều kiện hóa theo truy vấn

Đặt $p_q=W_sE_s^*\odot\tanh(W_rR_r(t))$. Với $k\in\{S,C,P\}$, mô hình co từng tổng ngữ cảnh $H_k$ một lần qua $S(H_k)$ rồi tính $u_k=U_kS(H_k)$. Vì $H_S$ và $H_S^{(h)}$ đã là tổ hợp lồi trực tiếp của các vector thuộc quả cầu bán kính $\sqrt d$, chương trình giữ nguyên biên độ nguyên bản $\tilde s_q=H_S$, $\tilde s_q^{(h)}=H_S^{(h)}$, đồng thời truyền chữ ký bền bỉ $v_r^{\rm pers}$, $M_p$ cực đồng cấp $(\tilde p_{q,k}^E,m_{q,k}^{\rm sec})$ và trung bình có trọng số $\tilde p_q^E$ sang bộ giải mã:

$$
h_q=\sum_k u_k\odot\sigma((V_kp_q)\odot u_k),\qquad \tilde s_q=H_S,\qquad \tilde s_q^{(h)}=H_S^{(h)},\qquad \tilde c_q=S(H_C^{\rm align}),\qquad \tilde r_q=S(H_R^{\rm align}).
$$

## 5. Biểu diễn thời gian, giải mã và hàm mục tiêu

Gọi $\mathcal A_{sr}=\bigcup_o T_{sro}$. Kênh thời gian đếm mỗi thời điểm hoạt động của cặp $(s,r)$ một lần, kể cả khi có nhiều đích đồng thời. Các bộ ba lịch sử giữ riêng biểu diễn độ trễ của từng đích.

$$
a_q=\sum_{\tau\in\mathcal A_{sr}}K_r(\tau)\ell_{i(\tau)},\qquad
T_q=\sigma(L_B(p_q))\odot\Delta R_r+\sigma(L_C(p_q))\odot a_q.
$$

Cặp chưa xuất hiện có $a_q=0$ và vẫn có thể nhận tín hiệu từ quan hệ. Mô hình tính $p_q$ trước khi đọc bộ nhớ đối tượng. Quan hệ cấp truy vấn được xác định bởi

$$
R_q^{\rm obj}=\operatorname{Retr}_{R_r(t)}\big(\sigma(L_Q(p_q))\odot b_q\big).
$$

SphericalQueryDecoder giải mã truy vấn bằng tương tác song tuyến phân rã hạng $m=4d$ trên hai không gian cầu đồng bộ — không gian định danh điểm $E^*$ và không gian phổ vai trò $\Phi$ — mà không dùng tích chập một chiều trên chỉ số tọa độ hay chuẩn hóa theo lô. Ký hiệu ánh xạ dương trơn $\phi_+(x)=\log(1+\exp x)$ và phép chiếu trực giao lên phần bù của $\tilde s_q$ là $\mathcal P_{\tilde s_q}^\perp(x)=x-\frac{\langle x,\tilde s_q\rangle}{\|\tilde s_q\|^2}\tilde s_q$ khi $\|\tilde s_q\|^2>\varepsilon$ (giữ nguyên $x$ khi $\|\tilde s_q\|^2\le\varepsilon$). Đặt $\tilde c_q^\perp=\mathcal P_{\tilde s_q}^\perp(\tilde c_q)$, $\tilde p_q^{E,\perp}=\mathcal P_{\tilde s_q}^\perp(\tilde p_q^E)$ và $\tilde p_{q,k}^{E,\perp}=\mathcal P_{\tilde s_q}^\perp(\tilde p_{q,k}^E)$. Hướng cấu trúc nền dùng chung và ngữ cảnh truy vấn có tích hợp chữ ký bền bỉ $v_r^{\rm pers}$ là

$$
u_q=\operatorname{GELU}(U_sE_s^*+U_hh_q+b_u),\qquad
v_q=\tanh(V_rR_q^{\rm obj}+V_tT_q+b_v),
$$

$$
g_q=W_o\,\operatorname{Drop}(u_q\odot v_q)+W_d(E_s^*\odot R_q^{\rm obj})+W_hh_q+W_tT_q,\qquad
c_q=\operatorname{GELU}(C_sE_s^*+C_rR_q^{\rm obj}+C_tT_q+C_pv_r^{\rm pers}+b_c),
$$

$$
\gamma_q=\sigma\big(L_\gamma(c_q)+W_{\gamma,a}a_q+W_{\gamma,c}\tilde c_q^\perp\big),\qquad
z_q^{\rm base}=\phi_+(L_\kappa(c_q))\odot\operatorname{LN}(g_q)+\gamma_q\odot\tilde c_q^\perp.
$$

Họ quy nạp (`m = ind`) kế thừa trực tiếp nền cấu trúc $z_q^{\rm base}$ (nhờ đó luôn nhận tín hiệu học từ toàn bộ các sự kiện huấn luyện mà không bị đói đạo hàm), cộng độ lệch định danh điểm kèm lực đẩy chống lặp trơn $-\phi_+(L_{\rm anti}(c_q)+W_{\rm anti}v_r^{\rm pers})\odot\tilde s_q$ để hạ năng lượng các đích cũ trên các quan hệ sự kiện tức thời một lần, đồng thời kết hợp hỗn hợp con đa khu vực đồng cấp trên $(M_p+1)$ hướng điểm với phổ vai trò $z_q^{\rm sig}$ trên $\Phi$:

$$
g_q^{\rm ind}=W_o^{\rm ind}\,\operatorname{Drop}(u_q^{\rm ind}\odot v_q^{\rm ind})+W_d^{\rm ind}(E_s^*\odot R_q^{\rm obj}),\qquad
z_q^{\rm core}=z_q^{\rm base}+\phi_+\big(L_\kappa^{\rm ind}(c_q)\big)\odot\operatorname{LN}(g_q^{\rm ind})-\phi_+\big(L_{\rm anti}(c_q)+W_{\rm anti}v_r^{\rm pers}\big)\odot\tilde s_q,
$$

$$
z_q^{\rm ind,0}=z_q^{\rm core}+\phi_+\big(L_{p,e}(c_q)+W_{p,e}\tilde p_q^{E,\perp}\big)\odot\tilde p_q^{E,\perp},\qquad
z_q^{{\rm ind},k}=z_q^{\rm core}+\phi_+\big(L_{p,e}(c_q)+W_{p,e}\tilde p_{q,k}^{E,\perp}\big)\odot\tilde p_{q,k}^{E,\perp}\quad (k=1,\dots,M_p),
$$

$$
z_q^{\rm sig}=\phi_+\big(L_\kappa^{\rm sig}(c_q)\big)\odot\operatorname{LN}(g_q^{\rm sig})+\phi_+\big(L_p(c_q)+W_p\tilde p_q\big)\odot\tilde p_q+\phi_+\big(L_r(c_q)+W_r^{\rm rng}\tilde r_q\big)\odot\tilde r_q,
$$

$$
p_{q,{\rm ind}}(v)=\begin{cases}(1-\lambda_q^{\rm peer})\,\operatorname{softmax}_v\!\Big(\dfrac{\langle z_q^{\rm ind,0},E_v^*\rangle+\langle z_q^{\rm sig},\Phi_v\rangle}{\sqrt d}\Big)+\lambda_q^{\rm peer}\sum_{k=1}^{M_p}\frac{m_{q,k}^{\rm sec}}{\sum_j m_{q,j}^{\rm sec}}\,\operatorname{softmax}_v\!\Big(\dfrac{\langle z_q^{{\rm ind},k},E_v^*\rangle+\langle z_q^{\rm sig},\Phi_v\rangle}{\sqrt d}\Big),& \sum_k m_{q,k}^{\rm sec}>\varepsilon,\\[8pt] \operatorname{softmax}_v\!\Big(\dfrac{\langle z_q^{\rm ind,0},E_v^*\rangle+\langle z_q^{\rm sig},\Phi_v\rangle}{\sqrt d}\Big),& \text{ngược lại}.\end{cases}
$$

**Hỗn hợp đa cực chia sẻ tham số chuẩn hóa hàm phân hoạch theo từng cực và phân tầng động.** Toàn bộ $M$ cực bóc tách chia sẻ cùng một ánh xạ nồng độ bất biến hoán vị $z_q^{(h)}=z_q^{\rm base}+\phi_+(L_{\alpha,{\rm sh}}(c_q)+W_\beta\tilde s_q^{(h)})\odot\tilde s_q^{(h)}$ ($h=1,\dots,M$) bên cạnh $z_q^{(0)}=z_q^{\rm base}+\phi_+(L_\alpha(c_q)+W_\alpha\tilde s_q)\odot\tilde s_q$. Tầng trộn họ $2$ chiều $\pi_q^{\rm fam}=(\pi_{q,{\rm same}},\pi_{q,{\rm ind}})$ chỉ phụ thuộc bao hình chuẩn cực đại cùng chữ ký bền bỉ $v_r^{\rm pers}$ nên hoàn toàn bất biến với số cực $M$ và bội số đích $k$; trong khi tầng nội bộ $\tilde\pi_{q,m}$ cộng tự nhiên $2\log(\|\tilde s_q^{(m)}\|_2/\sqrt d)$ để tắt toàn bộ các cực rỗng $\|\tilde s_q^{(m)}\|_2=0$ và cho phép chỉ tính toán trên tiền tố cực hoạt động ($16$ cực cho đa số truy vấn, mở rộng đến $M=80$ cho các truy vấn phân nhánh lớn):

$$
\xi_{q,m}^0=w_{\pi,s}^\top\tilde s_q^{(m)}+w_{\pi,n}\frac{\|\tilde s_q^{(m)}\|_2}{\sqrt d},\qquad
\pi_q^{\rm fam}=\operatorname{softmax}\!\Big(\big(L_\pi(c_q)+W_{\pi,a}a_q+W_{\pi,p}v_r^{\rm pers}\big)_0+\max_{0\le m\le M}\xi_{q,m}^0,\;\big(L_\pi(c_q)+W_{\pi,a}a_q+W_{\pi,p}v_r^{\rm pers}\big)_1+w_{\pi,{\rm sig}}^\top z_q^{\rm sig}+w_{\pi,{\rm ent}}^\top z_q^{\rm ind,0}\Big),
$$

$$
\tilde\pi_{q,m}=\frac{\exp\!\Big(\xi_{q,m}^0+2\log\frac{\max(\varepsilon,\|\tilde s_q^{(m)}\|_2)}{\sqrt d}+\alpha_{\rm pr}\bar\ell_q^{(m)}\Big)}{\sum_{j=0}^M\exp\!\Big(\xi_{q,j}^0+2\log\frac{\max(\varepsilon,\|\tilde s_q^{(j)}\|_2)}{\sqrt d}+\alpha_{\rm pr}\bar\ell_q^{(j)}\Big)},\qquad
f_q(v)=\log\!\left(\pi_{q,{\rm same}}\sum_{m=0}^M\tilde\pi_{q,m}\,\operatorname{softmax}_v\!\Big(\frac{\langle z_q^{(m)},E_v^*\rangle}{\sqrt d}\Big)+\pi_{q,{\rm ind}}\,p_{q,{\rm ind}}(v)\right).
$$

Vì mỗi thành phần đã là phân phối xác suất hợp lệ trên $\mathcal E$ và tổng trọng số trộn bằng $1$, $f_q(v)$ chính xác là log-xác suất chuẩn hóa toàn miền. Khi cặp $(s,r)$ có tối đa một đích lịch sử trực tiếp ($\|\tilde s_q^{(2)}\|_2=0$), họ lặp thu gọn về một hướng đơn đỉnh $z_q^{\rm single}$ hợp nhất với $p_{q,{\rm ind}}$.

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

Cấu hình mặc định sử dụng YAGO, $d=32$, $L=2$, $K=16$, $M=80$ hướng bóc tách lặp phân tầng động ($M_p=8$ khu vực cực đồng cấp) và dropout 0,2. Mỗi lô ứng với một đồ thị theo thời gian. AdamW cập nhật tham số với tốc độ học ban đầu $10^{-3}$. Khi có tập xác thực, MRR thực thể đã lọc quyết định việc lưu mô hình và điều chỉnh tốc độ học.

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

Ô cuối tạo bốn cấu hình gồm mô hình đầy đủ và ba biến thể lần lượt bỏ Same, Cross hoặc Peer. Mỗi cấu hình cần được khởi tạo và huấn luyện độc lập với cùng phân hoạch dữ liệu, tập hạt giống ngẫu nhiên và quy tắc chọn mô hình. Việc bỏ Same vẫn giữ kênh thời gian cấp truy vấn. So sánh MRR chung và MRR từng nhóm để đánh giá ảnh hưởng của mỗi nguồn.
