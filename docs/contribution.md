# 1. RELATE và bài toán dự đoán thực thể

Cho chuỗi đồ thị $G_\tau$ đã quan sát tại các thời điểm $\tau<t$, RELATE ước lượng phân phối $P(o\mid s,r,t,\mathcal H_t)$ trên tập thực thể $\mathcal E$. Mỗi cạnh $(s,r,o)$ có một cạnh nghịch đảo $(o,r^{-1},s)$. Hai hướng có vai trò riêng trong quá trình truyền thông điệp.

Mô hình dùng tối đa $L=2$ đồ thị gần nhất để cập nhật trạng thái thực thể và tối đa $K=16$ đồ thị để mô tả lịch sử quan hệ và truy vấn. Ký hiệu $E_L$ chỉ bảng thực thể sau tiến hóa, $R^0$ là bảng quan hệ cơ sở và $E^*$ là bảng thực thể sau khi tích hợp động lực quan hệ. Bộ giải mã bảo toàn hệ tọa độ trên mặt cầu và dùng chung các biểu diễn ứng viên cho toàn bộ tập thực thể.

# 2. Tiến hóa thực thể trên mặt cầu

Trong cấu hình mặc định, các trạng thái không suy biến thuộc $\mathcal S_d=\{x\in\mathbb R^d:\|x\|^2=d\}$. Phép chiếu lên không gian tiếp tuyến tại $x$ và phép co về mặt cầu được xác định bởi

$$
\Pi_x(v)=v-\frac{\langle x,v\rangle}{d}x,\qquad
\operatorname{Retr}_x(v)=\frac{x+\Pi_x(v)}{\sqrt{1+\|\Pi_x(v)\|^2/d}}.
$$

Do $x$ vuông góc với $\Pi_x(v)$, bình phương chuẩn của tử số bằng $d+\|\Pi_x(v)\|^2$. Do đó phép co bảo toàn bán kính $\sqrt d$ trong số học chính xác.

## 2.1. Truyền thông điệp theo quan hệ

Với cạnh $j\xrightarrow{r}i$, mỗi lớp RGCN xác định cực $u_r$ bằng cách chiếu $W_nR_r^0$ lên mặt cầu. Ánh xạ logarit biểu diễn trạng thái nguồn trong không gian tiếp tuyến tại cực. Cổng vector điều tiết thông điệp theo trạng thái đích và cực quan hệ, đồng thời trọng số chú ý tiếp tuyến theo quan hệ thay thế phép trung bình đều $1/\deg(i)$ để chống triệt tiêu vector ở các thực thể bậc cao:

$$
v_{jr}=L_v(\operatorname{Log}_{u_r}x_j),\qquad
g_{jri}=W_vv_{jr}+W_ix_i+b,\qquad
m_{jri}=\Pi_{u_r}\big[v_{jr}\odot\sigma(g_{jri})\big],
$$

$$
e_{jri}=\frac{\langle g_{jri},\,W_au_r\rangle}{\sqrt d},\qquad
\alpha_{jri}=\frac{\exp e_{jri}}{\sum_{(j',r')\to i}\exp e_{j'r'i}}.
$$

Với $m\in T_u\mathcal S_d$ và $d+\langle u,x\rangle>0$, phép vận chuyển song song dọc đường trắc địa ngắn nhất có dạng

$$
\operatorname{PT}_{u\to x}(m)
=m-\frac{\langle m,x\rangle}{d+\langle u,x\rangle}(u+x).
$$

Lớp tổng hợp tổ hợp lồi $\sum_{(j,r)\to i}\alpha_{jri}\operatorname{PT}_{u_r\to x_i}(m_{jri})\in T_{x_i}\mathcal S_d$ bảo toàn chuẩn đẳng cự trước bước co cầu. Khi mẫu số không vượt quá $d\varepsilon_{\rm mach}$, chương trình giữ nguyên vector để tránh phép chia gần suy biến. Khi hướng logarit tại điểm đối cực không xác định được, chương trình trả về vector không và đánh dấu trường hợp đó trong dữ liệu chẩn đoán.

## 2.2. Cập nhật trạng thái theo thời gian

Hai lớp RGCN liên tiếp tạo trạng thái đề xuất $\tilde x$. Lớp thứ nhất áp dụng GELU và dropout trước phép co. Với $\delta=\operatorname{Log}_x\tilde x$, trạng thái cục bộ sau mỗi bước là

$$
x'=\operatorname{Retr}_x\big(\sigma(W_xx+W_\delta\delta+b)\odot\delta\big).
$$

RolePropagation tổng hợp dịch chuyển trung bình của các thực thể theo từng vai trò có hướng đang hoạt động để quy mô tín hiệu không bị phình đại theo tần suất vai trò, rồi lấy trung bình các thông điệp nhận được theo số vai trò lịch sử đủ điều kiện của từng nút. Tiến hóa cấu trúc cục bộ chỉ quan sát đúng $L$ lát cắt gần nhất $[G_{t-L},\dots,G_{t-1}]$ mà không cuộn lén các trạng thái ngoài cửa sổ hay dùng cơ chế tự chú ý; toàn bộ động lực dài hạn và lịch sử ngoài cửa sổ được tách bạch sang RATK và Module 3. RATK đọc bảng $E_L$ sau bước cập nhật cuối.

# 3. Động lực quan hệ và trọng số theo độ trễ

RATK sử dụng cùng một bảng $E_L$ để mã hóa các sự kiện trong cửa sổ toàn cục. Với $x_{ir}=\operatorname{Log}_{R_r^0}E_{L,i}$, mỗi sự kiện đóng góp một vector $f_{sro}$. Thống kê của quan hệ tại thời điểm $\tau$ là $u_{r,\tau}$.

$$
f_{sro}=\phi_+\big(L_s(x_{sr})\odot L_o(x_{or})\big),\qquad
u_{r,\tau}=\log\left(1+\sum_{(s,r,o)\in G_\tau}f_{sro}\right).
$$

Mỗi sự kiện gốc được mã hóa một lần theo mỗi hướng. Các lần quan sát lặp lại đều tham gia tổng. Khi quan hệ vắng mặt, đầu vào tại bước đó bằng không.

## 3.1. Bốn toán tử thời gian

- **Short và Long** cùng dùng truy hồi $M_\tau=\rho\odot M_{\tau-1}+(1-\rho)\odot u_{r,\tau}$ với trạng thái đầu bằng không. Các hệ số $\rho_L=\sigma(L_L(R_r^0))$ và $\rho_S=\rho_L\odot\sigma(L_S(R_r^0))$ bảo đảm $\rho_S\leq\rho_L$ theo từng chiều.
- **Burst** dùng hệ số $\rho_S$ với đầu vào $u_{r,\tau}\odot\sigma(W_+u_{r,\tau}-W_-M^L_{\tau-1}+b)$. Hai ma trận có phần tử dương qua ánh xạ trơn $\phi_+(x)=\log(1+\exp x)$. Trạng thái Long được đọc trước khi tiếp nhận quan sát hiện tại.
- **Periodic** chiếu chuỗi lên các thành phần sin và cos với pha $2\pi k(t-\tau)/(K\Delta t)$, $1\leq k\leq\lfloor K/2\rfloor$. Cổng học từ hai hệ số Fourier và quan hệ cơ sở điều tiết từng tần số. $\Delta t$ là khoảng thời gian tham chiếu của tập dữ liệu.

## 3.2. Tổng hợp dịch chuyển và ước lượng trọng số

Ký hiệu $S(v)=v/\sqrt{1+\|v\|^2/d}$. Với trạng thái cuối của toán tử $k$, đặt $d_k=S(W_kM^k)$. Mỗi toán tử đóng góp một vector tiếp tuyến.

$$
\Delta R_r=\sum_k\Pi_{R_r^0}\big[\sigma(L_{g,k}(R_r^0)+W_hd_k)\odot d_k\big],\qquad
R_r(t)=\operatorname{Retr}_{R_r^0}(\Delta R_r).
$$

Hai phép chiếu của $R_r^0$ và $\Delta R_r$ tạo điểm theo vị trí trễ. Softmax trên các vị trí có quan hệ $r$ cho trọng số $K_r(\tau)$. Nếu $r$ vắng trong cả cửa sổ, miền chuẩn hóa gồm mọi vị trí hiện có. Nếu cửa sổ rỗng, vector trọng số rỗng. Hệ số duy trì của Short và Long mô tả bộ nhớ nội tại. Hình dạng của $K_r$ còn phụ thuộc vào cả bốn toán tử và phép chiếu đầu ra.

## 3.3. Phân tách động lực quan hệ và phân phối đối tượng LSO

RATK chịu trách nhiệm chuyên biệt cho động lực học cấp quan hệ $(R_r(t),\Delta R_r,K_r(\tau))$ từ bảng cấu trúc cục bộ $E_L$. Toàn bộ việc ước lượng phân phối đối tượng loại trừ chủ thể $P(o\mid r,\text{lịch sử},s'\ne s)$ được hợp nhất về một cơ chế duy nhất $\mu_r^{(-s)}$ tại Module 3 trên bảng thực thể đã neo $E^*$ và phổ vai trò $\Phi$, vừa rút trích đồng thời cặp moment $(\tilde r_q,\tilde r_q^E)$ vừa cung cấp bước điều chỉnh tiếp tuyến đã đổi khung $b_q=\Pi_{R_r(t)}\big(L_F(\tilde r_q^E)\big)$ từ không gian thực thể sang không gian tiếp tuyến quan hệ cho $R_q^{\rm obj}$ mà không lặp lại bước gom nhóm LSO ở hai module.

# 4. Tích hợp động lực quan hệ và mã hóa lịch sử

## 4.1. Bảng thực thể dùng chung và neo định danh cầu

Với thực thể $i$ và vai trò có hướng $j$, đặt $w_{ij}=\sum_{\tau:\,i\text{ giữ vai trò }j}K_j(\tau)$. Mỗi vai trò được tính một lần trong một đồ thị, bất kể số cạnh tương ứng. Đặt $e_i=E_{L,i}$ và $v_{ij}=\operatorname{PT}_{R_j^0\to e_i}(\Delta R_j)$. Trạng thái thực thể sau khi tích hợp chuyển động quan hệ $\tilde E_i$ được neo trở lại định danh cầu ban đầu $E_i^0=\operatorname{proj}_{\mathcal S_d}(E_{\text{in},i})$ qua cổng chuyển tiếp Riemann học được để ngăn các thực thể cùng vai trò co cụm về một điểm trên $\mathcal S_d$:

$$
\tilde E_i=\operatorname{Retr}_{e_i}\left(\sum_j w_{ij}\,\sigma(W_e e_i\odot W_v v_{ij})\odot v_{ij}\right),\qquad
\delta_i^0=\operatorname{Log}_{E_i^0}\tilde E_i,\qquad
E_i^*=\operatorname{Retr}_{E_i^0}\big(\sigma(W_0 E_i^0+W_\delta^0\delta_i^0+b_0)\odot\delta_i^0\big).
$$

Thực thể chưa xuất hiện trong cả hai cửa sổ có $\tilde E_i=E_i^0$ ($\delta_i^0=0$) nên giữ nguyên định danh điểm $E_i^*=E_i^0$ hoàn toàn sắc nét, trong khi lịch sử vai trò tích lũy trước cửa sổ ($\tau<t-K$) được tách riêng sang không gian phổ vai trò trực giao $\Phi_i$ qua cổng học được theo từng vai trò.

## 4.2. Quỹ đạo sự kiện đồng hồ RATK thống nhất, mặt cầu kép và phép truyền bằng chứng trực giao (ROET)

Thay cho các bảng nhúng độ trễ rời rạc, toàn bộ sự kiện trong và ngoài cửa sổ dùng chung cơ sở đồng hồ đa thang RATK liên tục $\psi_j(\delta)\in\mathbb R^d$ ($\delta\ge 1$, với $\delta=1$ ứng với khe gần nhất $H-1$). Mỗi bộ ba phân biệt $(u,j,o)$ trong cửa sổ có chỉ báo hiện diện nhị phân $p_{ujo}(\tau)\in\{0,1\}$, khe xuất hiện gần nhất $\tau_{\rm last}=\max\{\tau:p_{ujo}(\tau)=1\}$ (độ trễ $\delta_{\rm last}=H-\tau_{\rm last}$), khối lượng nhân thời gian liên tục qua biên cửa sổ $w_{ujo}=\sum_\tau p_{ujo}(\tau)K_j(\tau)+w_{ujo}^{\rm pre}$, quỹ đạo tích lũy $\tau_{ujo}=\sum_\tau p_{ujo}(\tau)(K_j(\tau)+1)\psi_j(H-\tau)$, tương phản sinh tồn–rơi rụng $v_{ujo}^{\rm surv}=\sum_\tau(\operatorname{surv}_{ujo}(\tau)-\operatorname{drop}_{ujo}(\tau))\psi_j(H-\tau)$ và quỹ đạo cạnh tranh loại trừ chủ thể $\bar\tau_{-u,jo}$:

$$
t_{ujo}^{\rm traj}=L_J(R_j(t))+\psi_j(\delta_{\rm last})W_{\rm last}+v_{ujo}^{\rm surv}W_{\rm surv},\qquad
c_{ujo}=\operatorname{GELU}\big(L_o(E_o^*)+\tau_{ujo}+t_{ujo}^{\rm traj}+\bar\tau_{-u,jo}W_{\rm lso}\big),
$$

nối trơn với các sự kiện ngoài cửa sổ ($\delta_{\rm last}>K$, nơi $v^{\rm surv}=0$ và $\tau^{\rm out}=\psi_j(\delta_{\rm last})$). Độ dẫn log thống nhất trên cạnh là $\ell_{\rm edge}(e)=\log w_e+\log\sigma(L_{\rm amp}(c_e)+s_{\rm struct})$.

**Chữ ký bền bỉ so với đổi ngôi theo quan hệ $v_r^{\rm pers}$ và theo cặp $v_{sr}^{\rm pers}$.** Trên mọi bước chuyển tiếp $\tau-1\to\tau$ ($1\le\tau<H$), mô hình đối chiếu trực tiếp phần duy trì với khởi phát mới trên cơ sở đồng hồ $\psi_j(H-\tau)$ rồi lấy trung bình chuẩn hóa theo vai trò $j$ và theo nhóm $(s,r)$ trước khi co bán kính qua $S(\cdot)$.

**Phổ vai trò trực giao trên mặt cầu $\Phi\in\mathcal S_d^{|\mathcal E|\times d}$.** Với cơ sở phổ vai trò trực giao $P_j^0\in\mathcal S_d$ được điều biến bởi quan hệ động $P_j(t)=\operatorname{proj}_{\mathcal S_d}(P_j^0+R_j(t)W_{\phi,{\rm role}})$ và trung bình đối tác $\bar p_{vj}=\tanh\!\left(\frac{1}{M_{vj}}\sum_{u:T_{vju}\ne\varnothing}w_{vju}(L_{\phi,{\rm prt}}(E_u^*)+\tau_{vju}W_{\phi,\tau})\right)$, cực phổ vai trò thực nghiệm của thực thể $v$ được rút cầu với trạng thái nền $\Phi_v^0$ qua cổng chuyển tiếp Riemann `StateTransitionGate` trên $\mathcal S_d$ ($\|\Phi_v\|_2=\sqrt d$, bảo toàn $\Phi_v=\Phi_v^0$ cho thực thể lạnh).

**Truyền bằng chứng theo đường đi.** Same và Cross dùng một cạnh. Peer dùng đường hai cạnh hoặc đường cộng tác $s \xrightarrow{j} a \xrightarrow{j^{-1}} p \xrightarrow{r} o$ với $p\ne s$. Với $x=R_r^*$, $y=R_\rho^*$, phép đổi hệ $Q=H_{x+y}H_x$ dùng phản xạ Householder $H_u$ (khi $x=-y$, quy ước $H_0=I$). Toán tử trực giao $A_e=Q^\top B_eQ$ trong [roet.py](../roet.py) truyền bằng chứng từ đích về chủ thể theo $A_{e_1}\cdots A_{e_k}E_o^*$ bảo toàn chuẩn trên từng đường đi, kết hợp chuẩn hóa chuyển tiếp Markov tại nút cầu nối. Miền đích loại trừ chủ thể trên mặt cầu kép $(\Phi,E^*)$ cho bởi:

$$
\big(\tilde r_q,\,\tilde r_q^E\big)=\begin{cases}\left(S\!\left(\dfrac{\sum_{p\ne s,o}\tilde w_{pro}\Phi_o}{\sum_{p\ne s,o}\tilde w_{pro}}\right),\;S\!\left(\dfrac{\sum_{p\ne s,o}\tilde w_{pro}E_o^*}{\sum_{p\ne s,o}\tilde w_{pro}}\right)\right),& \exists p\ne s:\,T_{pr}\ne\varnothing,\\ (0,0),& \text{ngược lại}.\end{cases}
$$

**Hợp nhất bằng chứng ROET và quỹ đạo đồng hồ khả vi toàn phần trên $\mathcal U_q=\mathcal C_{\rm same}\cup\mathcal C_{\rm cross}\cup\mathcal C_{\rm peer}$ (không cắt cứng Top-$K$).** Với trọng số hậu nghiệm đường đi $w_p=\operatorname{softmax}_{p\in\mathcal E(q,o)}(\ell_p)$ và tổng khối lượng log $u_{q,o}^{\rm log}=\log\sum_{p\in\mathcal E(q,o)}\exp(\ell_p)$, mô hình tách biệt độ suy giảm hợp lực pha Rayleigh $\bar R_{q,o}^2=\frac{1}{d}\|\bar z_{q,o}^{\rm roet}\|_2^2\in(0,1]$ trong tiên nghiệm log hiệu dụng với hai thành phần vector chuẩn $\mathcal O(\sqrt d)$ không bị dìm biên độ bởi $\exp(u_{q,o}^{\rm log})$ — hướng thực thể chuyển khung $\bar z_{q,o}^{\rm roet}=\sum_p w_p z_p$ và quỹ đạo thời gian–quan hệ bất biến theo định danh thực thể $\bar t_{q,o}^{\rm traj}=\sum_p w_p t_p^{\rm traj}$:

$$
p_q=(E_s^*W_s)\odot\tanh(R_r(t)W_r),\qquad q_q^{\rm traj}=\tanh\!\big(L_{\rm traj}(R_r(t))+a_q W_{\rm act}\big),\qquad u_{q,o}=u_{q,o}^{\rm log}+\tfrac{1}{2}\log\bar R_{q,o}^2+s_{q,o}^{\rm dual},
$$

$$
z_{q,o}^{\rm base}=\tanh\!\big(L_{\rm ev}(p_q)\big)\odot S(\bar z_{q,o}^{\rm roet})+q_q^{\rm traj}\odot S(\bar t_{q,o}^{\rm traj}),\qquad z_{q,o}=z_{q,o}^{\rm base}+\operatorname{GELU}(z_{q,o}^{\rm base})W_{\rm fuse}.
$$

Nhờ $\bar t_{q,o}^{\rm traj}$ không phụ thuộc hướng ngẫu nhiên $E_o^*\in\mathcal S_d$ và không bị nhân co bởi $\exp(u_{q,o}^{\rm log})$, các sự kiện mới chuyển trạng thái tại $t-1$ (`count = 1`) giữ nguyên biên độ tín hiệu đồng hồ để vượt qua các đích cũ tích lũy nhiều kỳ nhưng đã ngưng xuất hiện.

## 4.3. Tổng hợp ngữ cảnh truy vấn

Đặt $p_q=(E_s^*W_s)\odot\tanh(R_r(t)W_r)$. Với $k\in\{S,C,P\}$, mô hình co từng tổng ngữ cảnh $H_k$ qua $S(H_k)$ rồi tính $u_k=S(H_k)U_k$ và cổng điều kiện hóa truy vấn:

$$
h_q=\sum_{k\in\{S,C,P\}} u_k\odot\sigma((p_qV_k)\odot u_k).
$$

# 5. Biểu diễn thời gian, giải mã và hàm mục tiêu

Gọi $\mathcal A_{sr}=\bigcup_o T_{sro}$. Kênh thời gian đếm mỗi thời điểm hoạt động của cặp $(s,r)$ một lần, kể cả khi có nhiều đích đồng thời. Các bộ ba lịch sử giữ riêng biểu diễn độ trễ của từng đích.

$$
a_q=\sum_{\tau\in\mathcal A_{sr}}K_r(\tau)\ell_{i(\tau)},\qquad
T_q=\sigma(L_B(p_q))\odot\Delta R_r+\sigma(L_C(p_q))\odot a_q.
$$

Cặp chưa xuất hiện có $a_q=0$ và vẫn có thể nhận tín hiệu từ quan hệ. Mô hình dùng chung tương tác $p_q$ và bước tiếp tuyến đối tượng LSO đã đổi khung $b_q=\Pi_{R_r(t)}\big(L_F(\tilde r_q^E)\big)$ từ phân phối $\mu_r^{(-s)}$ của Module 3. Quan hệ cấp truy vấn được xác định bởi

$$
R_q^{\rm obj}=\operatorname{Retr}_{R_r(t)}\big(\sigma(L_Q(p_q))\odot b_q\big).
$$

SphericalQueryDecoder giải mã truy vấn bằng tương tác song tuyến phân rã hạng $m=4d$ trên hai không gian cầu đồng bộ — không gian định danh điểm $E^*$ và không gian phổ vai trò $\Phi$ — mà không dùng tích chập một chiều trên chỉ số tọa độ hay chuẩn hóa theo lô. Ký hiệu ánh xạ dương trơn $\phi_+(x)=\log(1+\exp x)$ và phép chiếu trực giao lên phần bù của $\tilde s_q$ là $\mathcal P_{\tilde s_q}^\perp(x)=x-\frac{\langle x,\tilde s_q\rangle}{\|\tilde s_q\|^2}\tilde s_q$ khi $\|\tilde s_q\|^2>\varepsilon$ (giữ nguyên $x$ khi $\|\tilde s_q\|^2\le\varepsilon$). Đặt $\tilde c_q^\perp=\mathcal P_{\tilde s_q}^\perp(\tilde c_q)$, $\tilde r_q^{E,\perp}=\mathcal P_{\tilde s_q}^\perp(\tilde r_q^E)$, $\tilde p_q^{E,\perp}=\mathcal P_{\tilde s_q}^\perp(\tilde p_q^E)$ và $\tilde p_{q,k}^{E,\perp}=\mathcal P_{\tilde s_q}^\perp(\tilde p_{q,k}^E)$. Hướng cấu trúc nền dùng chung và ngữ cảnh truy vấn có tích hợp chữ ký bền bỉ $v_r^{\rm pers}$ là

$$
u_q=\operatorname{GELU}(U_sE_s^*+U_hh_q+b_u),\qquad
v_q=\tanh(V_rR_q^{\rm obj}+V_tT_q+b_v),
$$

$$
g_q=W_o\,\operatorname{Drop}(u_q\odot v_q)+W_d(E_s^*\odot R_q^{\rm obj})+W_hh_q+W_tT_q,\qquad
c_q=\operatorname{GELU}(C_sE_s^*+C_rR_q^{\rm obj}+C_tT_q+C_pv_r^{\rm pers}+b_c),
$$

$$
z_q^{\rm base}=\phi_+(L_\kappa(c_q))\odot\operatorname{proj}_{\mathcal S_d}(g_q).
$$

Tiên nghiệm trường toàn cục quy nạp (`ind`) trên mặt cầu kép $(E^*,\Phi)$ hoàn toàn không nhân đôi tâm điểm ứng viên 1-hop/3-hop, chỉ tích hợp miền đích loại trừ chủ thể $(\tilde r_q^E,\tilde r_q)$ cùng kỳ vọng vai trò đồng cấp $\tilde p_q\in\mathbb R^d$:

$$
z_q^{\rm ind}=z_q^{\rm base}(h_q^{\rm ind})+\tanh\big(L_{\rm sub}^{\rm ind}(E_s^*)+\Phi_s W_{\rm sig}^{\rm ind}\big)\odot(R_q^{\rm obj}W_{\rm rel}^{\rm ind})+\phi_+\big(L_{{\rm res},e}(c_q)+\tilde r_q^E W_{{\rm res},e}\big)\odot\tilde r_q^E,
$$

$$
z_q^{\rm sig}=\phi_+\big(L_\kappa^{\rm sig}(c_q)\big)\odot\operatorname{proj}_{\mathcal S_d}(g_q^{\rm sig})+\sum_{v\in\{\tilde p_q,\,\tilde r_q\}}\phi_+\big(L_{{\rm res},\Phi}(c_q)+v W_{{\rm res},\Phi}\big)\odot v,\qquad
p_{q,{\rm ind}}(v)=\operatorname{softmax}_v\!\Big(\dfrac{\langle z_q^{\rm ind},E_v^*\rangle+\langle z_q^{\rm sig},\Phi_v\rangle}{\sqrt d}\Big).
$$

**Hỗn hợp von Mises–Fisher cực thực thể thuần khiết và định tuyến sinh tồn tự trọng số Rényi-2.** Với mọi ứng viên $h\in\mathcal U_q$ (có hướng định danh cầu $E_{o_h}^*\in\mathcal S_d$, bằng chứng hợp nhất $z_{q,o_h}$ và tiên nghiệm $\bar\ell_q^{(h)}=u_{q,o_h}$), hạt nhân vMF của cực lịch sử được tâm hóa thuần khiết đúng tại hướng định danh $E_{o_h}^*$ trên mặt cầu (độc lập với truy vấn, bảo toàn góc $0^\circ$ không pha trộn với $z_q^{\rm base}$ và cho phép phân rã chính xác hằng số chuẩn hóa log-partition cùng phép nhân GEMM theo tập thực thể ứng viên duy nhất $\mathcal V_{\rm cand}=\bigcup_q\{o_h:h\in\mathcal U_q\}$ với $|\mathcal V_{\rm cand}|\ll\sum_q|\mathcal U_q|$), trong khi toàn bộ tương tác ngữ cảnh–bằng chứng cấp cặp $(q,o_h)$ điều khiển năng lượng hỗn hợp $\xi_{q,h}$:

$$
z_{o_h}^{\rm pole}=\phi_+\!\big(\kappa_{\rm ref}+L_{\kappa,{\rm sh}}(E_{o_h}^*)\big)\odot E_{o_h}^*,\qquad
\xi_{q,h}=E_{o_h}^*w_{\pi,s}+\operatorname{GELU}(E_{o_h}^*W_{\pi,e})w_{\pi,o}+\frac{\langle L_{\pi,{\rm ctx}}(c_q),\,E_{o_h}^*W_{\beta,{\rm sh}}+z_{q,o_h}W_{\beta,{\rm ev}}\rangle}{\sqrt d}+z_{q,o_h}w_{\pi,{\rm ev}}+\bar\ell_q^{(h)},
$$

$$
f_q(v)=\log\!\left(\pi_{q,{\rm ind}}\,p_{q,{\rm ind}}(v)+\sum_{h\in\mathcal U_q}\pi_{q,h}\,\operatorname{softmax}_v\!\Big(\frac{\langle z_{o_h}^{\rm pole},E_v^*\rangle}{\sqrt d}\Big)\right),
$$

trong đó phân phối nội bộ trơn $\alpha_{q,h}=\operatorname{softmax}_h(\xi_{q,h})>0$ giữ sống $100\%$ ứng viên trong $\mathcal U_q$ với đạo hàm hậu nghiệm dương (tránh tắt gradient $\gamma_y\to 0$ trên `new_tail` và bảo toàn đầy đủ đa đích `1-to-N`), còn năng lượng đại diện của hồ lịch sử là log-trung bình sinh tồn tự trọng số Rényi bậc 2:

$$
\bar\Xi_{q,H}=\log\sum_{h\in\mathcal U_q}\alpha_{q,h}\exp(\xi_{q,h})=\log\sum_{h\in\mathcal U_q}\exp(2\xi_{q,h})-\log\sum_{h\in\mathcal U_q}\exp(\xi_{q,h}),
$$

với $(\pi_{q,H},\pi_{q,{\rm ind}})=\operatorname{softmax}(\bar\Xi_{q,H},\ell_{q,{\rm base}})$ và $\pi_{q,h}=\pi_{q,H}\alpha_{q,h}$ (bất biến theo bội số ứng viên đồng nhất $[c,\dots,c]\mapsto c$ và tự triệt tiêu lực kéo đuôi âm của nhiễu `Peer/2-Hop` trên `cross_relation`).

Khi chạy chế độ đơn cực lịch sử (`same_modes=None`), họ lặp dùng hướng đơn đỉnh $z_q^{\rm single}=z_q^{\rm base}+\phi_+(\kappa_{\rm ref}+L_{\pi,{\rm ctx}}(c_q)+L_{\kappa,{\rm sh}}(\tilde s_q)+\tilde s_q W_{\beta,{\rm sh}})\odot\tilde s_q$ hợp nhất với $p_{q,{\rm ind}}$.

Với hàng đích $i$, gọi $A_t(s_i,r_i)$ là tập đáp án đúng tại thời điểm $t$ và $D_i=\mathcal E\setminus(A_t(s_i,r_i)\setminus\{o_i\})$. PredictionNLL lấy trung bình trên $N_t$ hàng của đồ thị đích.

$$
\mathcal L_t=\frac{1}{N_t}\sum_{i=1}^{N_t}
\left[\log\sum_{v\in D_i}\exp f_{q_i}(v)-f_{q_i}(o_i)\right].
$$

Các hàng có cùng cặp dùng chung phân phối log-xác suất cấp cặp trên toàn miền. Khi tính mất mát ở chế độ cấp cặp, chương trình tách tổng xác suất của toàn bộ tập đáp án đúng $A_t(s_i,r_i)$ ra khỏi hằng số chuẩn hóa một lần cho mỗi cặp, rồi ghép lại $\exp f_{q_i}(o_i)$ cho từng hàng $i$ qua $\log\big(\exp f_{q_i}(o_i)+\sum_{v\notin A_t(s_i,r_i)}\exp f_{q_i}(v)\big)-f_{q_i}(o_i)$ để thu đúng giá trị $\mathcal L_t$ mà không cần nhân bản ma trận điểm theo từng hàng.

# 6. Trình tự suy luận và điều kiện nhân quả

Mô hình kiểm tra thứ tự thời gian của cả hai cửa sổ trước khi mã hóa. Mọi đồ thị lịch sử đều có thời điểm nhỏ hơn $t$. Evolution nhận $R^0$, RATK đọc $E_L$, sau đó bước tích hợp tạo $E^*$. Các bước này dùng chung kết quả cho toàn bộ truy vấn tại $t$.

Mô hình nhóm truy vấn theo $(s,r)$, tổng hợp biểu diễn truy vấn cho mỗi cặp và ánh xạ kết quả về thứ tự hàng ban đầu. Nhãn $o$ được dùng để tính hàm mất mát và thứ hạng đã lọc.

# 7. Thiết kế thực nghiệm

Cấu hình mặc định sử dụng YAGO, $d=32$, $L=2$, $K=16$, $M=128$ cực ứng viên lặp trực tiếp, $M_{\rm ind}=8$ cực quy nạp mỗi họ ($M_c=M_p=M_{\rm ind}$) và dropout 0,2. Mỗi lô ứng với một đồ thị theo thời gian. AdamW cập nhật tham số với tốc độ học ban đầu $10^{-3}$. Khi có tập xác thực, MRR thực thể đã lọc quyết định việc lưu mô hình và điều chỉnh tốc độ học.

Đồ thị mất mát biểu diễn trung bình theo các bước thời gian. Trong huấn luyện, tham số thay đổi sau mỗi bước và dropout hoạt động. Trên tập xác thực, mô hình dùng một bộ tham số cố định trong mỗi lượt đánh giá.

## 7.1. Đánh giá trên tập xác thực và tập kiểm thử

Nếu có tập xác thực, quy trình phân tích riêng các nhóm truy vấn trước khi đánh giá trên tập kiểm thử. Khi có tệp `best.pt`, notebook nạp lại trạng thái đã chọn. Nếu thiếu tệp này, quy trình dùng trạng thái cuối và ghi cảnh báo.

# 8. Phân tích kết quả theo lịch sử quan sát

Các truy vấn được phân nhóm theo điều kiện đầu tiên thỏa mãn trong bảng. Lịch sử dùng để phân nhóm chỉ gồm các sự kiện trước $t$.

| Nhóm | Điều kiện |
|---|---|
| `repeat_in_window` | Bộ ba $(s,r,o)$ đã xuất hiện trong cửa sổ đánh giá. |
| `repeat_out_window` | Bộ ba đã xuất hiện trước cửa sổ. |
| `cross_relation` | Cặp $(s,o)$ đã xuất hiện dưới quan hệ khác. |
| `new_tail` | Cặp $(s,r)$ đã xuất hiện với đích khác. |
| `unseen_pair` | Cặp $(s,r)$ chưa xuất hiện. |

MRR là trung bình nghịch đảo thứ hạng của từng truy vấn. Macro-MRR lấy trung bình đều trên các nhóm có quan sát. Hits@$k$ đo tỷ lệ đích có thứ hạng không vượt quá $k$. Báo cáo cần kèm số truy vấn dự kiến, đã đọc, đã đánh giá và đã bỏ qua. Sai số chuẩn theo truy vấn mang tính mô tả vì các cửa sổ có thể chồng lấn.

## 8.1. Tổng quan Hiệu năng & Bộ Phân tích Chuyên sâu 4 Module theo 3 Cấp độ

Một lượt suy luận duy nhất trên tập kiểm thử (chế độ `_return_pair_only=True`, giữ nguyên trạng thái mô hình và tiết kiệm VRAM) thu thập đầy đủ dữ liệu để trực quan hóa **Tổng quan điểm nghẽn** cùng **4 Hình Phân tích Module (Module Analysis)** theo đúng cấu trúc 3 cấp độ chuẩn mực:

1. **Tổng quan (`fig2_regime_scorecard`):** Phân rã `Hits@1 / Filtered MRR / Hits@10` trên 5 chế độ lịch sử và chẩn đoán tỷ phần đóng góp vào tổng sai số toàn cục $1 - \\mathrm{MRR}$.
2. **Module 1 — Tiến hóa Thực thể Mặt cầu & Neo Định danh (`fig_M1_spherical_entity_module`):**
   - *(a) Internal Behavior:* Phân phối góc dịch chuyển cầu qua bước tiến hóa cục bộ $\\angle(E^0, E_L)$ và sau bước tích hợp + cổng neo định danh $\\angle(E^0, E^*)$ theo bậc hoạt động của nút.
   - *(b) Mechanism Verification:* Đối chứng ghép cặp trực tiếp giữa **Vận chuyển Song song Đẳng cự Levi-Civita** ($\\|\\mathrm{PT}(v)\\|/\\|v\\| \\equiv 1$) với sự suy hao biên độ của phép chiếu kép không có PT ($\\cos\\theta < 1$), cùng hiệu năng khi bật vs. tắt cổng Neo Định danh $E^0$.
   - *(c) Boundary Conditions:* Độ bền vững ở biên đứt quãng cục bộ khi chủ thể xuất hiện `0/L` (ngủ đông hoàn toàn trong $L$), `1/L`, và `L/L` bước đồ thị.
3. **Module 2 — Động lực Quan hệ RATK & Ngoại suy Ngoài Cửa sổ (`fig_M2_ratk_temporal_module`):**
   - *(a) Internal Behavior:* Phân rã biên độ đóng góp tiếp tuyến của 4 toán tử thời gian (`Short`, `Long`, `Burst`, `Periodic`) và thứ tự hệ số lưu giữ nội tại $0 < \\rho_{S,r} \\le \\rho_{L,r} < 1$ (*Proposition 1*).
   - *(b) Mechanism Verification:* Đối chứng ghép cặp trên cùng tập kiểm thử: **Full RATK ($R(t) + K_r(\\tau) + \\bar B_{-s,r}$)** vs. **Nhân đều $1/H$** vs. **Quan hệ tĩnh $R^0$**.
   - *(c) Boundary Conditions:* Hành vi vượt ngưỡng cửa sổ $\\Delta\\tau > K$: đường cong nhân RATK trong cửa sổ nối liên tục tại biên $\\Delta\\tau = K$ sang hàm sống sót lũy thừa $(1+(\\Delta\\tau-K)_+/K)^{-\\lambda_r}$, đối chiếu `MRR` thực tế theo khoảng trễ của lần xuất hiện gần nhất (`1..K/2`, `K/2+1..K`, `>K`, `Never`).
4. **Module 3 — Mặt cầu Kép $(E^*, \\Phi)$ & Tổ hợp Bằng chứng Nhân quả (`fig_M3_dual_sphere_inductive_module`):**
   - *(a) Internal Behavior:* Tách biệt vai trò–định danh trên mặt cầu kép: các thực thể cùng vai trò gom cụm góc nhỏ trên $\\Phi$ nhưng vẫn giữ khoảng cách gần trực giao ($\\sim 90^\\circ$) trên $E^*$.
   - *(b) Mechanism Verification:* Đối chứng ghép cặp hiệu năng quy nạp (`cross_relation`, `new_tail`, `unseen_pair`) khi có đầy đủ $(E^* + \\Phi + \\Psi + \\text{Cross/Peer})$ so với khi khử mặt cầu vai trò $\\Phi$ hoặc khử các kênh cầu nối nhân quả `Cross + Peer`.
   - *(c) Boundary Conditions:* Phân tích điều kiện biên thực thể lạnh theo bậc lịch sử của chủ thể $s_q$ (`Cold deg=0`, `Sparse 1–3`, `Moderate 4–15`, `Hub 16+`).
5. **Module 4 — Bộ Giải mã Hỗn hợp Đa cực vMF Không Nhòe (`fig_M4_multipole_decoder_module`):**
   - *(a) Internal Behavior:* Phản ứng thích nghi của cổng định tuyến họ $\\pi_{q,\\mathrm{same}}$ và entropy dự đoán (bits) trên 5 chế độ lịch sử.
   - *(b) Mechanism Verification:* Kiểm chứng *Proposition 4* (chống thiên lệch trung điểm dây cung): đối chiếu ghép cặp **Đa cực vMF Không Nhòe** vs. **Gộp Một Tâm khối Trung bình** khi bội số đích cạnh tranh $k_q$ tăng từ `1` tới `17+`.
   - *(c) Boundary Conditions:* Khảo sát điều kiện biên dung lượng cực $M_{\\mathrm{cap}} \\in \\{1, 2, 4, 8, 16, 32, M_{\\max}\\}$, hiệu chuẩn xác suất Top-1 (`ECE`), và hai ca truy vấn đối chiếu thực tế (`fig6_case_studies`).

## 8.2. Soi X-Quang Biểu diễn Nội tại 4 Module Core (Internal Representation X-Ray)

Chạy một lượt kiểm định không can thiệp (`0` huấn luyện lại, `0` thay đổi trọng số) trực tiếp trên checkpoint đã huấn luyện để kiểm tra xem từng module cốt lõi có đang học đúng cấu trúc hình học hay đang gặp điểm nghẽn:
- **Module 1 (`E^0 -> E_L -> E*`):** Hạng hiệu dụng phổ kỳ dị $r_{\rm eff}/d$ (kiểm tra chống sụp chiều), độ trôi trắc địa và đường cong cổng hồi quy ngủ đông `g_dorm` theo bậc trễ nhị phân.
- **Module 2 (`RATK`):** Phân hóa tốc độ suy giảm ngoài cửa sổ $\lambda_r$, trọng số trễ tức thời $K_r(t-1)$ và góc tách biệt giữa các quan hệ $\angle(R_i(t), R_j(t))$.
- **Module 3 (`(E*, Phi, Psi)` & `Pole Recall@M`):** Độ độc lập `Linear CKA(E*, Phi)`, góc gom cụm cùng vai trò trên $\Phi$ so với $E^*$, và **tỷ lệ bắt trúng đích `Pole Recall` trước giải mã** của 3 họ cực (`Same`, `Cross`, `Peer`) so với `Hits@10` cuối cùng.
- **Module 4 (`vMF Routing` & `Missed-Query Logit Anatomy`):** Trọng số định tuyến $(\pi_{\rm same}, \pi_{\rm base}, \pi_{\rm cross}, \pi_{\rm peer})$ trên từng chế độ và phân rã chênh lệch điểm `score(o_true) - score(o_top1_wrong)` trên 3 không gian $(E^*, \Phi, \Psi)$ cùng kiểm tra thiên lệch bậc nút (`Hub Bias`).

# 9. Hệ thống 7 Minh chứng Thực nghiệm & Nghiên cứu Triệt tiêu 4 Nhánh (Paper Proof Suite)

Phần này thực thi trực tiếp bộ 7 minh chứng gắn chặt với 4 đóng góp cốt lõi của RELATE:
1. **Hồ sơ Compact & Hiệu năng tổng thể ($d=32$, C4):** Tự động trích xuất `#Params`, `Peak VRAM`, `ms/snapshot`, `MRR / Hits@1/3/10`.
2. **Nghiên cứu Triệt tiêu 4 Nhánh (`preset="paper"`, 13 biến thể A–D, C1+C2+C3):**
   - *Nhánh A (Hình học $\mathcal S_d$):* `A1` Ambient $\mathbb R^d$, `A2` Euclidean + $L_2$, `A3` w/o $\operatorname{PT}$, `A4` w/o Neo $E^0$.
   - *Nhánh B (Động lực RATK & Bộ nhớ đối tượng):* `B1` Quan hệ tĩnh $R^0$, `B2` Nhân đều $1/H$, `B3` w/o `Burst+Periodic`, `B4` w/o $\bar B_{-s,r}$.
   - *Nhánh C (Mặt cầu kép & Kênh nhân quả):* `C1` w/o $\Phi$, `C2` w/o `Cross+Peer/2-Hop`, `C3` w/o Luồng tiền tố $<t-K$.
   - *Nhánh D (Giải mã đa cực vMF không nhòe):* `D1` Single-Centroid Decoder, `D2` w/o Tiên nghiệm sống sót & Chống lặp.
3. **Chứng minh Bất đối xứng $L$ ngắn vs. $K$ dài & Chủ thể đứt quãng (`Set 0 / Set 1 / Set 2`, C1):** Đo trực tiếp sự đứt quãng của chủ thể so với tính liên tục của quan hệ theo cửa sổ $w=1\dots 16$, cùng hiệu năng khi chủ thể xuất hiện `0`, `1`, `2` lần trong $L=2$.
4. **Phân rã 5 Chế độ Lịch sử (`repeat_in`, `repeat_out`, `cross`, `new_tail`, `unseen_pair` + `Macro-MRR`, C2).**
5. **Chống nhòe Đa cực vMF vs. Tâm khối Đơn theo Bội số Đích $k_q$ (C3):** Đối chiếu ghép cặp trên từng truy vấn giữa giải mã đa cực vMF ($M=128, M_{\rm ind}=8$) và gộp một tâm khối trung bình.
6. **Kiểm chứng Nội tại & Hiệu chuẩn Xác suất (`ECE`, `Brier`, `Entropy` theo chế độ).**
7. **Hai Case Study Minh bạch:** Một truy vấn đa đích cạnh tranh ($k_q\ge 3$) và một truy vấn quy nạp / chéo quan hệ.
