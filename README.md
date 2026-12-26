# expanddepth-lab

Tách biệt độ sâu giữa mask expander và mask ring trong mạng ReLU thưa:
độ sâu phụ thuộc (dependency depth), sàn sai số đều, và dựng mạng tính
trung bình exact bằng số học Fraction. Thư viện chuẩn Python thuần,
không phụ thuộc ngoài.

Nguồn cảm hứng: Biswas, Mitra & Basu, *Expanders meet expressivity —
universal approximation and depth separation in sparse ReLU networks*,
arXiv:2612.41170 (nộp 24/12/2026). Lab này chỉ đọc abstract; hình thức hoá
dưới đây là của lab, không tái lập chứng minh xấp xỉ phổ quát hay ngưỡng
chiều rộng d+1 của tác giả.

## Hình thức hoá

Mask là tập vị trí tiền nhiệm cố định của mỗi neuron, lặp lại mọi lớp;
trọng số được chọn riêng từng lớp. Đầu vào x_j ∈ [0,1] đặt tại vị trí
0..n−1 ở lớp 0. Sau L lớp, vị trí readout chỉ phụ thuộc được vào các đầu
vào trong khoảng cách đồ thị L (BFS ngược theo liên kết tiền nhiệm).
Bốn mask so sánh: ring (self + hai hàng xóm, 3 kết nối), ring mở rộng
(±1, ±2, self), circulant đối cực C_n(1, n/2) (3-chính quy: ±1 và điểm
đối cực), và đồ thị 3-chính quy ngẫu nhiên có seed. Nếu readout chỉ thấy
k đầu vào, các đầu vào còn lại có thể làm trung bình dao động (n−k)/n
trong khi đầu ra không đổi, nên sai số đều bị chặn dưới bởi (n−k)/(2n)
exact. Mạng trung bình exact: cây BFS hướng về readout, mỗi lớp token
tổng leo một cạnh cây và gộp lại, readout tích luỹ nhờ self-loop; trọng
số 0/1, bias 0, đầu vào không âm nên ReLU là hàm đồng nhất trên mọi giá
trị trung gian.

## Phát hiện chính (benchmark 10 bảng, ~18 giây)

- **Circulant đối cực không phải expander**: C_n(1, n/2) trông như có
  "đường tắt" nhưng độ sâu phụ thuộc đúng n/4 mọi n (chỉ nhanh gấp 2
  ring n/2), tỉ số phổ |λ₂|/3 trùng hệt ring (0,999987 tại n=1024, công
  thức exact (2cos(2πk/n)+(−1)^k)/3), và số đầu vào nhìn thấy sau L lớp
  chỉ là 4L — tuyến tính. Một cạnh dài không tạo expansion.
- **Expander 3-chính quy ngẫu nhiên đạt log thật**: độ sâu readout trung
  vị 4 / 7 / 9 / 12 / 14 tại n = 16 / 64 / 256 / 1024 / 4096 (ring:
  8 / 32 / 128 / 512 / 2048); đường kính 20 seed tại n=1024 đều đúng 13.
  Ring mở rộng ±2 vẫn tuyến tính (n/4): tăng bậc cục bộ không cứu được.
- **Sàn sai số biến tách biệt độ sâu thành định lượng**: sai số đều
  ≤ 1/4 cần độ sâu ít nhất n/4 trên ring (256 lớp tại n=1024) so với
  8 lớp expander; ≤ 1/10 cần 410 so với 10; ≤ 1/100 cần 502 so với 11.
  Sau 12 lớp tại n=1024 expander đã thấy cả 1024 đầu vào, ring mới thấy
  25 (sàn sai số 0,4878, gần như chưa biết gì).
- **Trung bình exact dựng được và kiểm exhaustive**: lưới {0, 1/2, 1}^n
  toàn bộ — ring n=6 (729 đầu vào), circulant+self và 3-chính quy
  ngẫu nhiên+self n=8 (6.561 đầu vào) — 0 sai lệch, mọi số Fraction
  exact. Độ sâu dựng bằng đúng eccentricity của readout.
- **Chi phí trọng số**: mạng trung bình exact chạm n × bậc × độ sâu ô
  trọng số — ring 25.165.824 so với expander+self 229.376 tại n=4096
  (gấp 109,7 lần), dù expander dùng 4 slot/neuron so với 3 của ring.
- **Đầu vào có dấu cần hai kênh**: một kênh ReLU cắt token âm (trung
  bình đúng −1/8 cho ra 0); tách phần dương/âm thành hai kênh khôi phục
  exact −1/8. Đây là lý do thực tế cần readout hai neuron.
- **Expansion đỉnh census exact**: min |N(S)\S|/|S| với |S| ≤ n/2 —
  ring 1/4 tại n=16 (tụt như 2/n), circulant 1/2, 3-chính quy ngẫu
  nhiên 3/8; tại n=12 circulant và ngẫu nhiên cùng 2/3 — census nhỏ
  không phân biệt được circulant giả-expander, phải nhìn độ sâu/phổ
  theo n mới lộ.
- **Điều kiện matching của abstract**: formal hoá thành "vị trí trống
  (không gán đầu vào) gom được mọi đầu vào và tới được readout". Mọi
  mask liên thông mạnh đều thỏa (200/200 mẫu ring và circulant,
  n=8/12); hai ring rời nhau vi phạm và readout chỉ thấy 8/16 đầu vào
  mãi mãi. Census mask có hướng ngẫu nhiên: điều kiện thỏa 0/300 ở
  indegree 1, 75/300 (n=8) ở indegree 2, 231/300 ở indegree 3 — gần
  nhưng luôn thấp hơn tỉ lệ readout thấy hết đầu vào, đúng vai trò
  điều kiện chặt hơn tính liên thông đơn thuần.
- **Bẫy số học**: lặp lũy thừa phổ trên circulant dao động vì trị riêng
  gần −3 song song với gần +3 (gần lưỡng phân); phải áp toán tử hai lần
  (A²) mới hội tụ — bản đầu cho tỉ số phổ sai 0,33 thay vì 0,999987.

## Chạy

    python3 -m unittest discover -s tests   # 23 test
    python3 -m benchmarks.bench             # 10 bảng

## Giới hạn

Chỉ kiểm cơ chế lan truyền thông tin và dựng trung bình exact trong hình
thức hoá của lab; không chứng minh xấp xỉ phổ quát, ngưỡng chiều rộng
d+1, hay điều kiện cần-và-đủ matching của tác giả. Expander dùng đồ thị
ngẫu nhiên có seed (không phải họ tường minh của bài báo) và bản dựng
exact thêm self-loop cho readout tích luỹ (4 slot thay vì 3); độ sâu
phụ thuộc của bản 3-chính quy không self-loop được đo riêng bằng BFS.
Sàn sai số là điều kiện cần theo tính không nhìn thấy, không phải cận
dưới đầy đủ cho mọi hàm.

## English summary

Dependency-depth separation between expander and ring masks in sparse
ReLU networks, formalised from the abstract of arXiv:2612.41170. The
antipodal circulant C_n(1, n/2) is not an expander (depth exactly n/4,
spectral ratio identical to the ring), while seeded random 3-regular
graphs reach logarithmic depth (median 14 at n=4096 vs ring 2048). An
exact unseen-input error floor (n−k)/(2n) quantifies the separation, an
explicit BFS-tree aggregation computes the mean exactly (verified
exhaustively on {0, 1/2, 1}^n grids with Fraction arithmetic), signed
inputs need two ReLU channels, and the abstract's matching condition is
censused on random directed masks.
