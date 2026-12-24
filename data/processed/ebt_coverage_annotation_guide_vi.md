# Hướng dẫn Tự Chấm Tay Ground Truth Coverage — 51 Cặp Gold EBT

Mục tiêu là tạo **đáp án chuẩn do con người chấm (`FULL` / `PARTIAL` / `NONE`)** cho toàn bộ `51` cặp đúng của bộ dữ liệu **EBT**, lưu tại file `data/processed/ebt_coverage_ground_truth.csv`.

---

## 1. Quy tắc 3 nhãn (đọc kỹ trước khi chấm)

- **`FULL`**: Test case kiểm chứng **đầy đủ** hành vi chính của Requirement, gồm cả luồng chính (**nominal**) lẫn các điều kiện ràng buộc / rẽ nhánh / ngoại lệ hoặc từ chối lỗi nếu Requirement đặt ra điều kiện đó (hoặc Requirement chỉ mô tả 1 thao tác đơn giản và Test có đủ Precondition → Step → Postcondition khớp trọn vẹn).
- **`PARTIAL`**: Test case có kiểm tra Requirement (đúng liên kết), nhưng **chưa đầy đủ** theo một trong các lý do sau:
  1. Requirement có điều kiện ràng buộc (ví dụ *"Only registered..."*, *"On failure..."*) nhưng Test mới thử trường hợp thành công mà chưa thử trường hợp từ chối/biên/lỗi (hoặc ngược lại).
  2. Test case bị **thiếu Postcondition** (`Postconditions:` để trống) hoặc mô tả còn sơ sài, không khẳng định rõ kết quả mong đợi.
  3. Test chỉ kiểm tra một nhánh trong nhiều nhánh hành vi của Requirement (ví dụ chỉ kiểm tra lưu log, chưa kiểm tra phân loại).
- **`NONE`**: Test case **không kiểm chứng hành vi chính** của Requirement (ví dụ test rỗng `"No events are processed."`, hoặc không hề có bước thực thi/kiểm tra điều Requirement yêu cầu).

---

## 2. Cách làm của nhóm (mất ~15–20 phút)

1. Mở file `data/processed/ebt_coverage_ground_truth.csv` (khuyến nghị mở bằng VS Code / Edit CSV hoặc Excel import UTF-8 để không hỏng cột).
2. **Hai người trong nhóm chấm độc lập**, không trao đổi trước khi xong:
   - Người 1 (ví dụ: Khiêm) điền cột `annotator_1_verdict` bằng đúng 1 trong 3 chữ: `FULL`, `PARTIAL`, hoặc `NONE`.
   - Người 2 (ví dụ: Thịnh hoặc Sang) điền cột `annotator_2_verdict`.
3. Chạy lệnh kiểm tra độ đồng thuận:
   ```bash
   python eval/evaluate_coverage_ground_truth.py
   ```
4. Xem mục `disagreements` được in ra cho những cặp 2 bạn chấm khác nhau $\rightarrow$ thảo luận ngắn để chốt đáp án chung vào cột `adjudicated_verdict` (những cặp đã giống nhau thì điền giống 2 bạn vào `adjudicated_verdict`), có thể ghi chú ngắn lý do vào cột `notes`.
5. Chạy lại `python eval/evaluate_coverage_ground_truth.py` để lưu báo cáo cuối cùng vào `results/coverage_ground_truth_eval.json`.

---

## 3. Bảng tóm tắt Tiếng Việt & điểm cần soi cho 51 cặp EBT

*(Bảng dưới đây chỉ dịch nghĩa và chỉ ra dữ kiện có sẵn trong từng cặp — **không điền sẵn đáp án**, để 2 thành viên tự đọc và chốt nhãn trung thực.)*

| STT | Cặp `(Req, Test)` | Requirement (Tóm tắt Tiếng Việt) | Test Case hiện có gì? (Dữ kiện thực tế để bạn soi `FULL` / `PARTIAL` / `NONE`) |
| :---: | :---: | :--- | :--- |
| 1 | `(102, 141)` | **Chỉ** các subscriber đã đăng ký mới được phép tạo trace. | Test thiết lập Pre="đã đăng ký", tạo trace và xác nhận trace được tạo. **Chú ý:** Chưa thử trường hợp subscriber *chưa* đăng ký bị từ chối. |
| 2 | `(103, 143)` | Người dùng phải đăng ký làm subscriber. | Pre: subscriber hợp lệ & có subscriber manager; Step: đăng ký với manager; Post: đã đăng ký dưới manager. **Chú ý:** Soi xem có cần test case sai/không hợp lệ không. |
| 3 | `(104, 143)` | Khi đăng ký, subscriber phải đăng ký dưới sự kiểm soát của một subscriber manager. | Test nhánh thành công: subscriber hợp lệ đăng ký với manager $\rightarrow$ thành công. |
| 4 | `(104, 144)` | Khi đăng ký, subscriber phải đăng ký dưới sự kiểm soát của một subscriber manager. | Test nhánh ngoại lệ: subscriber cố thoát quá trình đăng ký mà không chọn manager $\rightarrow$ bị xóa khỏi hệ thống. |
| 5 | `(105, 141)` | Người dùng tạo trace giữa requirement và artifact khác bằng cách tạo subscription từ artifact tới requirement. | Test trường hợp đã đăng ký $\rightarrow$ tạo trace UML-requirement thành công. |
| 6 | `(105, 142)` | Người dùng tạo trace giữa requirement và artifact khác bằng cách tạo subscription... | Test trường hợp *chưa* đăng ký $\rightarrow$ cố tạo trace $\rightarrow$ không trace nào được tạo. |
| 7 | `(106, 143)` | Mỗi artifact phải được đặt dưới sự kiểm soát của một subscriber manager. | Test nhánh thành công: đăng ký dưới subscriber manager (lưu ý: Req nói *"Each artifact"*, Test dùng thuật ngữ *subscriber*). |
| 8 | `(106, 144)` | Mỗi artifact phải được đặt dưới sự kiểm soát của một subscriber manager. | Test nhánh thoát đăng ký không gắn manager $\rightarrow$ bị xóa khỏi hệ thống. |
| 9 | `(107, 145)` | Người dùng phải có thể xóa các subscription. | Pre: đã có ít nhất 1 subscription; Step: xóa subscription; Post: subscription đã bị xóa. **Chú ý:** Soi xem thao tác đơn thuần này đã đủ `FULL` chưa hay thiếu xóa khi chưa có subscription. |
| 10 | `(108, 146)` | Subscriber manager phải đăng ký với event server để nhận thông báo sự kiện liên quan. | Pre: manager đã tạo; Step: đăng ký IP, port, tên với event server; Post: đã đăng ký với event server. |
| 11 | `(109, 147)` | Nếu subscriber manager đang online, mô hình **push** được dùng để gửi thông báo sự kiện theo thời gian thực. | Chỉ có: *"The requirement changes. An event notification is sent to the relevant subscriber manager. Postconditions:"* (**Postconditions bị trống**, không nhắc rõ điều kiện online/real-time). |
| 12 | `(110, 148)` | Bất cứ khi nào subscriber manager mới online lần đầu, phải dùng mô hình **pull** để lấy các event message tồn đọng từ event server. | Đủ Pre (manager offline, event server có lưu thông báo chưa gửi) $\rightarrow$ Step (manager online) $\rightarrow$ Post (tải thành công thông báo tồn đọng). |
| 13 | `(111, 149)` | Subscriber manager phải nhận thông báo sự kiện thay mặt các artifact mà nó quản lý. | Có nhận thông báo $\rightarrow$ Post: lưu event vào log cục bộ. |
| 14 | `(111, 150)` | Subscriber manager phải nhận thông báo sự kiện thay mặt các artifact mà nó quản lý. | Có nhận thông báo $\rightarrow$ Post: xử lý event theo giao thức định sẵn. |
| 15 | `(112, 143)` | Subscriber manager phải quản lý trace cho một hoặc nhiều artifact. | Test subscriber đăng ký với manager (chỉ kiểm tra bước đăng ký 1 subscriber). |
| 16 | `(112, 144)` | Subscriber manager phải quản lý trace cho một hoặc nhiều artifact. | Test thoát đăng ký khi không gắn manager $\rightarrow$ bị xóa. |
| 17 | `(113, 149)` | Khi nhận event message, subscriber manager phải **phân biệt giữa sự kiện speculative và evolutionary**. | Test nhận event rồi **lưu vào log cục bộ**, không thấy bước kiểm tra việc phân biệt speculative vs evolutionary. |
| 18 | `(113, 150)` | Khi nhận event message, subscriber manager phải **phân biệt giữa sự kiện speculative và evolutionary**. | Test nhận event rồi **xử lý theo giao thức định sẵn**, không nêu rõ kiểm chứng 2 loại sự kiện khác nhau thế nào. |
| 19 | `(114, 149)` | Subscriber manager phải lưu thông tin của **evolutionary event** vào event log. | Test gửi event notification (không nêu rõ là evolutionary hay speculative) $\rightarrow$ Post: lưu vào event log cục bộ. |
| 20 | `(115, 151)` | Người dùng có thể tạo truy vấn speculative bằng giao diện GUI. | Đủ Pre (có model + req/constraint) $\rightarrow$ Step (tạo speculative query qua GUI) $\rightarrow$ Post (event server nhận speculative message). |
| 21 | `(116, 152)` | Subscriber manager phải xử lý ngay lập tức các sự kiện speculative. | Test cực ngắn: *"A response is sent to the speculative event. The performance model is restored to its original state"* (không kiểm tra độ trễ/tính tức thời hay bước xử lý chi tiết). |
| 22 | `(117, 152)` | Subscriber manager phải chạy lại (re-execute) mô hình bằng các giá trị speculative. | Test chỉ ghi gửi response & khôi phục model; không nhắc rõ việc chạy lại model bằng giá trị speculative. |
| 23 | `(118, 152)` | Subscriber manager phải báo cáo kết quả xem thay đổi speculative có tác động tiêu cực tới các requirement/ràng buộc khác không. | Test chỉ ghi gửi response & khôi phục model; không ghi rõ kiểm tra nội dung báo cáo tác động tiêu cực. |
| 24 | `(119, 152)` | Subscriber manager phải khôi phục executable model về trạng thái trước đó. | Có câu xác nhận rõ: *"The performance model is restored to its original state"* (nhưng không tách Pre/Steps chi tiết). |
| 25 | `(120, 153)` | Hệ thống prototype phải dùng driver để kích hoạt sự kiện. | Test chọn event "new" và thêm requirement mới $\rightarrow$ gửi event message mới. (Lưu ý `153–158` là 6 test cho 6 loại sự kiện). |
| 26 | `(120, 154)` | Hệ thống prototype phải dùng driver để kích hoạt sự kiện. | Test sự kiện **decompose** (tách req $\rightarrow$ gửi decompose event & tạo temporary links). |
| 27 | `(120, 155)` | Hệ thống prototype phải dùng driver để kích hoạt sự kiện. | Test sự kiện **refine** (tinh chỉnh req $\rightarrow$ gửi refine event & tạo temporary links). |
| 28 | `(120, 156)` | Hệ thống prototype phải dùng driver để kích hoạt sự kiện. | Test sự kiện **modify** (sửa req $\rightarrow$ gửi modify event & chuyển link cũ sang tentative). |
| 29 | `(120, 157)` | Hệ thống prototype phải dùng driver để kích hoạt sự kiện. | Test sự kiện **delete** (xóa req $\rightarrow$ gửi delete event & đặt req thành obsolete). |
| 30 | `(120, 158)` | Hệ thống prototype phải dùng driver để kích hoạt sự kiện. | Test sự kiện **merge** (gộp $\ge$2 req $\rightarrow$ gửi merge event & gán lại link). |
| 31 | `(121, 153)` | Các loại sự kiện phải bao gồm **thêm requirement mới**. | Test chọn new event, thêm requirement $\rightarrow$ Post: event message mới được gửi. |
| 32 | `(122, 154)` | Các loại sự kiện phải bao gồm **tách (decompose) một requirement** thành hai hoặc nhiều requirement. | Test chọn decompose, tách req thành $\ge$2 req $\rightarrow$ Post: tách thành $\ge$2 event, gửi decompose event & tạo link tạm. |
| 33 | `(123, 155)` | Các loại sự kiện phải bao gồm **tinh chỉnh (refine) một requirement** bằng cách thêm requirement liên quan. | Test chọn refine, thêm req liên quan $\rightarrow$ Post: refine thành công, gửi refine event & tạo link tạm. |
| 34 | `(124, 156)` | Các loại sự kiện phải bao gồm **sửa đổi (modify) một requirement**. | Test chọn modify, sửa req $\rightarrow$ Post: req thay đổi, gửi modify event & chuyển link sang tentative. |
| 35 | `(125, 157)` | Các loại sự kiện phải bao gồm **xóa (delete) một requirement**. | Test chọn delete, xóa req $\rightarrow$ Post: req thành obsolete, gửi delete event & link sang tentative. |
| 36 | `(126, 158)` | Các loại sự kiện phải bao gồm **gộp (merge) các requirement**. | Test chọn merge, gộp $\ge$2 req $\rightarrow$ Post: đã gộp, gửi merge event & gán link về req mới. |
| 37 | `(127, 159)` | Event server phải nhận event message khi requirement thay đổi. | Test: Event server nhận event message, phân tách, phân loại và lưu vào log. |
| 38 | `(128, 159)` | Khi nhận event message, event server phải ghi lại sự kiện vào event log. | Test: Event server nhận, phân tách, phân loại và lưu vào event log $\rightarrow$ Post: đã lưu vào log. |
| 39 | `(129, 160)` | Khi nhận sự kiện, event server phải xác định tất cả subscriber liên quan. | Test chỉ có đúng 1 câu: *"All relevant subscribers are identified."* (không có Precondition hay Steps). |
| 40 | `(130, 159)` | Event server phải phân biệt giữa evolutionary event và speculative event. | Test: Event server phân loại từng event là speculative hay evolutionary $\rightarrow$ Post xác nhận đã phân loại. |
| 41 | `(131, 161)` | Khi có evolutionary event, event server phải thông báo cho các subscriber về sự kiện đó. | Đủ Pre (nhận evolutionary event, xác định danh sách subscriber) $\rightarrow$ Steps (tìm manager, IP/port, gửi message) $\rightarrow$ Post (manager nhận được thông báo). |
| 42 | `(132, 162)` | Đối với speculative event, event server phải tạo composite event message. | Đủ Pre $\rightarrow$ Steps (lấy thêm req liên kết, query DOORS lấy giá trị định lượng, dựng composite message) $\rightarrow$ gửi message tùy chỉnh. |
| 43 | `(133, 162)` | Event server phải xác định tất cả requirement và ràng buộc liên quan cho mỗi executable model bị ảnh hưởng. | Test xác định các requirement bổ sung gắn cùng artifact và lấy giá trị ràng buộc định lượng từ đó. |
| 44 | `(134, 162)` | Event server phải truy xuất giá trị định lượng liên quan thông qua truy vấn công cụ quản lý requirement. | Test có bước: *"The event server polls DOORS to obtain additional quantitative information..."*. |
| 45 | `(135, 162)` | Event server phải tạo composite speculative message gồm sự kiện speculative cộng thêm mọi requirement và giá trị ràng buộc liên quan. | Test tạo composite event message chứa requirement thay đổi cùng quantitative constraints từ các requirement liên quan. |
| 46 | `(136, 162)` | Event server phải gửi message tùy chỉnh tới từng executable model bị ảnh hưởng. | Test kết thúc bằng: *"The customized event message is sent to the relevant subscriber."* (nói tới subscriber thay vì trực tiếp model). |
| 47 | `(137, 163)` | Người dùng phải xem được mọi evolutionary event nhận cho một artifact theo đúng thứ tự đã nhận. | Pre ($\ge$3 event cho 1 artifact) $\rightarrow$ Step (hiển thị theo thứ tự nhận) $\rightarrow$ **Postconditions: none**. |
| 48 | `(137, 164)` | Người dùng phải xem được mọi evolutionary event nhận cho một artifact theo đúng thứ tự đã nhận. | Test chỉ có đúng 1 câu: *"No events are processed."* (trường hợp biên không có event, không nêu UI hiển thị gì). |
| 49 | `(138, 165)` | Người dùng phải cập nhật các artifact liên quan theo thông tin trong event message. | Đủ Pre $\rightarrow$ Steps (xem event, áp dụng thông tin để cập nhật artifact, chọn link permanent/discard) $\rightarrow$ Post (link thay đổi & xóa event thừa). |
| 50 | `(139, 165)` | Người dùng phải loại bỏ các trace không cần thiết do event server tạo tạm khi xử lý sự kiện ban đầu. | Đủ Pre $\rightarrow$ Step (chọn tentative links nào giữ permanent, cái nào discard) $\rightarrow$ Post (link cập nhật theo chỉ định). |
| 51 | `(140, 165)` | Hệ thống xử lý thông báo phải tự động loại bỏ mọi sự kiện không còn hợp lệ sau khi người dùng xóa trace tạm. | Đủ Pre $\rightarrow$ Steps $\rightarrow$ Post nêu rõ: mọi event message phụ thuộc vào tentative link đã bị xóa đều tự động bị gỡ khỏi danh sách xử lý và hiển thị. |
