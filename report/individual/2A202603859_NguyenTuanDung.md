# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Nguyễn Tuấn Dũng
- **MSSV:** `2A202603859`
- **Link repo:** `https://github.com/DungNguyen74/K5-L3B-Track3-Day18-NguyenTuanDung-2A202603859-MemorySystems4Agent`
- **Commit code và log đã chạy:** `ef5212f` (nhánh `main`)
- **Môi trường thực tế:** Python `3.11.9`, Windows (PowerShell `5.1.26100.9818`), chạy hoàn toàn offline không dùng API key.
- **Lệnh cài đặt và tái hiện từ root repo:**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r lab/config/requirements.txt
.\.venv\Scripts\python.exe lab/tools/check_frozen.py
.\.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/autograder -q
.\.venv\Scripts\python.exe lab/tools/test_lab.py lab/tests/student -q
.\.venv\Scripts\python.exe lab/tools/test_lab.py -q
.\.venv\Scripts\python.exe lab/src/benchmark.py
```

---

## Thiết kế CP1–CP3

### 1. Kiến trúc ba lớp memory và estimator dùng chung (`lab/src/memory_store.py`)

Hệ thống tách bạch rõ ba lớp nhớ với trách nhiệm khác nhau:

1. **Within-session short-term memory:**
   - Ở `BaselineAgent` (`lab/src/agent_baseline.py`), mỗi `thread_id` có một `SessionState` trên RAM lưu toàn bộ danh sách `messages` trong thread đó; không đọc/ghi bất kỳ file bền vững nào nên luôn quên khi sang thread mới và có `memory_file_size = 0`, `compaction_count = 0`.
   - Ở `AdvancedAgent` (`lab/src/agent_advanced.py`), lịch sử ngắn hạn được quản lý qua `CompactMemoryManager` với khóa tách theo từng người dùng (`_scope_thread(user_id, thread_id) -> f"{user_id}::{thread_id}"`) để hai user dù đặt trùng tên `thread_id` vẫn hoàn toàn độc lập.
2. **Persistent profile memory (`UserProfileStore` → `User.md`):**
   - Ánh xạ từng `user_id` tới `state/profiles/<safe_user_id>/User.md`.
   - **Bảo vệ đường dẫn (`_sanitize_user_id`, `UserProfileStore.path_for`):** chặn chuỗi rỗng, `..`, `/`, `\`, `:`, ký tự null, tên bắt đầu bằng `.` và tên thiết bị đặc biệt trên Windows (`CON`, `NUL`, ...); chuẩn hóa tên chứa khoảng trắng/dấu kèm hậu tố hash SHA-256 rút gọn để tránh va chạm giữa hai user hợp lệ; và kiểm tra lần cuối `candidate.resolve().is_relative_to(root_resolved)` trước khi trả đường dẫn.
   - **CRUD & định dạng hồ sơ:** `read_text` trả `""` nếu chưa có file; `write_text` ghi UTF-8 với `newline="\n"` để kích thước byte nhất quán giữa Windows và Linux; `edit_text` thay đúng **một** lần xuất hiện đầu tiên (`replace(..., 1)`) và trả `False` nếu không tìm thấy; `upsert_facts` đọc-cập nhật-ghi lại `User.md` dạng Markdown có cấu trúc theo `PROFILE_FIELDS` (`# User Profile` + từng dòng `- <Nhãn>: <Giá trị>`).
3. **Compact memory (`CompactMemoryManager`, `summarize_messages`):**
   - Mỗi khi `append(thread_id, role, content)` được gọi, manager đo tổng token của `summary` + danh sách `messages` hiện có bằng chính `estimate_tokens`.
   - Khi tổng token vượt `threshold_tokens` **và** số message vượt `keep_messages`, các message cũ hơn phần recent (`messages[:-keep_messages]`) được gộp cùng `summary` cũ đưa vào `summarize_messages`, giữ nguyên thứ tự và nội dung của `keep_messages` message gần nhất, rồi tăng `compactions` của đúng thread đó lên 1.
   - **Kế thừa thông tin qua nhiều lần nén:** `summarize_messages` trích và ghim (pin) các fact ổn định dưới dạng `- [Fact] <Nhãn>: <Giá trị>` trước, sau đó mới bổ sung các đoạn tóm tắt ngắn (`_short_snippet`, giới hạn độ dài) của các lượt cũ hơn trong giới hạn `max_items`. Nhờ vậy, các fact nói từ rất sớm vẫn sống sót qua hàng chục lần compact trong khi độ dài `summary` bị chặn trên.

### 2. Estimator dùng chung và quy ước đếm token

- `estimate_tokens(text)` chuẩn hóa khoảng trắng đầu/cuối: trả `0` cho chuỗi rỗng/toàn khoảng trắng, và `max(1, (len(cleaned) + 3) // 4)` (xấp xỉ 4 ký tự/token) cho chuỗi có nội dung. Cùng một hàm này được dùng ở `CompactMemoryManager`, `BaselineAgent`, `AdvancedAgent` và benchmark.
- **Agent tokens only (`token_usage`):** cộng dồn `estimate_tokens(user_msg) + estimate_tokens(assistant_reply)` đúng một lần cho mỗi lượt (kể cả lượt recall).
- **Prompt tokens processed (`prompt_token_usage`):**
  - `BaselineAgent`: mỗi lượt nạp lại toàn bộ `session.messages` của thread hiện tại (bao gồm user message hiện tại đúng một lần) → chi phí prompt tăng bậc hai $O(T^2)$ theo số lượt $T$ trong thread dài.
  - `AdvancedAgent` (`_estimate_prompt_context_tokens`): sau khi cập nhật `User.md` và `append` user message vào `compact_memory`, cộng `estimate_tokens(User.md) + estimate_tokens(summary) + sum(estimate_tokens(m) for m in recent_messages)`. Vì user message hiện tại đã nằm trong `recent_messages`, nó không bị đếm đôi.

### 3. Trích fact, đính chính (correction) và lọc nhiễu (`extract_profile_updates`)

- Văn bản được tách câu bằng `vi_text.split_sentences` và bỏ qua câu hỏi (`_is_question`: có dấu `?` hoặc cụm nghi vấn rõ ràng).
- Các trường danh sách cộng dồn (`response_style`, `interests`) được trích ở mức câu để giữ đủ các mục ngăn cách bằng dấu phẩy và hợp nhất không trùng lặp (`_merge_unique_items`).
- Các trường đơn trị (`name`, `location`, `profession`, `favorite_drink`, `favorite_food`, `pet`) được tách mệnh đề quanh dấu phẩy/chấm phẩy và liên từ tương phản (`chứ không`, `nhưng`, `dù trước đó`, `thay vì`):
  - Mệnh đề phủ định/nhiễu (ví dụ `"không còn ở"`, `"chỉ là nơi đi họp"`, `"bay ra họp"`, `"chỉ là câu đùa"`, `"không còn làm"`, `"đừng lấy"`) bị loại bỏ.
  - Mệnh đề khẳng định/cập nhật (`"giờ chuyển sang sống ở ..."`, `"cập nhật từ X sang Y"`, `"nghề của mình vẫn là ..."`, `"giờ chuyển sang MLOps engineer"`) ghi đè giá trị cũ trong `User.md`.
- Khi trả lời recall (`_offline_response`), `AdvancedAgent` luôn đọc `User.md` trực tiếp từ đĩa (`self.profile_store.read_facts(user_id)`) nên tạo instance mới ở thread mới vẫn nhớ chính xác giá trị hiện hành và không lặp lại giá trị cũ đã bị đính chính.

---

## Hai bảng benchmark CP4

Kết quả dưới đây được lấy nguyên văn từ log chạy thật [lab/results/benchmark.txt](../../lab/results/benchmark.txt) trên commit `ef5212f`:

### Standard Benchmark (`lab/raw-data/conversations.json`)
`Conversations: 10 | Training turns: 101 | Recall questions: 14`

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline | 3079              | 13717                   | 0.00                 | 0.80             | 0                     | 0           |
| Advanced | 3123              | 23142                   | 1.00                 | 5.00             | 468                   | 0           |

### Long-Context Stress Benchmark (`lab/raw-data/advanced_long_context.json`)
`Conversations: 1 | Training turns: 16 | Recall questions: 3`

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|----------|------------------:|------------------------:|---------------------:|-----------------:|----------------------:|------------:|
| Baseline | 2811              | 22655                   | 0.00                 | 0.80             | 0                     | 0           |
| Advanced | 3064              | 11384                   | 1.00                 | 5.00             | 315                   | 23          |

### Định nghĩa phép đo và giao thức benchmark (`lab/src/benchmark.py`)

- **Chuẩn hóa Cross-session recall (`recall_points`):** chuẩn hóa Unicode `NFC` + `casefold()` cho cả câu trả lời và từng chuỗi trong `expected_contains`. Nếu `expected` rỗng → `0.0`; khớp đủ mọi chuỗi kỳ vọng → `1.0`; khớp một phần → `0.5`; không khớp chuỗi nào → `0.0`. Điểm suite là trung bình trên toàn bộ câu recall.
- **Công thức Response quality offline (`heuristic_quality`, thang `0.0–5.0`):**
  - Nếu câu trả lời rỗng → `0.0`.
  - **Độ phủ fact (`0.0–3.5`):** `3.5 * (số_chuỗi_khớp / len(expected))` (nếu `expected` rỗng thì `0.0`).
  - **Mức độ cung cấp thông tin (`0.0–1.0`):** `0.3` nếu là câu từ chối/chưa có thông tin (`"chưa có thông tin"`, `"không biết"`); `1.0` nếu trả lời thực chất có từ 4 từ trở lên; `0.5` cho câu trả lời ngắn không phải từ chối.
  - **Độ gọn và cấu trúc (`0.0–0.5`):** `0.5` nếu độ dài chuỗi trong khoảng `[12, 400]` ký tự, ngược lại `0.25`.
  - Tổng được kẹp trong `[0.0, 5.0]` và làm tròn 2 chữ số thập phân. **Lưu ý:** đây là heuristic nhẹ chạy offline nhằm kiểm chứng định lượng có tái lập, **không phải** đánh giá ngữ nghĩa của LLM thật.
- **Phạm vi cộng chỉ số và state sạch (`run_agent_benchmark`, `_run_suite`):**
  - Mỗi suite tạo một `tempfile.TemporaryDirectory` mới và tách riêng `state_dir` cho Baseline và Advanced bằng `dataclasses.replace`, tự dọn sau khi chạy xong.
  - Sau từng conversation, mỗi câu hỏi recall được hỏi ngay trên một thread mới riêng (`<conv_id>-recall-<k>`). Toàn bộ training thread và recall thread đều được cộng vào `Agent tokens only`, `Prompt tokens processed` và `Compactions`; `Memory growth (bytes)` tính tổng chênh lệch kích thước file hồ sơ (sau trừ trước) của tất cả user trong suite.
  - `expected_contains` chỉ đi vào hàm chấm điểm (`recall_points`, `heuristic_quality`), tuyệt đối không truyền vào agent.
- **Đối chiếu 2 lần chạy liên tiếp:** chạy `benchmark.py` 2 lần độc lập với state sạch cho kết quả trùng khớp tuyệt đối (`BENCHMARK REPEATABILITY: EXACT MATCH`).

---

## Phân tích và test CP5

### 1. Phân tích kết quả, trade-off ngắn/dài và giới hạn

- **Recall qua instance mới và đính chính:**
  - `BaselineAgent` chỉ nhớ trong cùng thread nên khi sang thread recall mới ở cả hai suite, recall đạt `0.00` (quality `0.80` nhờ câu từ chối lịch sự).
  - `AdvancedAgent` lưu hồ sơ bền vững ra `User.md` và đọc lại trực tiếp từ ổ đĩa nên đạt `1.00` ở cả Standard (14/14 câu) và Stress (3/3 câu), đồng thời xử lý đúng các ca đính chính (`Đà Nẵng → Huế`, `backend engineer → MLOps engineer`, `Huế → Đà Nẵng`) và bỏ qua nhiễu (`Hà Nội` đi họp, `product manager` câu đùa).
- **Tại sao Advanced tốn prompt token hơn ở hội thoại ngắn (Standard)?**
  - Trong Standard benchmark, mỗi hội thoại chỉ dài 10–11 lượt ngắn nên không thread nào vượt ngưỡng `compact_threshold_tokens = 600` (`Compactions = 0`).
  - Do đó, `AdvancedAgent` vừa giữ đủ lịch sử thread giống Baseline, vừa phải cộng thêm toàn bộ nội dung `User.md` (tăng dần lên `468 bytes` ≈ `117 tokens`) vào **mọi** lượt trong tổng số 115 lượt (101 training + 14 recall). Hệ quả là `Prompt tokens processed` của Advanced tăng từ `13,717` lên `23,142` (**+68.7%**). Đây là chi phí cố định (fixed context overhead) của persistent memory khi hội thoại còn ngắn.
- **Compact thay đổi prompt load thế nào ở hội thoại dài (Stress)?**
  - Trong Stress benchmark, 16 lượt liên tiếp đều dài và giàu thông tin khiến `BaselineAgent` phải xử lý lại toàn bộ lịch sử phình to ở mỗi lượt (`22,655` prompt tokens).
  - Ngược lại, `CompactMemoryManager` của `AdvancedAgent` kích hoạt `23` lần nén (trên chuỗi user + assistant messages), giữ lại đúng `keep_messages = 4` message gần nhất cùng bản tóm tắt có giới hạn kích thước, giảm `Prompt tokens processed` xuống còn `11,384` (**giảm 49.8%**) dù vẫn nạp `User.md` (`315 bytes`) ở mọi lượt và giữ nguyên cross-session recall `1.00`.
- **Memory growth, rủi ro fact sai, mất thông tin khi nén và giới hạn offline:**
  - **Memory growth:** `User.md` tăng `468 bytes` (Standard) và `315 bytes` (Stress). Nếu dùng lâu dài với nhiều sở thích mới mà không có cơ chế gộp/cập nhật hoặc decay, file hồ sơ sẽ tăng kích thước liên tục và làm tăng chi phí prompt ở mọi lượt sau này.
  - **Rủi ro ghi sai fact:** bộ trích heuristic dựa trên mẫu câu tiếng Việt có thể bị đánh lừa bởi câu mỉa mai phức tạp, câu trích dẫn lời người khác, hoặc cách diễn đạt mới chưa có trong luật; một fact sai ghi vào `User.md` sẽ lan sang nhiều phiên về sau.
  - **Rủi ro mất thông tin ở compact summary:** khi nén nhiều lần, các chi tiết ngoài `PROFILE_FIELDS` (ví dụ pattern vận hành từ 4 bản tin trong Stress test) chỉ còn lại dạng snippet ngắn hoặc bị đẩy ra khi có nhiều lượt mới hơn, dễ làm giảm độ sâu suy luận trong các câu hỏi follow-up phức tạp.
  - **Giới hạn của so khớp chuỗi và mô phỏng offline:** `recall_points` chỉ kiểm tra chuỗi kỳ vọng có xuất hiện hay không — một câu trả lời liệt kê cả giá trị cũ và mới vẫn có thể đạt `1.0` nếu không có kiểm tra giá trị cấm (như trong test correction). Ngoài ra, `estimate_tokens` là ước lượng theo ký tự chứ không phải tokenizer hay hóa đơn API thật, và `_offline_response` chỉ mô phỏng xác định luồng nhớ chứ không đánh giá chất lượng sinh ngôn ngữ của LLM thực.

### 2. Kiểm chứng tự động và test cá nhân (`lab/tests/student/test_agents.py`)

- **Log kiểm tra cố định (autograder):** [lab/results/pytest-core.txt](../../lab/results/pytest-core.txt) → `27 passed in 0.52s`.
- **Log test cá nhân:** [lab/results/pytest-student.txt](../../lab/results/pytest-student.txt) → `7 passed in 0.53s`, gồm:
  1. `test_user_markdown_read_write_edit`: kiểm tra tạo mới, đọc user chưa tồn tại, thay đúng một lần xuất hiện, trả `False` khi chuỗi không tồn tại, khớp `file_size` với UTF-8 bytes, bền vững qua instance mới, cô lập user và chặn path traversal `../../escape`.
  2. `test_compact_trigger`: kiểm tra kích hoạt compact >= 2 lần, giữ đúng thứ tự và nội dung 2 recent messages, giữ được fact sớm (`Gia Bảo`) trong summary sau nhiều lần nén, và cô lập thread độc lập.
  3. `test_cross_session_recall`: đối chứng trực tiếp Baseline (nhớ trong cùng thread, quên ở thread mới, không tạo file) với Advanced (nhớ lại chính xác qua thread mới sau khi khởi tạo lại instance) bằng nhân vật/địa danh ngoài dataset (`Minh Thư`, `Quy Nhơn`, `data scientist`).
  4. `test_compact_reduces_prompt_load_on_long_thread`: chạy 28 lượt dài và kiểm chứng `0 < adv_prompt < base_prompt`, `advanced.compaction_count > 0`, `baseline.compaction_count == 0`.
  5. `test_out_of_dataset_correction_noise_and_shared_thread_isolation`: kiểm tra ngoài dataset với tên/địa danh/nghề mới (`Hải Yến`, `Cần Thơ → Đà Lạt`, `data analyst → AI researcher`, nhiễu công tác `Singapore` và câu đùa `Scrum master`) cùng trường hợp 2 user dùng chung một `thread_id`.
  6. `test_bonus_b1_confidence_threshold_gates_profile_writes`: đối chứng Bonus B1 trước/sau với ngưỡng `0.7` vs `0.3`.
  7. `test_bonus_b2_controlled_memory_decay`: kiểm chứng Bonus B2 với decay xác định theo bước (`step`) và `protected_fields`.
- **Toàn bộ test suite (`test_lab.py -q`):** `54 passed in 2.27s` (`check_frozen.py`: `FROZEN OK: 39/39 protected files match`).

### 3. Lỗi thực tế đã phát hiện, cách sửa và bằng chứng kiểm lại

1. **Lỗi 1 — Nhận nhầm câu đính chính thành câu hỏi (CP3):**
   - *Hiện tượng:* Khi chạy `test_correction_questions_and_noise`, câu `"Mình không còn ở Đà Nẵng, giờ mình chuyển sang sống ở Huế."` bị bỏ qua khiến `AdvancedAgent` vẫn trả về `Đà Nẵng`.
   - *Nguyên nhân:* Chuỗi con `"còn ở"` nằm trong `_QUESTION_CUES` đã khớp nhầm với mệnh đề phủ định `"không còn ở"`.
   - *Cách sửa:* Gỡ `"còn ở"` và `"có sống ở"` khỏi `_QUESTION_CUES` trong `lab/src/memory_store.py` (câu hỏi thực sự đã được bắt bằng dấu `?` và các cụm nghi vấn chuẩn), đồng thời bổ sung tín hiệu `"đang sống"`, `"nơi mình"` vào bộ nhận diện intent nơi ở.
   - *Bằng chứng kiểm lại:* Chạy lại `python lab/tools/test_lab.py lab/tests/autograder -m "cp1 or cp2 or cp3" -q` → `19 passed`.
2. **Lỗi 2 — Sai lệch byte xuống dòng CRLF trên Windows (CP5):**
   - *Hiện tượng:* Student test `test_user_markdown_read_write_edit` báo lỗi `assert 87 == 83` khi so `store.file_size("alice")` với `len(updated.encode("utf-8"))`.
   - *Nguyên nhân:* `Path.write_text(..., encoding="utf-8")` trên Windows mặc định đổi mỗi `\n` thành `\r\n` (+1 byte/dòng), trong khi `read_text` đọc ngược lại thành `\n`.
   - *Cách sửa:* Truyền tường minh `newline="\n"` vào `UserProfileStore.write_text` trong `lab/src/memory_store.py` để kích thước byte `User.md` và chỉ số `Memory growth (bytes)` đồng nhất trên cả Windows lẫn Linux.
   - *Bằng chứng kiểm lại:* Chạy lại toàn bộ `python lab/tools/test_lab.py -q` → `54 passed` và `benchmark.py` chạy 2 lần khớp tuyệt đối.

---

## Bonus và tự đánh giá

### Phần Bonus đã thực hiện

- **B1 — Confidence threshold có tác dụng (`+3/3`):**
  - *Triển khai:* `extract_profile_updates_with_confidence` gán độ tin cậy thấp (`0.45`) cho các câu suy đoán/chưa chắc chắn (`"có thể mình sẽ"`, `"hình như mình"`, `"đang cân nhắc"`, ...) và độ tin cậy cao (`0.90`) cho câu khẳng định rõ ràng; `extract_profile_updates` lọc theo `config.confidence_threshold` (mặc định `0.7`).
  - *Đối chứng:* Trong `test_bonus_b1_confidence_threshold_gates_profile_writes` ([lab/results/pytest-student.txt](../../lab/results/pytest-student.txt)), cùng chuỗi đầu vào chứa fact chắc chắn (`Nha Trang`, `matcha latte`) theo sau bởi câu suy đoán (`"Có thể mình sẽ chuyển sang sống ở Hà Nội"`): với ngưỡng `0.7`, `AdvancedAgent` giữ nguyên `Nha Trang` và chặn `Hà Nội`; khi hạ ngưỡng xuống `0.3`, `Hà Nội` bị ghi đè vào `User.md`.
- **B2 — Memory decay có kiểm soát (`+3/3`):**
  - *Triển khai:* `UserProfileStore.upsert_facts(..., step=...)` ghi nhận bước cập nhật gần nhất vào metadata xác định và `UserProfileStore.apply_decay(user_id, current_step, max_age, protected_fields)` loại bỏ các fact vượt tuổi `max_age` nếu không thuộc nhóm `protected_fields`.
  - *Đối chứng & phân tích rủi ro:* Trong `test_bonus_b2_controlled_memory_decay`, sau khi ghi 3 fact ở `step=1` và làm mới `location` ở `step=5`, gọi `apply_decay(current_step=8, max_age=5, protected_fields={"name"})` loại bỏ đúng `favorite_drink` (tuổi 7 > 5), giữ lại `location` (tuổi 3) và `name` (được bảo vệ).
  - *Tác động recall & rủi ro:* Decay giúp ngăn `User.md` phình to và dọn các sở thích tạm thời, nhưng luôn đi kèm rủi ro **quên nhầm fact lâu năm vẫn còn đúng** (ví dụ tên, dị ứng, nghề ổn định ít được nhắc lại). Do đó cần tách `protected_fields` cho thông tin lõi và chỉ áp dụng decay theo ngưỡng có chủ đích.
- **B3 — Live mode (`0/4`):** Không thực hiện để giữ bài nộp 100% offline xác định, không phụ thuộc API key và không phát sinh rủi ro secret/chi phí gọi API.

### Bảng tự đánh giá theo Rubric

#### Phần bắt buộc (`100 / 100`)

| Mã | Tiêu chí | Tự chấm | Bằng chứng chính |
|---|---|---:|---|
| C1 | CP1 — estimator dùng chung, ổn định | 5/5 | `estimate_tokens` trong `lab/src/memory_store.py`, `pytest-core.txt` |
| C2 | CP1 — CRUD hồ sơ và đường dẫn user | 10/10 | `UserProfileStore`, `test_profile_crud_and_user_isolation`, `test_profile_path_containment` |
| C3 | CP1 — compact có tác dụng | 15/15 | `CompactMemoryManager`, `summarize_messages`, giữ recent + fact cũ, giảm 49.8% prompt load ở Stress |
| C4 | CP2 — Baseline và counter | 10/10 | `lab/src/agent_baseline.py`, `pytest-core.txt` (nhớ cùng thread, quên thread mới, 0 file) |
| C5 | CP3 — persistent recall | 15/15 | `lab/src/agent_advanced.py`, đọc lại từ `User.md` sau restart, recall 1.00 ở cả 2 suite |
| C6 | CP3 — correction, nhiễu, tách user | 10/10 | Xử lý sạch correction/nhiễu trong autograder, benchmark và test ngoài dataset |
| C7 | CP4 — định nghĩa chỉ số | 10/10 | `recall_points`, `heuristic_quality` (0–5 rõ công thức), đủ 6 cột trong `benchmark.txt` |
| C8 | CP4 — giao thức benchmark | 10/10 | `run_agent_benchmark`, spy test pass, state sạch `TemporaryDirectory`, chạy lại 2 lần trùng khớp |
| C9 | CP5 — test cá nhân | 5/5 | `lab/tests/student/test_agents.py` (4 test cốt lõi + 3 test mở rộng), `pytest-student.txt` |
| C10 | CP5 — báo cáo và bằng chứng | 10/10 | `report/individual/2A202603859_NguyenTuanDung.md` + 3 file log thật trong `lab/results/` |
| | **Tổng bắt buộc** | **100/100** | |

#### Phần bonus riêng (`6 / 10`)

| Mã | Mở rộng | Tự chấm | Ghi chú |
|---|---|---:|---|
| B1 | Confidence threshold có tác dụng | 3/3 | Có đối chứng ngưỡng `0.7` vs `0.3` trên `AdvancedAgent` |
| B2 | Memory decay có kiểm soát | 3/3 | Có test xác định theo step, `protected_fields` và phân tích rủi ro quên nhầm |
| B3 | Live mode | 0/4 | Không thực hiện |
| | **Tổng bonus** | **6/10** | Ghi tách riêng khỏi 100 điểm bắt buộc |

---

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI đã sử dụng:** Antigravity AI coding assistant.
  - *Phần hỗ trợ:* tổng hợp yêu cầu từ bộ tài liệu đề, đề xuất cấu trúc tách mệnh đề cho `extract_profile_updates`, hỗ trợ triển khai code/test theo từng checkpoint và rà soát lỗi biên trên Windows.
  - *Cách tự kiểm chứng:* chạy trực tiếp toàn bộ bộ kiểm thử `check_frozen.py`, `pytest` cho autograder (27 tests) và student (7 tests), chạy lặp `benchmark.py` 2 lần để xác nhận tính tất định, đồng thời đọc kiểm tra trực tiếp nội dung fact trích xuất trên từng conversation của hai bộ dữ liệu.
- **Tài liệu tham khảo:** Các tài liệu chính thức của đề trong `docs/RULES.md`, `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/student_guide.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md` và mã nguồn helper `lab/src/vi_text.py`, `lab/src/config.py`.
- **Khó khăn gặp phải và quyết định thiết kế có thể tự giải thích:**
  - *Khó khăn 1:* Phân biệt mệnh đề đính chính (`"không còn ở X, giờ chuyển sang Y"`), nhiễu tạm thời (`"Hà Nội chỉ là nơi đi họp"`, `"chỉ là câu đùa"`) và câu hỏi chứa địa danh mà không hardcode theo câu chữ dataset. *Quyết định:* tách câu → lọc câu hỏi → tách mệnh đề quanh liên từ tương phản và dùng danh sách tín hiệu ngữ nghĩa phổ quát kết hợp `vi_text.find_known_locations`.
  - *Khó khăn 2:* Bảo toàn fact xuất hiện rất sớm sau nhiều lần compact liên tiếp mà vẫn giữ tổng token prompt nhỏ hơn Baseline rõ rệt. *Quyết định:* ưu tiên ghim các dòng `[Fact]` đã trích xuất vào đầu `summary` và cắt ngắn phần nội dung nền dài thành snippet cố định độ dài.
  - *Khó khăn 3:* Đảm bảo kết quả đo `Memory growth (bytes)` nhất quán trên Windows (`\r\n` vs `\n`). *Quyết định:* chuẩn hóa ghi `User.md` bằng `newline="\n"` để `file_size` khớp hoàn toàn với kích thước UTF-8 của nội dung văn bản.
