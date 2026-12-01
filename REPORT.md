# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Nguyễn Tấn Châu · **MSSV:** 2A202603846 · **Lớp:** L3  
**Provider / model:** `LLM_PROVIDER=openai` (Google Gemini OpenAI-compatible endpoint), `MODEL_STRONG=gemini-4-hydrogen`, `MODEL_FAST=gemini-3.8-flash`, `EMBED_MODEL=gemini-embedding-001` · **Giá cấu hình (USD/1M in/out):** strong `1.5 / 7.5`, fast `0.75 / 3.75`.

---

## 0. Đọc repo (mục 0.1)

1. **Công bằng benchmark & cộng dồn token đa luồng ([kb/llm.py](kb/llm.py), [kb/flat_rag.py](kb/flat_rag.py)):** Mọi hệ thống đều gọi chung một hàm `generate()` với cùng `ANSWER_SYSTEM`, cùng `MODEL_STRONG` và `max_tokens`; khác biệt duy nhất là *ngữ cảnh* (`context`) đưa vào prompt. Cache tại `out/cache/llm_cache.jsonl` lưu kèm độ trễ gốc (`sec`) và phát lại khi cache hit để latency luôn so sánh được. Khi chạy song song qua `llm.imap()`, mỗi worker giữ bộ đếm `Usage` riêng trên `threading.local()`, reset trước khi chạy và cộng dồn (`_merge`) có khoá `_lock` vào `Usage` của thread gọi (`parent`) trong khối `finally`.
2. **Metadata trang trong `data/raw/` ([kb/crawl.py](kb/crawl.py)):** Mỗi file gồm YAML front-matter với 7 trường: `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`. Trong đó `links` và `next` được dùng ở **Part 3** (`tool_follow_links` để agent đi thêm 1 bước theo liên kết trang); còn `section`, `next`, `links`, `symbols` tạo nên lớp đồ thị tất định ở **Part 5** (`IN_SECTION`, `NEXT`, `LINKS_TO`, `MENTIONS` và `MEMBER_OF` tách theo dấu chấm như `Chart.load -> Chart`). *(Lưu ý kỹ thuật: trên Windows đã sửa `read_page()` trong `kb/crawl.py` dùng `Path(path).stem` để tránh tách sai dấu `\`.)*
3. **Phân loại câu hỏi trong `data/questions.json` (25 câu):** `single_hop` (13), `multi_hop` (4), `cross_component` (3), `aggregation` (2), `unanswerable` (2), `conflict` (1). **Dự đoán ban đầu:** `flat` RAG dễ thua ở `conflict` (`q11`), `multi_hop` (`q06`, `q17`, `q18`, `q23`), `cross_component` (`q09`, `q10`, `q14`) và `aggregation` (`q07`, `q21`) do chỉ truy hồi 1 lượt top-6 chunk — sẽ đối chiếu ở mục 7.

---

## 1. Khám phá corpus

| Section | Số trang | Section | Số trang |
|---|---:|---|---:|
| `timeline-js` | 24 | `best-practices` | 7 |
| `timeline-react` | 21 | `integrations` | 6 |
| `examples` | 13 | `about` | 5 |
| `features` | 12 | `graph-nexus` | 3 |
| `installing` | 10 | `site` | 1 |
| `basics` | 8 | **Tổng cộng** | **110** |

- **Trang dài nhất / ngắn nhất:** Dài nhất là `graph-nexus-timeline-js-api` (41.246 ký tự; tiếp theo là `timeline-react-api` 34.757 và `graph-nexus-api` 19.027); ngắn nhất là `examples-teammessages` (105 ký tự).
- **Cặp gần trùng khác section (Jaccard shingle 5 từ ≥ 0,5):** **16 cặp**, 100% nằm giữa `timeline-js-*` và `timeline-react-*` (cao nhất: `handling-time` 0,978 và `time-zones` 0,967; thấp nhất: `handling-events` 0,523).
- **Top symbol API (trong 266 symbol duy nhất):** `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), `Chart.options` / `Chart.merge` / `Chart.setProperties` / `Chart.expand` / `Graph.neighbours` (6).

**Nhận xét:** Chunk-level retrieval gặp 3 rào cản chính trên corpus này: (1) **16 cặp trang React/JS gần như sao chép nhau** dễ chiếm chỗ trong top-k bằng nội dung dư thừa; (2) **thông tin rải rác và mâu thuẫn giữa các section** (như PDF export ở `features` mâu thuẫn với `about/security` và `integrations/third-party-libraries`, hay lịch phát hành bản major tách rời khỏi trang deprecation); (3) **độ dài cực kỳ lệch** (105 → 41.246 ký tự) khiến các trang API dài và symbol phổ biến dễ áp đảo điểm lexical nếu cắt chunk không theo cấu trúc heading.

---

## 2. Chunking, BM25, RRF và Flat RAG

Thống kê kích thước chunk: `fixed` sinh **499 chunk** (trung vị 1.200, tối đa 1.200 ký tự); `heading` sinh **808 chunk** (trung vị 386, p95 1.912, tối đa 3.578 ký tự). Bảng đối chiếu top-6 gold-page recall trên 8 câu tiêu biểu (và toàn bộ 23 câu có gold page):

| Câu hỏi | Loại | Gold page(s) | `fixed` BM25 | `heading` BM25 | `heading` BM25+Embed (RRF) |
|---|---|---|---:|---:|---:|
| `q01` | single_hop | `integrations-webgl` | 1.00 | 1.00 | 1.00 |
| `q04` | single_hop | `basics-combos`, `basics-layout-basics` | 1.00 | 1.00 | 1.00 |
| `q06` | multi_hop | `features-self-links`, `features-graph-centrality` | 1.00 | 1.00 | 1.00 |
| `q09` | cross_component | `basics-map-mode`, `basics-combos` | 0.50 | 0.50 | **1.00** |
| `q10` | cross_component | `features-3d-view`, `basics-map-mode` | 0.50 | 0.50 | 0.50 |
| `q11` | conflict | `pdf-export`, `about-security`, `third-party-libraries` | 0.67 | **1.00** | **1.00** |
| `q18` | multi_hop | `about-deprecation-process`, `installing-upgrading` | 0.50 | 0.50 | **1.00** |
| `q23` | multi_hop | `about-performance`, `basics-combos`, `basics-layout-basics` | 1.00 | 1.00 | 1.00 |
| **TB 23 câu** | — | **Full gold hit (recall = 1.0)** | **92.0% (19/23)** | **93.5% (20/23)** | **97.8% (22/23)** |

**Vai trò của breadcrumb và tokenizer:** Khi cắt theo heading, các mục con ngắn (ví dụ `## Dependencies` trong `PDF Export`) sẽ mất ngữ cảnh chủ đề nếu đứng riêng; tiền tố breadcrumb (`PDF Export > Dependencies`) giữ lại tên trang và nhánh heading cho BM25, giúp `heading` bắt đủ cả 3 trang gold ở `q11` (1.00 vs 0.67 của `fixed`). Tokenizer tách tên dấu chấm và `camelCase` (`GraphNexus.webGLSupport` → `graphnexus.webglsupport`, `graphnexus`, `webglsupport`, `web`, `gl`, `support`) giúp khớp đồng thời cả truy vấn viết chính xác tên hàm API lẫn câu hỏi diễn đạt tự nhiên ("WebGL support"). Khi ghép thêm `gemini-embedding-001` qua RRF (`k=60`), recall tăng tiếp từ **93.5% → 97.8%**, cứu cả `q09` và `q18` lên 1.00.

---

## 3. Agentic loop (Sufficient Context)

| Câu | Loại | Số bước | Chuỗi hành động (`trace`) | Dừng vì |
|---|---|---:|---|---|
| `q01` | single_hop | 1 | `answer()` | Đủ ngữ cảnh ngay bước 1 (`sufficient=True`) |
| `q07` | aggregation | 2 | `open_page(graph-nexus-features-graph-centrality)[+1]` → `answer()` | Đủ ngữ cảnh sau khi mở toàn trang (`sufficient=True`); tìm thêm `eigencentrality`, nâng điểm `0.5 → 1.0` |
| `q11` | conflict | 2 | `open_page(graph-nexus-features-pdf-export)[+1]` → `answer()` | Đủ ngữ cảnh sau khi đọc trọn trang `pdf-export` (`sufficient=True`) |
| `q24` | unanswerable | 3 | `search("commercial license cost...")[+2]` → `search("pricing license...")[+2]` → `search("seat license")[+0]` | Bị kẹt (`added=0`, `sufficient=False`), từ chối đúng (`score=1.0`) |
| `q25` | unanswerable | 3 | `search("Svelte")[+4]` → `search("frameworks supported")[+4]` → `answer()` | Xác nhận danh sách framework không có Svelte (`sufficient=True`), từ chối đúng (`score=1.0`) |

*(Ghi chú: vì tìm kiếm khởi đầu đã dùng BM25 + `gemini-embedding-001` RRF đạt 97.8% gold-page recall, judge không cần gọi `follow_links` mà chủ yếu dùng `open_page` ở `q02`, `q07`, `q11`, `q13` để đọc hết phần bị cắt của trang đã tìm thấy.)*

**Chi phí so với `flat`:** Trung bình trên 25 câu, `agentic` tốn **2,3 lời gọi LLM** (+1,3 lời gọi fast-tier/câu so với `1,0` của `flat`), **2.238 / 118 tokens** (+120% token vào, +57% token ra so với `1.017 / 75`), chi phí **`$0.0031`/câu** (+48% so với `$0.0021`), và độ trễ **8,66s** (gấp 2,04 lần `4,24s` của `flat`).

---

## 4. Compiled wiki & phát hiện mâu thuẫn

Wiki biên dịch toàn bộ 110 trang (đã lọc 16 trang gần trùng `timeline-react-*`) thành **22 trang chủ đề** với **12 dòng `CONFLICT:`** trong `data/wiki/_lint.md`, trong đó mâu thuẫn PDF được phát hiện rõ ràng ở cả hai chủ đề `export` và `dependencies-security`:

- Trích nguyên văn từ `data/wiki/_lint.md` (`dependencies-security`):  
  > `CONFLICT: Using PDF chart export in Nexus requires importing PDFKit (and optionally SVG-to-PDFKit) [graph-nexus-about-security], [graph-nexus-integrations-third-party-libraries] vs chart.export() requires no external dependencies for PDF export because the PDF writer is built into Nexus [graph-nexus-features-pdf-export].`
- Trích nguyên văn từ `data/wiki/_lint.md` (`export`):  
  > `CONFLICT: chart.export() requires no external dependencies for PDF export because the PDF writer is built into Nexus [graph-nexus-features-pdf-export] vs Nexus PDF export requires the PDFKit library (and can use SVG-to-PDFKit) [graph-nexus-integrations-third-party-libraries], and Graph Nexus includes extra dependencies for map mode and PDF export [graph-nexus-installing-using-graph-nexus-with-rollup].`
- **Kiểm chứng trên trang gốc:** Hoàn toàn chính xác. `graph-nexus-features-pdf-export.md` (mục `## Dependencies`) ghi *"None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag"*, trong khi `graph-nexus-about-security.md` ghi *"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins"* và `graph-nexus-integrations-third-party-libraries.md` ghi *"PDF export uses PDFKit and can also use SVG-to-PDFKit"*. Ngoài ra `_lint.md` còn phát hiện thêm các bất nhất thật khác (ví dụ biến toàn cục UMD `Nexus` vs `GraphNexus`, hay giới hạn kích thước ảnh WebGL 256×256 vs tối đa 2 ảnh 512×512).
- **Chi phí index wiki (`out/index_costs.json`):** **132 lời gọi** (110 fast + 22 strong), **193.570** token vào / **52.537** token ra, **881,7s** thời gian LLM, tổng chi phí **`$0.4866`**.

---

## 5. Knowledge graph 3 lớp

Đồ thị đầy đủ có **746 node** và **2.746 cạnh** (chi phí build lớp LLM: 110 calls, `126.825 / 39.237` tokens, `722,5s`, **`$0.4845`**):

| Lớp | Quan hệ / Loại node chính | Số lượng |
|---|---|---:|
| **Nodes (746)** | `Symbol` (266), `Option` (122), `Page` (110), `Feature` (59), `Method` (42), `Value` (36), `Component` (28), `Library` (27), `Event` (26), `Section` (11), `Object` (11), `Mode` (8) | **746** |
| **Deterministic** | `MENTIONS` (434), `LINKS_TO` (347), `MEMBER_OF` (256), `IN_SECTION` (110), `NEXT` (95) | **1.242** |
| **LLM (semantic)** | `CONFIGURED_BY` (217), `PART_OF` (80), `DEFAULT_IS` (56), `REQUIRES` (50), `IGNORES` (21), `INCOMPATIBLE_WITH` (21), `ALTERNATIVE_TO` (18), `REPLACED_BY` (17) | **480** |
| **Derived** | `MENTIONED_IN` (646), `RELATED` (378) | **1.024** |

- **Tỉ lệ triple bị loại (kiểm toán trên 110/110 trang cache):** Sai ontology **0,0%** (0/480), sai evidence **0,0%** (0/480), fallback type về `Feature`: **0** — `gemini-4-hydrogen` tuân thủ chặt schema và trích dẫn nguyên văn.
- **3 triple hữu ích nhất:**
  1. `view3d (Option) -[INCOMPATIBLE_WITH]-> map mode (Mode)` `[graph-nexus-features-3d-view]` — *"Map mode is always 2D: `view3d` is ignored while a map is shown."* (trả lời thẳng `q10`).
  2. `PDF export (Feature) -[REQUIRES]-> PDFKit (Library)` `[graph-nexus-about-security]` — *"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins."* (nối chéo trang bảo mật với tính năng PDF).
  3. `chart.serialize (Method) -[IGNORES]-> Aggregate Links (Feature)` `[graph-nexus-features-aggregate-links]` — *"When saving your chart using chart.serialize, link aggregation is ignored."* (trả lời trực tiếp `q16`).
- **1 triple sai/khiếm khuyết lọt qua bộ lọc:** `[graph-nexus-basics-map-mode] export (Method) -[IGNORES]-> extents (Option)` với evidence *"The extents option is ignored and Nexus always generates the on-screen view of the chart."* Triple này **sai ngữ nghĩa** khi đứng độc lập vì `chart.export()` chỉ bỏ qua `extents` *trong map mode*, còn ở chế độ thường `extents` là tuỳ chọn chính (`PDF export -[CONFIGURED_BY]-> extents`), đồng thời tên `export` bị trùng với `timeline.export`. Nó lọt lưới vì `IGNORES` hợp lệ trong `RELATIONS`, `Method`/`Option` hợp lệ trong `ENTITY_TYPES`, và câu trích dẫn có mặt nguyên văn trên trang (`evidence_ok == True`) — đây là giới hạn cố hữu của biểu diễn triple nhị phân không có điều kiện ngữ cảnh.

---

## 6. GraphRAG

- **Phân tích `q11` (mâu thuẫn PDF):**
  - Seeds tìm được: `ent:pdf export`, `ent:export`, `ent:nexus`, `page:third-party-libraries`, `page:pdf-export`, `page:about-security`.
  - Subgraph với `HUB_DEGREE=40`: **151 node / 326 cạnh**; 6 trang được gắn đoạn văn vào context là `pdf-export`, `chart-export`, `graph-nexus`, `map-mode`, `api`, `installing-upgrading`.
  - So với `flat` top-6 (`third-party-libraries`, `pdf-export`, `about-security`, `basics-architecture`, `graph-nexus`): `flat` đạt **1.0** (chỉ rõ mâu thuẫn hai phía), trong khi `graph` và `hybrid` chỉ đạt **0.5** (khẳng định cần PDFKit). Nguyên nhân: ontology 8 quan hệ chỉ mã hoá được vế khẳng định (`PDF export -[REQUIRES]-> PDFKit` lặp lại từ 3 nguồn `security`, `third-party-libraries`, `installing-upgrading`) mà không mã hoá được vế phủ định ("no dependencies"), nên phần fact đầu prompt áp đảo khiến generator nghiêng hẳn về phía PDFKit.
- **Thử nghiệm bỏ hub cut-off (`HUB_DEGREE=40` → `∞`):**
  - Trên `q11`: subgraph phình từ **151 node / 326 cạnh** lên **247 node / 608 cạnh** (+64% node, +87% cạnh); các hub lớn (`page:graph-nexus-api-signatures` bậc 179, `page:basics-combos` 111, `page:basics-map-mode` 105, `page:graph-nexus` 81, `obj:Chart` 69) kéo trang nhiễu `graph-nexus-timeline-react-export` vào top-6 và đẩy `installing-upgrading` ra ngoài (điểm vẫn `0.5`, tăng nhiễu context).
  - Trên các câu chạm hub mạnh hơn, mức phình còn nghiêm trọng hơn: `q09` tăng **345 → 601 node** (chiếm **81% toàn đồ thị**!), `q10` tăng **220 → 501 node** (+128%), `q23` tăng **226 → 518 node** (+129%). Do đó hub cut-off là điều kiện bắt buộc để giữ subgraph cục bộ.

---

## 7. Benchmark

Bảng chính từ [out/benchmark.md](out/benchmark.md) (25 câu · generator & judge = `gemini-4-hydrogen`, chi phí judge không tính vào hệ thống):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| `closed_book` | 6% | 0% | 5.32 | 1.0 | 80 / 94 | 0.0008 | 0 |
| `flat` | 94% | 98% | 4.24 | 1.0 | 1017 / 75 | 0.0021 | 0 |
| `agentic` | **96%** | 96% | 8.66 | 2.3 | 2238 / 118 | 0.0031 | 0 |
| `wiki` | 82% | 92% | 3.49 | 1.0 | 1969 / 63 | 0.0034 | 0 |
| `graph` | 74% | 78% | 3.51 | 1.0 | 2884 / 58 | 0.0048 | 0 |
| `hybrid` | 90% | **100%** | 3.39 | 1.0 | 3064 / 74 | 0.0051 | 0 |

**Accuracy theo loại câu:**

| type | `closed_book` | `flat` | `agentic` | `wiki` | `graph` | `hybrid` |
|---|---:|---:|---:|---:|---:|---:|
| `aggregation` (n=2) | 0% | 75% | **100%** | **100%** | 75% | 75% |
| `conflict` (n=1) | 0% | **100%** | **100%** | **100%** | 50% | 50% |
| `cross_component` (n=3) | 0% | **100%** | **100%** | 67% | 67% | **100%** |
| `multi_hop` (n=4) | 0% | **88%** | **88%** | 75% | 50% | **88%** |
| `single_hop` (n=13) | 4% | **96%** | **96%** | 81% | 81% | 92% |
| `unanswerable` (n=2) | 50% | **100%** | **100%** | **100%** | **100%** | **100%** |

**Chi phí index một lần:** `wiki` = **132 calls**, `193.570 / 52.537` tokens, `$0.4866`; `graph` = **110 calls**, `126.825 / 39.237` tokens, `$0.4845`.

1. **Hệ thống thắng theo từng loại câu & đối chiếu dự đoán mục 0.1:**
   - `agentic` đứng đầu toàn cục (**96%**) và thắng/đồng hạng nhất ở mọi nhóm, đặc biệt vượt `flat` ở `aggregation` (**100% vs 75%**) nhờ `open_page` ở `q07` lấy trọn bảng centrality gồm `eigencentrality`.
   - `flat` (heading + BM25 + `gemini-embedding-001` RRF) mạnh hơn dự đoán ban đầu rất nhiều (**94%**, đồng hạng nhất ở `single_hop`, `multi_hop`, `cross_component`, `conflict`, `unanswerable` — trái với dự đoán `flat` sẽ thua đậm ở `conflict`/`cross_component`, vì RRF + heading breadcrumb đã kéo đủ cả 3 trang cho `q11` và cả 2 trang cho `q09`/`q14`).
   - `wiki` mạnh ở `aggregation` (100% — tổng hợp sẵn mọi centrality trên cùng 1 trang `graph-analysis.md`) và `conflict` (100% — `q11` có dòng `CONFLICT:` sẵn), nhưng rớt ở chi tiết nhỏ (`q09`=0.0, `q15`/`q16`/`q19`/`q23`=0.5) do nén 10 facts/trang làm mất chi tiết.
   - `graph` (74%) thắng `flat`/`agentic`/`wiki` ở `q12` (1.0 vs 0.5 nhờ triple `PDF export -[ALTERNATIVE_TO]-> SVG export`), nhưng thua nặng ở `multi_hop`/`single_hop` khi trang gold không lọt top-6 passage (`q14`, `q17`, `q18`, `q20` đều 0.0); bổ sung chunk ở `hybrid` cứu lại từ 74% → **90%** (+16 điểm %).
2. **Gold-page recall có giải thích được accuracy không?** Chỉ giải thích được phần thô (`closed_book` 0%→6%, `graph` 78%→74%), **nhưng recall 100% KHÔNG bảo đảm đúng**: `hybrid` đạt **100% recall** nhưng chỉ **90% accuracy** (thấp hơn `flat` 98%/94% và `agentic` 96%/96%). Các trường hợp điển hình `recall = 1.0` nhưng sai/thiếu:
   - `wiki` ở `q09` (recall 1.0, **score 0.0**): ngữ cảnh có nhắc nguồn `basics-map-mode` và `basics-combos`, nhưng phần nén fact đã bỏ mất chi tiết combo tự đóng/mở khi chuyển map mode nên generator từ chối trả lời.
   - `flat` ở `q07` (recall 1.0, **score 0.5**): truy hồi đúng trang `graph-centrality` nhưng top-6 không chứa chunk `EigenCentrality` nằm thấp hơn trên cùng trang.
   - `hybrid` ở `q11` (recall 1.0, **score 0.5**) và `q03`/`q19` (recall 1.0, **score 0.5**): context dài tới 3.064 tokens (gấp 3 lần `flat`) với nhiều fact thiên về một phía gây loãng sự chú ý và `textualize` chỉ lấy 1 chunk/trang.
3. **Điểm hoà vốn (break-even):** Công thức $N = \frac{C_{\text{index}}}{c_{\text{baseline}} - c_{\text{indexed}}}$.
   - `wiki` (`$0.0034`/q, index `$0.4866`) đắt hơn cả `flat` (`$0.0021`/q, chênh `+$0.0013`/q) lẫn `agentic` (`$0.0031`/q, chênh `+$0.0003`/q).
   - `graph` (`$0.0048`/q) và `hybrid` (`$0.0051`/q, index `$0.4845`) cũng đắt hơn `flat` (`+$0.0027` đến `+$0.0030`/q) và `agentic` (`+$0.0017` đến `+$0.0020`/q).
   - **Kết luận:** Vì mẫu số $c_{\text{baseline}} - c_{\text{indexed}} < 0$ trong mọi phép so sánh, **cả `wiki` lẫn `graph`/`hybrid` KHÔNG BAO GIỜ hoà vốn về chi phí token** ($N = \infty$). Lý do là prompt của chúng dài gấp 1,9–3,0 lần `flat` trên tầng model `strong` (`1.969–3.064` vs `1.017` input tokens).
4. **Kiểm tra tay 5 câu của judge & thiên lệch cùng model:**
   - Đối chiếu 5 câu: `flat | q07` (judge `0.5`, đồng ý — thiếu eigencentrality), `wiki | q09` (judge `0.0`, đồng ý — từ chối sai), `hybrid | q11` (judge `0.5`, đồng ý — chọn 1 phía mâu thuẫn), `wiki | q11` (judge `1.0`, đồng ý — nêu đủ 2 phía + trích nguồn), **`flat | q12` (judge `0.5` vs người chấm `1.0` — KHÔNG đồng ý)**: câu hỏi chỉ hỏi font chữ trong PDF và chuyện gì xảy ra với tiếng Trung/Ả Rập, `flat` trả lời đúng 100% (`Helvetica/Helvetica-Bold` và thay bằng `?`), nhưng judge trừ xuống `0.5` vì thiếu ý phụ "export SVG" có trong `expected` dù đề không hỏi! *(Ngoài ra ở `closed_book | q15`, judge khá dễ dãi khi cho `0.5` cho suy đoán kiến thức đồ hoạ 3D chung dù model thừa nhận không biết SDK.)*
   - **Tỉ lệ đồng ý: 4/5 (80%).** Khi judge dùng chung model `gemini-4-hydrogen` với generator, dễ xuất hiện thiên lệch tự ưu tiên văn phong của chính mình (self-preference, Panickssery et al. 2024) và ưu tiên câu trả lời dài/bao phủ thêm ý ngoài câu hỏi (verbosity bias, Zheng et al. 2023 — thể hiện ngay ở `q12`).
5. **Ý nghĩa thống kê — Bootstrap CI 95% (1.000 lần lấy mẫu lại có hoàn lại trên 25 câu):**
   - `agentic - flat`: `+2.0 pp`, 95% CI `[+0.0, +6.0]` → chứa 0 (**chưa đủ bằng chứng thống kê**).
   - `flat - hybrid`: `+4.0 pp`, 95% CI `[-4.0, +12.0]` → chứa 0 (**không có ý nghĩa**).
   - `flat - wiki`: `+12.0 pp`, 95% CI `[+0.0, +24.0]` → chạm 0 (**biên**).
   - `agentic - wiki`: `+14.0 pp`, 95% CI `[+4.0, +26.0]` → **có ý nghĩa thống kê**.
   - `flat - graph`: `+20.0 pp`, 95% CI `[+8.0, +36.0]` · `hybrid - graph`: `+16.0 pp`, 95% CI `[+4.0, +30.0]` · `flat - closed_book`: `+88.0 pp`, 95% CI `[+78.0, +98.0]` → **đều có ý nghĩa thống kê**.
   - Với $n = 25$, chỉ những chênh lệch từ khoảng **≥ 14–16 điểm phần trăm** mới đủ tách khỏi nhiễu lấy mẫu.

**Giới hạn của kết quả:** Cỡ mẫu nhỏ (25 câu; riêng `conflict` chỉ có 1 câu, `aggregation`/`unanswerable` mỗi loại 2 câu), mỗi hệ thống chạy 1 lần, judge cùng họ model với generator, dùng `reasoning_effort="low"` cho Gemini thinking, và đơn giá token `1.5/7.5` (strong), `0.75/3.75` (fast) là mức cấu hình ước lượng.

---

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **`flat` RAG (heading chunks + BM25 + Embedding RRF)** làm mặc định, kết hợp tuyến phụ **`agentic` (`open_page`/`search`)** cho các câu tổng hợp/đa ý, và chỉ chạy **`wiki` lint** ngoại tuyến trong CI để kiểm toán tài liệu — vì số liệu ở mục 7 cho thấy `flat` đã đạt **94% accuracy** (98% recall) với chi phí thấp nhất (**`$0.0021`/câu**, `$0` chi phí index LLM) và chưa có bằng chứng thống kê cho thấy `agentic` (96%, đắt hơn 48% và chậm gấp đôi) vượt trội trên câu hỏi thường. Trong khi đó `wiki` (82%) và `graph`/`hybrid` (74%–90%) vừa tốn thêm ~`$0.49` chi phí index lại vừa đắt hơn ở mỗi truy vấn nên không bao giờ hoà vốn về token. Tuy nhiên, bước biên dịch `_lint.md` của `wiki` lại có giá trị thực tế rất cao ở khâu QA tài liệu vì tự động chỉ ra các mâu thuẫn ẩn như PDFKit hay biến toàn cục UMD chỉ với dưới `$0.50` mỗi đợt phát hành."*
