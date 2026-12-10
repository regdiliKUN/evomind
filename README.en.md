[简体中文](README.md) | **English** | [日本語](README.ja.md)

# EvoMind · Self-Evolving Learning Engine

> **Note:** the console UI is currently in **Chinese**. Learning directions, knowledge and answers can be in any language the model handles.

> Development checks: `python -m unittest discover -s tests -p "test_*.py"`, `python tests/run_tests.py --fast`, `node --test tests/frontend_tests.cjs`. Quick checks use temporary data; see [this round's optimisation and measurement notes](tests/OPTIMIZATION.md) (Chinese).

## 2026-10-21 learning upgrade

- **Second-pass refining of knowledge**: click "Refine all books in one click" in the knowledge base to walk through all book knowledge already stored, processed book by book — no direction to choose, no 120-item limit. Progress is saved persistently, and clicking again skips content that is done and unchanged. "Refine current scope only" processes the latest 120 items of the selected direction. Original knowledge, citations and pagination history are kept, and you can stop and resume.
- **Random direction**: on the Self-evolution page, fill in a preset domain (default ZBrush) and click "Refresh directions" to get 6 candidates, or "Pick a random direction" to fill one in automatically. Random picking doesn't start learning; choose 3/6/10/16 rounds, then click "Start evolutionary learning". ZBrush has 30 built-in specific topics; other domains use combinations of generic learning dimensions.
- **One-click duplicate cleanup**: click "Clean up duplicates in one click" in the knowledge base to merge duplicate entries in the same direction whose conclusions and supplementary content match, keeping the higher-confidence representative entry and the other sources. Archived records can be restored with "Undo last cleanup", and original citations still open; similar-but-different content is never deleted automatically by vector score.
- **Search quality**: general search runs in parallel with specialised sources; ZBrush and Blender get direct links to official documentation indexes. Search redirect links and tracking parameters are handled, relevant documentation is preferred, and the number of results from one domain is limited. Long articles are refined by relevant passages; knowledge must cite the original text and pass the model's evidence check.
- **Continuous learning**: the interval can be 1–30 seconds, timed from the end of the previous round; new configurations default to 15 seconds, and old 20-minute configurations are upgraded to 30 seconds. It waits during imports, OCR, fine-tuning and refining. Clicking "Stop" on learning also turns off continuous scheduling; turning off the continuous switch only stops further scheduling, letting the current learning finish normally.
- **Run-time stability**: learning, refining, library, OCR and fine-tuning share a task admission guard, avoiding concurrency conflicts from repeated clicks or background threads that haven't started yet; a failed task start releases its slot. Library scanning now runs in the background.

See the [learning upgrade notes](LEARNING_UPGRADE.md) (Chinese) for usage and measured scope.

## 2026-10-22 automatic learning direction rotation

A new **automatic learning direction rotation** at the bottom of the "Self-evolution" page: fill in just one vague domain (e.g. "resin 3D printing") and the system runs the whole thing itself.

1. **Break down**: generates several specific sub-directions (6 by default) from the parent direction, each required to be searchable and verifiable. When the model isn't available, it falls back to assembling from a local candidate pool by parent direction, always staying within scope.
2. **Learn continuously**: learns the current sub-direction for N consecutive rounds (default 100; split into batches automatically when over the engine's per-batch limit).
3. **Switch automatically**: after N rounds it picks the next one at random from the remaining sub-directions; before switching it checks that the candidate is still within the parent direction's semantic scope, discarding and re-picking out-of-bounds ones; the last 3 directions aren't repeated.
4. **No interruptions**: when sub-directions run out, it first adds new valid sub-directions, and only recycles already-learned ones if it can't; finally there are locally assembled fallback directions.
5. **Pause and resume**: pausing lets the current round finish before stopping, and resuming continues with the remaining rounds; to skip a direction you don't want, "Skip current direction" switches to the next immediately. Progress, current direction and switching history are all stored and remain viewable after restart.
6. **Summary**: when the total round limit (default 300) is reached or you end it manually, it outputs each direction's rounds, number of new knowledge items and representative conclusions; directions discarded as out of bounds are counted separately and not counted as results. You can also get plain text directly with `?format=text`.

Parameters (rounds per direction, total round limit, number of sub-directions, no-repeat window, boundary check switch) can be changed directly in the panel and are also written back to the configuration. Round-by-round optimisation records are in [ITERATION_LOG.md](ITERATION_LOG.md) and [ITERATION_LOG_2.md](ITERATION_LOG_2.md) (Chinese).

See the [learning upgrade notes](LEARNING_UPGRADE.md) (Chinese) for usage and measured scope.

## 2026-10-29 knowledge acquisition efficiency

The bottleneck wasn't the model but **re-reading**. Pages that were fetched successfully but yielded 0 items didn't go into `learned_documents`, so the next round treated them as new material and fetched and refined them again:
of 976 successfully fetched pages in the local library, 871 were in this state; in one direction, 67 URLs were read 475 times over 463 rounds, yielding only 48 knowledge items.

Now there is an **ingestion ledger** `document_attempts` (anything read is recorded, including 0-yield ones; refining errors / user stops aren't recorded, so they can be retried),
and material selection skips them in one batch; old libraries are back-filled automatically on first start using the real fetch times. Passage selection also gained Chinese bigram scoring,
zero-signal truncation and mirror-page de-duplication; storage writes now use lazy loading by rowid + numpy to pick matching rows.

| Metric | Before | After |
|---|---:|---:|
| Total fetch/refine count for 5 sessions × 3 rounds (same corpus, same 3 knowledge items) | 108 | **24** |
| Batch insert of 30 items (17,000-item library) | 250 ms | **17 ms** |
| Batch insert of 240 items (one book) | 616 ms | **74 ms** |
| Ledger query (200,000 rows / 8 directions) | 55 ms | **0.13 ms** |

Supporting observability and safeguards:

- **Per-round funnel**: the log gets a line like `本轮漏斗：检索 42 → 选中 8 → 读取 7 → 段落 9 → 候选 23 → 核对 18 → 新增 5` (this round's funnel: searched 42 → selected 8 → read 7 → passages 9 → candidates 23 → checked 18 → added 5),
  also exposed as `engine.funnel` in `/api/status`, so you can see at a glance where a round lost material.
- **Yield rate**: `GET /api/analytics/acquisition` reports "how many articles were read / how many yielded something", to judge whether queries have drifted.
- **Idle circuit breaker**: after 3 consecutive rounds with neither new material nor new knowledge, it stops early instead of spinning through the remaining dozens of rounds.
- **Settings** gains "Material re-read interval (days)" (`doc_retry_days`, default 7, 1–365).

The evaluation process, 20 iteration records, benchmark scripts and applicable limits are in [Knowledge acquisition efficiency](ACQUISITION.md)
and the [iteration record](ACQUISITION_ITERATIONS.md) (Chinese).

## 2026-10-23 multimodal ingestion

Before this it only accepted `text/html`: images, audio, video and PDFs were rejected at the fetch stage as "non-text content", and the search stage actively filtered out `.pdf/.png/.jpg`.

Now four channels have been added, all producing **text + a modality tag**, which then go through the existing refine → evidence check → de-duplicate and store:

| Content | Channel |
|---|---|
| Images | A local vision model describes the image + transcribes text in it (falls back to RapidOCR on failure) |
| Audio | Local transcription with faster-whisper, with timestamps |
| Video | Platform subtitles first (vtt/json3/ttml) → transcribe the audio track if there are none → optional frame extraction |
| PDF | PyMuPDF text layer → page-by-page OCR for scans |

Supporting changes:

1. **Search**: four key-free media sources added — Wikimedia Commons / Openverse / Internet Archive / YouTube (yt-dlp).
2. **Pacing**: at most 2 media items per round by default, with media search every other round — so one audio transcription doesn't make a round ten times longer.
3. **Degradation**: missing vision model/ASR/yt-dlp/PyMuPDF only affects the corresponding capability; the capability cards on the "Multimodal" page show exactly what's missing and how to add it.
4. **Q&A**: `/api/chat` supports attached images, which are converted to text before entering the RAG context (the main model doesn't need vision).
5. **Traceable sources**: knowledge items' `source_kind` is tagged `image` / `audio` / `video` / `pdf`.
6. **Filling gaps**: add media to directions already learned — the model first identifies gaps "that text can't explain and need images/demos",
   then images/videos/audio are searched, refined and stored; already-read sources are skipped automatically, so you can click repeatedly and go deeper each time.
   Book-title directions ("书库 · title (author)") are automatically cleaned into searchable topics.

Measured (4090 / qwen3.8:27b): image analysis 11–15 s, a 15-page arXiv PDF 0.5 s, Chinese subtitles for a 19-minute YouTube video 2.8 s,
2 hours of audio transcribed in 42 s, full image pipeline to storage 26 s for 3 knowledge items, gap filling for one direction 2 min 53 s adding 9 video knowledge items.

The evaluation process, key changes and expected effects are in [Multimodal evaluation and rework](MULTIMODAL.md) (Chinese).

<p align="center">
  <img src="assets/icon.png" width="112" alt="EvoMind">
</p>

<p align="center">
  A local AI that goes online to learn by itself and gets stronger the more it learns.<br>
  You set the direction; it searches → reads → refines → stores → fine-tunes on its own, without you watching over it.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10+-blue" alt="python">
  <img src="https://img.shields.io/badge/platform-Windows-lightgrey" alt="platform">
  <img src="https://img.shields.io/badge/inference-Ollama-green" alt="ollama">
  <img src="https://img.shields.io/badge/license-AGPL--3.0-blue" alt="license">
</p>

---

## What problem it solves

Most "local AIs" are static: once a model is trained it's fixed, you don't know what it knows or doesn't, and you can't make it stronger.

EvoMind turns that around: **you give it just a direction and it does the rest**. It knows what it's missing, goes and fills the gaps, stores what it learns, and once it has enough, compresses the knowledge into the model weights.

## Three layers of evolution

| Layer | What it does | Takes effect in |
|---|---|---|
| **Knowledge layer (RAG)** | Autonomous search → fetch body text → LLM extracts knowledge points → semantic de-duplication and storage | Minutes |
| **Weight layer (LoRA)** | Export the knowledge base → expand into Q&A pairs → LoRA fine-tuning → merge weights | Hours of GPU |
| **Resource layer** | Identify HF models/datasets → judge relevance → download autonomously within budget | Alongside learning |

## Why it doesn't go round in circles

An ordinary crawler is "search keywords → save", and that's it.

Every round, EvoMind feeds **"knowledge already mastered" + "queries already used"** back to the model, forcing it to work out new knowledge gaps. So:

```
Round 1  →  builds the big-picture framework and core concepts
Round 3  →  moves into mechanisms, principles and quantitative details
Round 6  →  digs into edge conditions, engineering practice and controversies
```

The "what to dig into next" produced in the reflection stage becomes the top-priority gap for the next round.

## Measured results

One real run (RTX 4090 / qwen3.8:27b):

```
Direction: retrieval quality optimisation and reranking for RAG systems
3 rounds / 93 seconds → 31 knowledge items, 24 sources
```

What it learns is at this level of detail:

> In a medical-procedure reranking task, a 109M-parameter Cross-Encoder fine-tuned with ListNet beat a 4B-parameter LLM reranker by 2.6 percentage points on NDCG@3.

Ask it "should I choose a small Cross-Encoder or a large LLM?" and it answers by scenario with `[1][2][3]` citations; ask about something it hasn't learned and it says straight out "I haven't learned enough yet to answer this part" — **it doesn't make things up**.

## Quick start

### Prerequisites

- **Ollama** ([download](https://ollama.com/download))
- **Python 3.10+**
- 16 GB+ VRAM recommended (8 GB can run small models)

```bash
ollama pull qwen3.8:27b     # or any model you like
ollama pull bge-m3          # embedding model
```

### Install and start (Windows)

Windows packages are on [GitHub Releases](https://github.com/regdiliKUN/evomind/releases/latest).

**First time**: double-click **`⓪ 首次安装.cmd`** (first-time install)

It goes through: create the virtual environment → install dependencies → check Ollama → **ask whether you want an EvoMind icon on the desktop** (you can say no).

**Every time after that**: double-click **`① 双击这里启动.cmd`** (double-click here to start), or the icon on the desktop.

The browser opens the console automatically in about 10 seconds. If dependencies break, or you're told `python.exe` or `pythonw.exe` can't be found, or exit code 103, run **`② 修复环境.cmd`** (repair environment). If the original Python was moved, first install a standalone Windows x64 Python 3.13, or install Python 3.13 with uv. With the same version it tries to keep existing dependencies; when a rebuild is needed it backs up the old `.venv`. The knowledge base and settings stay in `data/`.

### Desktop icon

The installer asks once; **choosing "no" doesn't affect use at all**.

To add or remove it later, double-click **`③ 桌面图标.cmd`** (desktop icon) any time — it first tells you whether there is one, then asks whether to create or delete it.

The icon looks like this (same visual style as the web console):

<p align="center">
  <img src="assets/icon.png" width="72" alt="icon">
</p>

> It's implemented with `.lnk` + `WScript.Shell`, which correctly resolves a redirected desktop folder (e.g. a desktop on drive D),
> instead of blindly writing into `C:\Users\xxx\Desktop`.

### Manual start (cross-platform)

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
.venv/Scripts/python run.py
```

Default address `http://127.0.0.1:8765`; if the port is taken it moves to the next one automatically.

## Architecture

```
                         ┌───────────────────┐
   user sets direction → │  evolution engine │
                         └─────────┬─────────┘
                                   │
        ┌──────────────────────────┼──────────────────────────┐
        ↓                          ↓                          ↓
   ① diagnose knowledge gaps  ② multi-source search      ③ fetch body text
   (read existing knowledge,   StackExchange             trafilatura
     find the blanks)          Brave / GitHub            + SE open API
        │                      arXiv / Wiki                    │
        └──────────────────────────┼──────────────────────────┘
                                   ↓
                   ④ LLM extracts knowledge points
                   (claim + source + confidence)
                                   ↓
                   ⑤ semantic de-duplication and storage
                   (bge-m3 + cosine similarity)
                                   ↓
        ┌──────────────────────────┼──────────────────────────┐
        ↓                          ↓                          ↓
   ⑥ resource discovery       ⑦ reflect on next round   ⑧ continuous self-study
   autonomous download         produce new gaps          start the next round when idle
   within budget
```

### Code structure

```
evomind/
├── backend/
│   ├── config.py       configuration (data/config.json, hot-reloaded)
│   ├── llm.py          Ollama wrapper: chat / structured output / embeddings
│   ├── search.py       5 key-free search sources, concurrent + de-duplicated
│   ├── fetcher.py      body text extraction (trafilatura), dedicated arXiv/GitHub paths
│   ├── memory.py       SQLite WAL + numpy cosine retrieval + semantic de-duplication
│   ├── evolve.py       evolution main loop (the core of this project)
│   ├── downloader.py   size estimate → budget gate → HF download → GGUF registration
│   ├── finetune.py     dataset building + bf16 LoRA training + merging
│   ├── scheduler.py    continuous self-study scheduling
│   ├── library.py      local library: multi-folder scan + multi-format parsing + refine and store
│   └── main.py         FastAPI + SSE event stream
├── web/                console (plain JS, no build step)
├── scripts/
│   ├── install.py      first-time install: create env → install deps → ask about desktop icon
│   ├── shortcut.py     desktop shortcut create/delete (.lnk + WScript.Shell)
│   └── desktop_icon.py icon management interaction
├── assets/
│   ├── icon.ico        app icon (7 sizes: 16–256)
│   ├── icon.png        512 px preview
│   └── make_icon.py    icon generation script (Pillow + numpy)
├── data/               run-time data (not committed)
├── run.py              launcher: bring up Ollama → start the service → open the browser
├── requirements.txt
├── ⓪ 首次安装.cmd
├── ① 双击这里启动.cmd
├── ② 修复环境.cmd
├── ③ 桌面图标.cmd
└── 使用说明.html        complete guide for non-technical users (Chinese)
```

## Local library (manual import)

Use this to add what can't be fetched online — your own e-books, PDFs and notes go through the same refine-and-store pipeline after import.

### Supported formats

| Type | Formats | Notes |
|---|---|---|
| Plain text | `.txt` `.md` `.csv` | Encoding detected automatically (UTF-8 / GBK / Shift-JIS, etc.) |
| E-books | `.epub` `.pdf` `.docx` `.rtf` | EPUB parsed by chapter, PDF text layer extracted |
| Web archives | `.htm` `.html` | Body text extracted with trafilatura |
| Links | http/https | Web pages refined directly; direct PDF/EPUB links downloaded first, then parsed |

**Not handled**: images, audio/video, archives, `.doc` (convert to `.docx` first), `.xls`.

### The truth about scanned PDFs

PDFs come in two kinds: **with a text layer** (extractable) and **scanned images** (no text to extract). The system detects this automatically — fewer than 40 characters per page means a scan, marked "skipped" with the reason, so **no time is wasted parsing it**.

If you find most of your PDFs are skipped, it's because they're scans — **scans can be OCR'd**; see the next section.

## OCR for scans (recognising text from images)

Text in scanned PDFs and images can be recognised into learnable material.

### Two engines, choose as needed

| Engine | Speed | Characteristics | Best for |
|---|---|---|---|
| **Fast** RapidOCR | GPU about 0.2–0.5 s/page · CPU about 2–5 s/page | Pure text recognition, doesn't understand layout | Printed Chinese / English, batch runs |
| **Fine** local vision model | About 40–85 s/page | Understands tables, heading hierarchy, captions | Japanese, tables, complex layouts |

Measured on the same page of a Japanese technical book:

```
Fast engine: 483 chars / 6.0 s    →  lots of garbage like 「夕个么一卜」「の動·の動·」
Fine engine: 897 chars / 85.4 s   →  complete paragraphs like 「タイムシートの読み方」, clear hierarchy
```

Nearly double the characters, and the fine engine outputs complete, readable sentences. **Always use the fine engine for Japanese and table pages.**
After recognition the system checks the average characters per page and suggests switching engines below 150.

### GPU acceleration (turn it on if you have a graphics card)

By default the **CPU build** of onnxruntime is installed, so recognition only uses the CPU and the GPU sits mostly idle (measured 5% usage).
With the GPU build, all three stages — detection, orientation classification and text recognition — run on CUDA:

```bat
.venv\Scripts\pip uninstall -y onnxruntime
.venv\Scripts\pip install onnxruntime-gpu==1.22.0
```

**No separate CUDA Toolkit needed**: the project installs torch (cu124), which ships its own cudart/cublas/cudnn9;
`backend/ocr.py` adds `torch/lib` to the DLL search path at start-up, so ORT can use them directly.

Versions must match: `onnxruntime-gpu` 1.23+ needs CUDA 13; 1.22 and below use CUDA 12 (matching torch cu124).

Measured (319-page Chinese scanned book 《传奇 Zbrush 数字雕刻大师之路》, same 41-page sample):

| Configuration | Throughput | Speed-up | VRAM |
|---|---|---|---|
| CPU 1 thread (old default) | 24 pages/min | — | 0 |
| GPU 2 threads | 124 pages/min | **5.1×** | 12 GB |
| GPU 3 threads (default) | 170 pages/min | **7.0×** | 16 GB |
| GPU 6 threads | 183 pages/min | 7.6× | 18 GB |

Besides switching back end, two more things keep the GPU fed:

- **Pipelined rendering and recognition**: a separate thread renders PDF pages into a queue ahead of time (rendering on CPU, recognition on GPU),
  instead of the serial "render 150 ms → wait for recognition → render again" idling.
- **Multi-threaded concurrent recognition**: while the GPU infers, the CPU is cropping/pre-processing; interleaving several pages keeps the GPU busy.
  The thread count is chosen by VRAM (3 with ≥20 GB, otherwise 2), and can be set manually with `ocr_workers` in Settings.

The top right of the drawer shows `GPU · 3 线程` or `CPU · 1 线程` (GPU · 3 threads / CPU · 1 thread), so you can see where recognition is actually running.
Without an NVIDIA GPU, or with incomplete CUDA libraries, the program falls back to CPU automatically without errors.

### How to use it

Find a scanned book in the library (status "skipped") and click the **OCR** button next to it:

1. **Choose a page range** — enter `1-50` or `all`. Run 5–10 pages first to check quality
2. **Choose an engine** — try fast first; switch to fine if there are too few characters or too much garbage
3. **Start recognition** — runs page by page in the background, showing progress and time live
4. **Proofread** — click any page to see the original image and recognised text side by side; edit directly and click "Save proofreading"
5. **Import into the knowledge base** — goes through the same refine pipeline as other books

### Practical details

**Resume where you left off**: recognised pages are skipped automatically. If it stops halfway, next time it continues without repeating work.

**Re-recognise a single page**: if a page looks bad, select it and click "Re-recognise with another engine" to rerun just that page.

**Original image side by side**: original on the left, text on the right. Images are rendered from the PDF in real time and take no extra disk space.

**Proofreading marks**: edited pages show `✓` in the list.

**Becomes importable after recognition**: status changes from "skipped" to "importable", with chapters split into groups of 10 pages.

**Watch batch runs too**: after ticking several books and clicking "OCR selected", the library page shows a progress bar with `book N of M · overall percentage · current page of current book`; click "View" next to it to open the drawer, which automatically follows the book currently being recognised — original image, recognised text and page list are all live, switching automatically when the book changes. If you refresh the page midway, progress reconnects automatically.

**Recovers from hangs by itself**: if the recognition thread exits abnormally, "Start recognition" no longer stays unclickable (the lock is released automatically after 5 minutes without a page turn).

### Set expectations about time

A 150-page scanned book: about 15 minutes with fast, about 2–3 hours with fine.

**Run the chapters you need most first** (e.g. `1-40`) rather than the whole book. Running all 3,696 PDFs isn't realistic.

### Multiple folders

You can add any number of folders, each with its own exclusion keywords:

```
Folder A: K:\书籍\我的电子书库    exclude: 成人 (adult)
Folder B: D:\技术文档             exclude: 临时,备份 (temp, backup)
Folder C: E:\论文库               exclude: (none)
```

Exclusion rules are **path substring matches** — any path containing these words is skipped. Use them to avoid folders unsuitable for the knowledge base.

### How to trigger it

On the console's "Library" page:

1. **Scan folders** — only registers the list of books, without parsing content. About 12 seconds for 120,000 files
2. **Tick books → Import selected** — only then are they actually parsed, refined and stored
3. **Paste a link → Import from link** — a single web page or direct e-book link

Separating scan and import is deliberate: first see what's there, then decide what to import, so you don't accidentally import tens of thousands of useless books.

### Organisation and indexing after import

```
library_dirs   →  folder configuration (path, exclusion rules, last scan time)
    ↓
books          →  books (format, character count, page count, status, knowledge count, direction)
    ↓
book_chapters  →  chapters (number, title, character count, knowledge items produced by the chapter)
    ↓
knowledge      →  knowledge items (with book_id traceable back to the book)
```

Knowledge items share the same `knowledge` table as other sources, so:

- During Q&A, content from books and content learned online are retrieved together
- Each knowledge item carries `《book title》 chapter name` as its source
- By `book_id` you can see which knowledge a book contributed, and remove it together when deleting the book

**Per-book cap**: by default at most 40 chunks (about 80,000 characters) are refined per book, so a 500-page book won't run all day. Adjustable at import time.

### Statuses

| Status | Meaning |
|---|---|
| Pending parse | Registered, not yet parsed |
| Importable | Parsed successfully, has body text |
| Imported | Refined and stored |
| Skipped | Scan / too little text / unsupported format (reason stated) |
| Failed | Corrupt file or permission problem |

## Search sources and quality

Search quality directly decides whether anything gets learned. Measured conclusions:

| Source | Key needed | Quality | Notes |
|---|---|---|---|
| **StackExchange** | No | ★★★★ | Main source for modelling / 3D printing directions; Q&A text via the open API |
| **Brave Search** | Yes (free 2,000/month) | ★★★★★ | General search; noticeably more accurate when filled in |
| GitHub | No | ★★★ | Code repositories |
| arXiv | No | ★★★★ | **Only enabled for academic directions** |
| Wikipedia | No | ★★ | Conceptual content |
| Official documentation indexes | No | ★★★★ | ZBrush and Blender searched by topic directly from official indexes |
| Bing / DuckDuckGo | No | Depends on network | Run in parallel with specialised sources; empty results don't block official index search |

Two key design points:

**Short queries plus multilingual supplements.** 3–8 English keywords are preferred, keeping software names and specific operations, supplemented by official-site queries and Chinese practice queries. Query history and next knowledge gaps are kept across learning tasks.

**arXiv enabled per direction.** Words like `mesh` and `generation` mean completely different things in academic and DCC contexts — without this gate, "ZBrush polygon count trade-offs" would return a pile of `3D Mesh Generation` papers.

## Which directions can be learned and which can't

This is the easiest trap to fall into. **Directions must be broken down to a granularity "where written material exists".**

✅ Learnable:

```
Topology and subdivision strategy for character sculpting: retopology workflows in ZBrush and Blender,
quad edge flow and deformation needs, the relationship between subdivision levels and detail
```

❌ Not learnable:

```
ZBrush polygon trade-offs + 0.05 mm detail retention in resin printing + mesh watertightness + shell wall thickness
```

The latter forces together knowledge from two domains, "modelling" and "printing process", and **their intersection has almost no written material** — it's only in video tutorials, which the system can't fetch.

The right approach is to **split it into two directions and run them separately**: modelling for modelling, printing process for printing process.

## Four gates on autonomous downloads

It really does have permission to download things by itself, but **it can't fill up your disk**:

1. **Per-item size cap** — default 40 GB; anything bigger is skipped
2. **Total budget** — default 200 GB; it stops when the total would exceed it
3. **Free disk space** — checked before downloading; skipped if less than 1.15× the size
4. **Relevance filter** — the model first judges "is this useful for the current direction?"; if not, it isn't downloaded

Downloaded GGUF files are registered automatically with `ollama create` and can be switched to directly in Settings.

## Configuration

All parameters are changed on the web "Settings" page and written to `data/config.json` — **no restart needed**.

Some worth tuning:

| Parameter | Default | Description |
|---|---|---|
| `queries_per_round` | 4 | How many queries to generate per round |
| `fetch_per_round` | 8 | How many articles to read per round |
| `min_relevance` | 0.45 | Threshold for storing knowledge items; set to 0.6 to keep only strongly relevant ones |
| `dedup_threshold` | 0.93 | Semantic de-duplication threshold; 0.88 is more lenient |
| `idle_seconds` | 15 | Idle interval for continuous self-study, 1–30 s; old minute-based configs migrate automatically |
| `rotation_rounds_per_direction` | 100 | Direction rotation: consecutive rounds per sub-direction (1–2000) |
| `rotation_total_rounds` | 300 | Direction rotation: total round limit (1–100000) |
| `rotation_subdirection_count` | 6 | Direction rotation: how many sub-directions to create initially (2–20) |
| `rotation_recent_window` | 3 | Direction rotation: how many recent directions not to repeat (1–20) |
| `rotation_boundary_check` | true | Direction rotation: check semantic boundaries before switching |
| `rotation_replenish` | true | Direction rotation: add sub-directions automatically when they run out |
| `rotation_max_failures` | 2 | Direction rotation: pause after this many consecutive batches without progress (1–10) |
| `disk_budget_gb` | 200 | Total resource budget |

## Data backup and restore

"Data backup and restore" in Settings packs all learning data into a zip in one click:

| Contents | Description |
|---|---|
| `knowledge.db` | Online consistent snapshot (exportable even while the engine is writing): knowledge / books / chapters / OCR results |
| `config.json` | Current configuration, with secret fields masked |
| `manifest.json` | Backup time and row counts per table |
| `README.txt` | Manual restore steps (fallback for a new machine / new instance) |

- Backups are stored in `data/backups/`, keeping at most the latest **10**; older ones are deleted automatically;
- Save a downloaded copy elsewhere (external drive / cloud drive) — **it's what rescues you after switching machines, reinstalling or accidentally deleting data**;
- Restoring first overwrites the current database with the one in the backup, **automatically saving the current one first** (noted `pre-restore`), so everything can be rolled back;
- Restoring is refused while learning / import / OCR / continuous self-study is running, to avoid swapping out a database being written to;
- The database in a backup is checked for SQLite integrity first; corrupt packages are rejected.

## Weight layer (fine-tuning)

The console's "Weight evolution" page, in four steps:

1. Install the fine-tuning environment (about 3 GB: PyTorch + Transformers + PEFT)
2. Accumulate a few hundred items in the knowledge base
3. Generate the training set (statements are automatically rewritten as natural questions)
4. Start fine-tuning

By default it uses **bf16 LoRA + gradient checkpointing**, without depending on bitsandbytes (more stable on Windows).

### Choosing a base model

| Base | VRAM | Training time | Use |
|---|---|---|---|
| `Qwen/Qwen2.5-7B-Instruct` (default) | About 17 GB | 197 items, 1 epoch, **121 s** | Actually produces a useful model |
| `Qwen/Qwen2.5-0.5B-Instruct` | About 2 GB | Tens of seconds | Only for quickly checking the pipeline works |

Changeable in Settings. 7B was verified on an RTX 4090 (24 GB): 40.37 million trainable LoRA parameters, **0.53%** of the full model, with a 14 GB download the first time. 0.5B produces very weak results — don't expect to use it; it's only for confirming the pipeline.

> Values already stored in an existing installation's `data/config.json` take precedence over defaults; changing defaults doesn't affect old configurations.

### Training set quality decides success

Early versions had a fatal problem in the training set: questions were built directly from `topic`, and topic was often "书库 · some book title" (library · book title), giving —

```
Q: Please explain this point in the field of "书库 · FGOミステリー": In the FGO setting, repairing singularities…
A: In the FGO setting, one of the main motives for repairing singularities is to recover Holy Grail fragments…
```

The question asks "what field is this book", while the answer talks about singularity lore — **completely mismatched**. A model trained like this only parrots.

Now the model rewrites each question:

```
Q: Besides saving the world, what practical benefits does repairing singularities bring in FGO?
A: In the FGO setting, one of the main motives for repairing singularities is to recover Holy Grail fragments as a mana resource for Chaldea…
```

Rewriting is slow (about 5–6 s per item with a 27B model; 15–20 minutes for 200 items), but **this step can't be skipped**.

### Training only learns "how to answer"

`labels` masks the whole prompt section (system + user question) as `-100`, computing loss only on the assistant's answer. Otherwise the model wastes capacity learning to "repeat the question".

### Prerequisites for fine-tuning to actually work (measured conclusions)

The pipeline works, but **with too few samples, fine-tuning is as good as not doing it**. Measured data:

```
197 samples · 1 epoch · 24 steps · loss 2.20 → 2.04 · trained in 121 s
```

After training, asking the same model questions from the training set:

| Question | Training-set answer | Answer after fine-tuning |
|---|---|---|
| Minimum RAM for 64-bit ZBrush | **16 GB** (8 GB for 32-bit) | "64-bit minimum 8 GB, 32-bit 4 GB" ❌ got it backwards |
| Benefit of repairing singularities in FGO | Recovering Holy Grail fragments as a mana resource | "Gaining lots of materials and experience" ❌ game-knowledge hallucination |

**24 steps aren't enough to change a 7B model's weight distribution.** Training at this scale can't even "remember a few facts".

For real effect you need at least:

- **1,000+ samples** (currently 197)
- **3–5 epochs** (currently 1), i.e. 500–1,000 steps
- Try raising the learning rate to 2e-4

So the realistic approach is: **use the knowledge layer (RAG) first** — it takes effect instantly, can be added to and pruned, and is traceable. Once the knowledge base naturally reaches a few thousand items, consider fine-tuning to consolidate it. That's why the system is designed in two layers — not every stage needs to touch the weights.

> Sample quality decides success. Delete obviously useless content from the knowledge base before training.

## Known limitations

- **Only tested on Windows**; other platforms should work in theory but are unverified
- **The desktop icon only works on Windows** (via `.lnk` + `WScript.Shell`); the installer skips it automatically on other systems
- Free search sources **have rate limits**; Brave can be given an API key, and a proxy can be set when the network is restricted
- "0 new knowledge items" can come from fetch failures, insufficient relevance, failed evidence checks or duplicates; it doesn't mean the direction has been fully learned
- The model's evidence check helps reduce misreadings but can't replace human verification; version conflicts in the sources themselves need checking against the originals
- Bigger isn't better for fine-tuning; a few hundred samples overfit easily, so take small, frequent steps

## License

AGPL-3.0
