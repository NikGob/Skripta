# Desktop studio and MCP server

The desktop studio is a Wails application (Go shell + web frontend) around
a FastAPI backend. The same backend also serves an MCP (Model Context
Protocol) server so external clients can submit texts and fetch finished
pages.

## Building and launching

Prerequisites: Python 3.10+ with the `studio` extras, plus
[Wails v2](https://wails.io) and a recent Node.js for the desktop shell.

```bash
# backend deps (includes fastapi, uvicorn, mcp)
py -3.11 -m pip install -e .[studio]

# run the API alone (dev mode)
skripta-api                      # serves on 127.0.0.1:8795

# desktop app
cd desktop_app
wails dev                                   # hot-reload development
wails build                                 # production binary
```

The API host/port come from `config.studio_port()`: `127.0.0.1:8795` by
default, overridable with the `SKRIPTA_PORT` environment
variable. All state lives under `<DATA_DIR>/app/` (SQLite database, job
records, issue crops), so the app never writes next to the executable.

### How the desktop shell finds the backend

`Skripta.exe` reuses a backend that is already listening on the
port; otherwise it starts one. The backend script is looked up in this order:

1. `SKRIPTA_BACKEND` (the script itself or a folder containing
   `api_server.py` / `backend/api_server.py`),
2. next to the executable and up to five parent folders (`backend/`,
   `desktop_app/backend/`) - this covers both `desktop_app/build/bin/` in a
   source checkout and a portable folder with `backend/` beside the exe,
3. the current working directory.

The Python interpreter is chosen in this order: `SKRIPTA_PYTHON`,
a `.venv`/`venv` in the repository root, `py -3.11` / `py -3` (Windows),
`python`, `python3`. When the window closes, the shell asks the backend to
unload models (`POST /api/system/shutdown`) and then stops the process it
started. `scripts/start_skripta.bat` / `scripts/start_skripta.sh` do the same
discovery for the API alone.

### Interface language

The UI ships in English and Russian. Switch with the EN | RU toggle in the
navigation rail or in Settings; the choice is stored in the backend settings
(`ui_language`) and in the browser's local storage, so it survives restarts
and is shared between the desktop window and a browser tab.

The backend is intentionally light: importing `api_server` takes well under
two seconds and pulls in neither torch, transformers nor diffusers. Heavy
ML imports happen lazily and only on machines that actually have the `ml`
extras installed; jobs with `engine: "draft"` run everywhere.

## REST API reference

All routes are served by the FastAPI app in `desktop_app/backend/api_server.py`.

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/health` | liveness probe |
| GET | `/api/gpu` | GPU load, VRAM usage, loaded models |
| POST | `/api/gpu/unload` / `/api/gpu/preload` | free / pre-load model VRAM |
| GET | `/api/models` | available and active checkpoints |
| POST | `/api/models/select` / `/api/models/import` | activate / import a checkpoint |
| GET | `/api/settings` | current settings (incl. `ui_language`) |
| PUT | `/api/settings` | update settings (e.g. `{"ui_language": "ru"}`) |
| GET | `/api/papers` | catalogue: built-ins, custom templates, aliases |
| GET | `/api/papers/{kind}/preview` | PNG thumbnail of a paper |
| POST | `/api/jobs` | queue a render job |
| GET | `/api/jobs` | list recent jobs (filter by query/status) |
| GET | `/api/jobs/{id}` | job status/record |
| GET | `/api/jobs/{id}/pdf` | download the rendered PDF |
| GET | `/api/jobs/{id}/pages/{n}` | download one page as PNG |
| POST | `/api/jobs/{id}/cancel` | cancel a running generation |
| POST | `/api/jobs/{id}/copy-downloads` | copy the PDF into the Downloads folder |
| DELETE | `/api/jobs/{id}` | delete a job and its files |
| POST | `/api/issues` | report a problem page |
| GET | `/api/issues` | list issues (filter by status/job) |
| PATCH | `/api/issues/{id}` | update an issue (e.g. mark fixed) |
| DELETE | `/api/issues/{id}` | delete an issue |
| GET | `/api/issues/{id}/crop` | the annotated crop image of an issue |
| POST | `/api/system/reveal` | reveal a path in the file manager |
| GET | `/api/system/paths` | data directory layout |
| POST | `/api/system/shutdown` | unload models and stop the worker |
| GET | `/api/mcp/config` | ready-to-paste MCP client config |
| GET | `/api/events` | SSE stream: progress, GPU stats, live previews |

### Jobs

```json
POST /api/jobs
{
  "text_body": "Two paragraphs of notes...",
  "engine": "draft",        // or "emuru" when the ml extras + a checkpoint exist
  "paper": "lined",         // any builtin id, alias or custom:<file>
  "mode": "text",           // "text" or "stem" ("rus" is accepted as an alias of "text")
  "pen": "dark_blue",       // black | dark_blue | blue
  "language": "auto",       // auto | en | ru
  "show_header": false,     // true: author / topic / subtitle / tag / date_str on page 1
  "use_scanned_paper": false,
  "seed": 42
}
```

Empty text is rejected with 400. The response is the queued job record (with
its `id`, `status: "queued"` and the normalized `mode`); the worker renders in
the background while the UI streams progress over `/api/events`. Poll
`GET /api/jobs/{id}` until `status` becomes `done` (or `failed`). A finished
record carries `page_count` and `pdf_exists`; the PDF is downloadable at
`GET /api/jobs/{id}/pdf`, single pages as PNG at
`GET /api/jobs/{id}/pages/{n}`.

### Issues

The studio workflow for corrections: render, spot a bad page, circle it with
the pencil tool, report it, fix the underlying input, re-render, then mark
the issue fixed. `bbox` is the circled region in normalized 0..1 page
coordinates; the backend stores a cropped image with the strokes overlaid:

```json
POST /api/issues   {"job_id": "<id>", "page_num": 1, "bbox": [0.1, 0.1, 0.6, 0.4],
                    "strokes": [[[0.12, 0.11], [0.3, 0.2]]], "note": "descender clipped", "category": "letter"}
PATCH /api/issues/{id}   {"status": "fixed", "resolution_note": "re-transcribed page 12"}
```

### System

`GET /api/system/paths` returns the resolved data directories
(`data_dir`, `models_dir`, `templates_dir`, `scanned_paper_dir`,
`styles_dir`, `glyph_bank_dir`) for the current `SKRIPTA_DATA_DIR`.

## MCP server

Start it with the console script (or `skripta.studio_entry.run_mcp`):

```bash
skripta-mcp
```

It talks to the local backend over HTTP and starts it automatically when it
is not running. The backend serves a ready-to-paste client config at
`GET /api/mcp/config` (also shown with a copy button in Settings & MCP); its
`config_json` field contains a standard `mcpServers` block with the real
interpreter and script paths of your machine:

```json
{
  "mcpServers": {
    "skripta": {
      "command": "/path/to/python",
      "args": ["/path/to/skripta/desktop_app/backend/mcp_server.py"],
      "env": {
        "SKRIPTA_PORT": "8795",
        "SKRIPTA_DATA_DIR": "/path/to/handwriting-data"
      }
    }
  }
}
```

The exposed tools mirror the REST API: `generate_document` (render a
handwritten PDF from text and store it in history), `list_documents`,
`get_document`, `list_issues` / `resolve_issue` (the pencil review workflow),
`list_models`, `get_gpu_status` and `unload_vram`.

## Data layout under `<DATA_DIR>/app/`

```text
app/
  skripta.db   jobs, settings and issue records (SQLite)
  jobs/<id>/               per-job workspace: the PDF and pages/*.png
  issues/                  cropped, annotated page images attached to issues
```

Job workspaces are removed by `DELETE /api/jobs/{id}`; issue crops are
removed with their issue.
