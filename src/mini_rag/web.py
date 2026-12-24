from __future__ import annotations

import argparse
import json
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .config import Settings
from .service import RAGService

HTML = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Локальный RAG</title>
<style>
body{font-family:system-ui;max-width:980px;margin:32px auto;padding:0 16px;background:#f6f7fb;color:#18202a}
textarea{width:100%;box-sizing:border-box;min-height:90px;padding:12px;border:1px solid #ccd3df;border-radius:8px;font-size:16px}
button{padding:10px 16px;margin:8px 8px 8px 0;border:0;border-radius:7px;background:#315efb;color:white;cursor:pointer}
button.secondary{background:#687386}.clear{position:absolute;right:8px;top:8px;margin:0;padding:0;width:28px;height:28px;border-radius:50%;background:#e2e6ee;color:#4b5563;font-size:22px;line-height:24px}
.clear:hover{background:#cbd2df}.card{background:white;padding:20px;margin:16px 0;border-radius:12px;box-shadow:0 2px 12px #0000000d}
pre{white-space:pre-wrap;background:#f0f2f6;padding:12px;border-radius:8px}.status{font-weight:700}.ok{color:#087f3e}.bad{color:#a32b2b}
.evidence{border:1px solid #e0e5ed;border-radius:8px;padding:10px;margin:8px 0}.evidence button{margin:8px 0 0;padding:6px 10px;font-size:14px}
input[type=file]{margin:8px 0}.hint{color:#687386;font-size:14px}
.modal{display:none;position:fixed;z-index:1000;inset:0;background:#111827aa;padding:5vh 16px}.modal.open{display:flex;align-items:center;justify-content:center}.modal-box{position:relative;background:white;width:min(900px,100%);max-height:90vh;border-radius:12px;box-shadow:0 12px 40px #0005;display:flex;flex-direction:column}.modal-head{padding:18px 56px 12px 20px;border-bottom:1px solid #e0e5ed}.modal-head h2{margin:0}.modal-close{position:absolute;right:14px;top:10px;margin:0;padding:0;width:34px;height:34px;border-radius:50%;background:#e2e6ee;color:#374151;font-size:25px}.modal-content{margin:0;padding:20px;overflow:auto;white-space:pre-wrap;line-height:1.55;background:white;border-radius:0 0 12px 12px} body.modal-open{overflow:hidden}
</style></head>
<body><h1>Локальный RAG</h1>
<div class="card">
<label for="question">Вопрос</label>
<div style="position:relative"><textarea id="question" placeholder="Например: На сколько дней предоставляется отпуск?"></textarea><button type="button" class="clear" aria-label="Очистить вопрос" onclick="clearQuestion()">×</button></div>
<button onclick="ask()">Задать вопрос</button><button class="secondary" onclick="build()">Перестроить индекс</button>
<label for="answer"><h3>Ответ</h3></label><textarea id="answer" readonly placeholder="Здесь появится ответ"></textarea>
<div id="evidence"></div><div id="out"></div>
</div>
<div class="card"><h2>Документы</h2><p class="hint">Загрузите TXT-документ, затем нажмите «Перестроить индекс».</p>
<input id="file" type="file" accept=".txt,text/plain"><button class="secondary" onclick="upload()">Загрузить документ</button><div id="upload-result"></div>
</div>
<div class="card"><h2>Как это работает</h2><p>Браузер обращается только к локальному Python-серверу. Сервер использует Ollama, Chroma и тот же RAGService, что и CLI.</p></div>
<div id="document-modal" class="modal" role="dialog" aria-modal="true" aria-labelledby="modal-title" onclick="closeModalOnBackdrop(event)"><div class="modal-box"><div class="modal-head"><h2 id="modal-title">Документ</h2><button class="modal-close" aria-label="Закрыть" onclick="closeModal()">×</button></div><pre id="modal-content" class="modal-content"></pre></div></div>
<script>
const out=document.getElementById('out'), evidence=document.getElementById('evidence');
function clearQuestion(){document.getElementById('question').value='';document.getElementById('question').focus()}
function show(x){const cls=x.status==='supported'||x.status==='built'?'ok':'bad';document.getElementById('answer').value=x.answer||'';evidence.innerHTML='';
 if(Array.isArray(x.evidence)&&x.evidence.length){const title=document.createElement('h3');title.textContent='Источники ответа (подтверждающие фрагменты)';evidence.appendChild(title);x.evidence.forEach(item=>{const row=document.createElement('div');row.className='evidence';const distance=item.distance===undefined?'—':item.distance;row.innerHTML='<b>Документ:</b> '+escapeHtml(item.document||'документ')+'<br><b>Часть:</b> '+escapeHtml(item.part||'—')+'<br><b>Расстояние:</b> '+escapeHtml(distance)+'<br><b>Цитата:</b><pre>'+escapeHtml(item.quote||'')+'</pre>';const button=document.createElement('button');button.textContent='Просмотреть документ целиком';button.addEventListener('click',()=>viewDocument(item.document||''));row.appendChild(button);evidence.appendChild(row)})}
 out.innerHTML='<h3 class="status '+cls+'">'+escapeHtml(x.status||'ошибка')+'</h3><pre>'+escapeHtml(JSON.stringify(x,null,2))+'</pre>'}
function escapeHtml(value){return String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
async function ask(){const q=document.getElementById('question').value;out.textContent='Выполняется...';const r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})});show(await r.json())}
async function build(){out.textContent='Индекс строится...';const r=await fetch('/api/build',{method:'POST'});show(await r.json())}
async function viewDocument(name){const r=await fetch('/api/document?name='+encodeURIComponent(name));const x=await r.json();if(!r.ok){out.innerHTML='<pre>'+escapeHtml(JSON.stringify(x,null,2))+'</pre>';return}document.getElementById('modal-title').textContent='Документ: '+x.name;document.getElementById('modal-content').textContent=x.content;document.getElementById('document-modal').classList.add('open');document.body.classList.add('modal-open')}
function closeModal(){document.getElementById('document-modal').classList.remove('open');document.body.classList.remove('modal-open')}
function closeModalOnBackdrop(event){if(event.target.id==='document-modal')closeModal()}
document.addEventListener('keydown',event=>{if(event.key==='Escape')closeModal()});
async function upload(){const file=document.getElementById('file').files[0];const target=document.getElementById('upload-result');if(!file){target.textContent='Сначала выберите TXT-файл.';return}target.textContent='Загрузка...';const data=new FormData();data.append('file',file);const r=await fetch('/api/upload',{method:'POST',body:data});const x=await r.json();target.textContent=x.message||x.error||'Готово';if(r.ok)document.getElementById('file').value=''}
</script></body></html>"""

MAX_UPLOAD = 2 * 1024 * 1024


def _safe_document(root: Path, name: str) -> Path:
    candidate = (root / unquote(name)).resolve()
    root = root.resolve()
    if candidate.parent != root or candidate.suffix.lower() != ".txt":
        raise ValueError("можно открыть только TXT-файл из каталога документов")
    return candidate


def _multipart_file(content_type: str, body: bytes) -> tuple[str, bytes]:
    header = BytesParser(policy=default).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode() + body
    )
    part = next((p for p in header.iter_parts() if p.get_content_disposition() == "form-data"), None)
    if part is None or part.get_filename() is None:
        raise ValueError("файл не передан")
    filename = Path(part.get_filename()).name
    if not filename or Path(filename).suffix.lower() != ".txt":
        raise ValueError("разрешены только TXT-файлы")
    payload = part.get_payload(decode=True) or b""
    if len(payload) > MAX_UPLOAD:
        raise ValueError("файл больше 2 МБ")
    return filename, payload


def make_handler(service: RAGService, documents: Path):
    documents = documents.resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def _send(self, payload, status=200, content_type="application/json"):
            data = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlparse(self.path).path
            try:
                if path == "/":
                    self._send(HTML.encode(), content_type="text/html")
                elif path == "/api/document":
                    name = parse_qs(urlparse(self.path).query).get("name", [""])[0]
                    source = _safe_document(documents, name)
                    if not source.is_file():
                        raise FileNotFoundError("документ не найден")
                    self._send({"name": source.name, "content": source.read_text(encoding="utf-8")})
                else:
                    self._send({"error": "not found"}, 404)
            except (ValueError, FileNotFoundError, UnicodeDecodeError) as exc:
                self._send({"error": str(exc)}, 400)

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > MAX_UPLOAD + 1024 * 1024:
                    raise ValueError("запрос слишком большой")
                body = self.rfile.read(length)
                path = urlparse(self.path).path
                if path == "/api/ask":
                    payload = json.loads(body or b"{}")
                    result = service.ask(str(payload.get("question", "")))
                elif path == "/api/build":
                    result = service.build(documents)
                elif path == "/api/upload":
                    filename, payload = _multipart_file(self.headers.get("Content-Type", ""), body)
                    documents.mkdir(parents=True, exist_ok=True)
                    target = _safe_document(documents, filename)
                    target.write_bytes(payload)
                    result = {"status": "uploaded", "message": f"Загружен файл: {filename}. Теперь перестройте индекс.", "name": filename}
                else:
                    self._send({"error": "not found"}, 404)
                    return
                self._send(result)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send({"error": str(exc)}, 400)
            except Exception as exc:
                self._send({"error": str(exc)}, 500)

    return Handler


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Local browser UI for the standalone RAG")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--documents", type=Path, default=Path("data/documents"))
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(RAGService(Settings.from_env()), args.documents))
    print(f"RAG UI: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
