"""Local web interface for SearchEngine."""
import json
import os
import re
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlencode, urlsplit

from .engine import DEFAULT_CONFIG_PATH, UI_MODES, SearchEngine
from .ranking_explorer import candidate_rows

QUERY_LIMIT = 200
RESULT_LIMIT = 12
ASSET_ROOT = Path(__file__).with_name('web_assets')
STATIC_FILES = {
    '/': ('index.html', 'text/html; charset=utf-8'),
    '/styles.css': ('styles.css', 'text/css; charset=utf-8'),
    '/search.js': ('search.js', 'text/javascript; charset=utf-8'),
    '/web-common.js': ('web-common.js', 'text/javascript; charset=utf-8'),
}
EXPLORER_FILES = {
    '/': ('explorer.html', 'text/html; charset=utf-8'),
    '/styles.css': STATIC_FILES['/styles.css'],
    '/web-common.js': STATIC_FILES['/web-common.js'],
    '/explorer.css': ('explorer.css', 'text/css; charset=utf-8'),
    '/explorer.js': ('explorer.js', 'text/javascript; charset=utf-8'),
}
IMAGE_TYPES = {
    '.avif': 'image/avif',
    '.gif': 'image/gif',
    '.jpeg': 'image/jpeg',
    '.jpg': 'image/jpeg',
    '.png': 'image/png',
    '.webp': 'image/webp',
}


def corpus_image(root, relative_path):
    path = (root / relative_path).resolve()
    content_type = IMAGE_TYPES.get(path.suffix.lower())
    if content_type and path.is_relative_to(root) and path.is_file():
        return path, content_type
    return None


def corpus_original(root, document):
    meme_id = document.meme_id
    if Path(meme_id).suffix.lower() not in IMAGE_TYPES:
        meme_id += Path(document.image_path).suffix
    return corpus_image(root / 'originals', meme_id)

def create_server(engine, port=8000, *, explorer=False):
    corpus_root = engine.corpus_path.resolve().parent
    search_lock = Lock()
    static_files = EXPLORER_FILES if explorer else STATIC_FILES
    search_route = '/api/analyze' if explorer else '/api/search'

    def describe(meme_id):
        document = engine.documents[meme_id]
        parameters = urlencode({'id': meme_id})
        original = corpus_original(corpus_root, document)
        return {
            'meme_id': meme_id,
            'text': document.text,
            'thumbnail_url': '/media/thumbnail?' + parameters,
            'original_url': '/media/original?' + parameters if original else None,
        }

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(30)

        def do_GET(self):
            route = urlsplit(self.path)
            if route.path in static_files:
                name, content_type = static_files[route.path]
                self.send_bytes((ASSET_ROOT / name).read_bytes(), content_type)
                return
            if route.path not in ('/media/thumbnail', '/media/original'):
                self.send_error(404)
                return

            meme_id = parse_qs(route.query).get('id', [''])[0]
            document = engine.documents.get(meme_id)
            if document is None:
                self.send_error(404)
                return
            if route.path == '/media/original':
                image = corpus_original(corpus_root, document)
            else:
                image = corpus_image(corpus_root, document.image_path)
            if image is None:
                self.send_error(404)
                return

            path, content_type = image
            try:
                handle = path.open('rb')
            except OSError:
                self.send_error(404)
                return
            with handle:
                self.send_headers(content_type, os.fstat(handle.fileno()).st_size)
                try:
                    shutil.copyfileobj(handle, self.wfile)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def do_POST(self):
            if self.path != search_route:
                self.send_error(404)
                return
            try:
                query, mode = self.read_query()
                if explorer:
                    mode = 'clip_both'
            except (ValueError, TimeoutError) as error:
                self.send_json({'error': str(error)}, status=400)
                return

            try:
                # Inference may lazily build indexes or update the shared cache.
                with search_lock:
                    if explorer:
                        trace = engine.search_with_trace(query, mode=mode, limit=RESULT_LIMIT)
                    else:
                        hits = engine.search(query, mode=mode, limit=RESULT_LIMIT)
            except Exception as error:
                self.log_error('Search in %s failed: %s', mode, error)
                unavailable = mode != 'bm25' and isinstance(error, (ImportError, OSError))
                self.send_json(
                    {'error': 'mode_unavailable' if unavailable else 'search_failed'},
                    status=503 if unavailable else 500,
                )
                return

            if explorer:
                self.send_analysis(trace)
            else:
                self.send_json({'results': [
                    describe(hit.meme_id) | {'rank': hit.rank} for hit in hits
                ]})

        def send_analysis(self, trace):
            fusion = engine.config.get('fusion', {})
            rows = candidate_rows(trace, int(fusion.get('rrf_k', 60)))
            self.send_json({
                'candidates': [describe(row['meme_id']) | row for row in rows],
                'limits': {
                    'retrieval': max(RESULT_LIMIT, int(fusion.get('branch_depth', 50))),
                    'rerank': int(engine.config.get('reranker', {}).get('prefix_depth', 20)),
                    'scored': trace.diagnostics.get('rerank', {}).get('prefix_count', 0),
                    'final': RESULT_LIMIT,
                },
            })

        def read_query(self):
            if self.headers.get_content_type() != 'application/json':
                raise ValueError('Expected a JSON search request.')
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 4096:
                    raise ValueError
                payload = json.loads(self.rfile.read(size))
            except (ValueError, TimeoutError) as error:
                raise ValueError('Invalid search request.') from error
            if not isinstance(payload, dict) or not isinstance(payload.get('query'), str):
                raise ValueError('Enter a search query.')
            query = re.sub(r'\r\n?|\n', ' ', payload['query'])
            if len(query) > QUERY_LIMIT:
                raise ValueError(f'Use {QUERY_LIMIT} characters or fewer.')
            if not query.strip():
                raise ValueError('Enter a search query.')
            mode = payload.get('mode', 'bm25')
            if mode not in UI_MODES:
                raise ValueError('Unknown search mode.')
            return query.strip(), mode

        def send_headers(self, content_type, length, status=200):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(length))
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()

        def send_bytes(self, body, content_type, status=200):
            try:
                self.send_headers(content_type, len(body), status)
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def send_json(self, payload, status=200):
            self.send_bytes(json.dumps(payload).encode(), 'application/json', status)

    # Wait for in-flight inference when shutting down before flushing its cache.
    class SearchServer(ThreadingHTTPServer):
        daemon_threads = False

    return SearchServer(('127.0.0.1', port), Handler)


def serve_search(config_path=DEFAULT_CONFIG_PATH, corpus_path=None, port=8000, *, explorer=False):
    try:
        engine = SearchEngine.from_config(config_path, corpus_path)
    except FileNotFoundError as error:
        if error.filename == str(Path(config_path)):
            raise
        raise FileNotFoundError(
            f'{error.filename}: prepare the Memotion corpus with '
            'python -m meme_search reproduce --config configs/cp2.toml --prepare-only'
        ) from error
    try:
        with create_server(engine, port, explorer=explorer) as server:
            title = 'Meme Ranking Explorer' if explorer else 'Meme Search'
            print(f'{title} is running at http://127.0.0.1:{server.server_port}/', flush=True)
            server.serve_forever()
    finally:
        engine.flush_caches()
