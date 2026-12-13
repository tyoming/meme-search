import html
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .formats import load_qrels, save_qrels


STYLE = """
body{font:17px system-ui,sans-serif;margin:2rem auto;padding:0 1rem;max-width:44rem;color:#17202b}
header,nav,form{display:flex;gap:1rem;align-items:center;flex-wrap:wrap}
main{padding:1.25rem 0}h1,h2{line-height:1.2}h2{margin:.7rem 0}
figure{margin:0 0 1rem}img{max-width:100%;max-height:55vh;width:auto;height:auto}
figcaption{margin:.75rem 0;overflow-wrap:anywhere}
button{font:inherit;padding:.5rem .9rem;cursor:pointer}
progress{width:12rem}small{color:#3d5261}a{color:#195d8c}dl{display:grid;grid-template-columns:auto 1fr;gap:.2rem .7rem}
dd{margin:0}
"""


def render_card(pairs, index, queries, documents, grades):
    count = len(pairs)
    done = sum(key in grades for key in pairs)
    controls = '<a href="/qrels.tsv" download>Download TSV</a>'
    if index is None:
        revisit = ' <a href="/?card=1">Review cards</a>' if count else ''
        content = f'<h2>Pool complete</h2><p>{done} of {count} pairs judged.</p>{revisit}'
    else:
        key = pairs[index]
        query = queries[key[0]]
        document = documents[key[1]]
        links = []
        if index > 0:
            links.append(f'<a href="/?card={index}">Previous card</a>')
        if index + 1 < count:
            links.append(f'<a href="/?card={index + 2}">Next card</a>')
        grade = grades.get(key, 'unjudged')
        content = f"""
        <small>Card {index + 1} / {count} · Saved grade: {grade}</small>
        <h2>{html.escape(query.query)}</h2>
        <figure>
          <img src="/image/{index + 1}" alt="Meme under review">
          <figcaption>{html.escape(document.text)}</figcaption>
        </figure>
        <form method="post" action="/rate">
          <input type="hidden" name="card" value="{index + 1}">
          <button name="relevance" value="0" accesskey="0">0 · Irrelevant</button>
          <button name="relevance" value="1" accesskey="1">1 · Related</button>
          <button name="relevance" value="2" accesskey="2">2 · Relevant</button>
        </form>
        <dl><dt>0</dt><dd>Only a word, template or tone matches.</dd>
            <dt>1</dt><dd>The topic matches and an important part of the intent is missing.</dd>
            <dt>2</dt><dd>The meme fits the specific situation or contains the requested phrase.</dd></dl>
        <nav>{' '.join(links)} <a href="/">Next unjudged</a></nav>
        """
    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Meme relevance judging</title><style>{STYLE}</style>
<h1>Meme relevance judging</h1>
<header><progress value="{done}" max="{max(count, 1)}"></progress><span>{done} / {count}</span>{controls}</header>
<main>{content}</main>
</html>"""


def serve_labels(pairs, grades, queries, documents, corpus_path, output, port):
    corpus_directory = Path(corpus_path).resolve().parent
    output = Path(output)
    if output.exists():
        grades = {**grades, **load_qrels(output)}
    unknown = next((key for key in grades if key[0] not in queries or key[1] not in documents), None)
    if unknown:
        raise ValueError(f'unknown pair in {output}: {unknown}')
    images = [(corpus_directory / documents[meme_id].image_path).resolve() for _, meme_id in pairs]
    if any(not path.is_relative_to(corpus_directory) or not path.is_file() for path in images):
        raise ValueError('a pool image is missing or outside the corpus directory')

    class Handler(BaseHTTPRequestHandler):
        def respond(self, data, media, attachment=None):
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', media)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            if attachment:
                self.send_header('Content-Disposition', f'attachment; filename="{attachment}"')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == '/qrels.tsv':
                self.respond(output.read_bytes(), 'text/tab-separated-values; charset=utf-8', 'qrels.tsv')
                return
            if url.path.startswith('/image/'):
                card_number = url.path.removeprefix('/image/')
                if not card_number.isascii() or not card_number.isdecimal() or not 1 <= int(card_number) <= len(images):
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self.respond(images[int(card_number) - 1].read_bytes(), 'image/jpeg')
                return
            if url.path != '/':
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            card = parse_qs(url.query).get('card')
            if card is None:
                index = next((n for n, key in enumerate(pairs) if key not in grades), None)
            else:
                number = card[0]
                if not number.isascii() or not number.isdecimal() or not 1 <= int(number) <= len(pairs):
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                index = int(number) - 1
            self.respond(render_card(pairs, index, queries, documents, grades).encode(), 'text/html; charset=utf-8')

        def do_POST(self):
            if self.path != '/rate':
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            length = self.headers.get('Content-Length', '')
            if not length.isascii() or not length.isdecimal() or not 1 <= int(length) <= 1024:
                self.send_error(HTTPStatus.BAD_REQUEST)
                return
            try:
                values = parse_qs(self.rfile.read(int(length)).decode('ascii'))
                card = int(values['card'][0])
                relevance = values['relevance'][0]
                if not 1 <= card <= len(pairs) or relevance not in ('0', '1', '2'):
                    raise ValueError
            except (KeyError, ValueError):
                self.send_error(HTTPStatus.BAD_REQUEST)
                return
            new_grades = grades | {pairs[card - 1]: int(relevance)}
            save_qrels(output, new_grades)
            grades.update(new_grades)
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header('Location', '/')
            self.end_headers()

    with HTTPServer(('127.0.0.1', port), Handler) as server:
        save_qrels(output, grades)
        print(f'http://127.0.0.1:{server.server_port}', flush=True)
        server.serve_forever()
