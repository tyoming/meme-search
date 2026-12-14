"""Generate crisp SVG/PNG figures directly from saved evaluation and optimization artifacts."""
import csv
import html
import json
import math
import shutil
import subprocess
from pathlib import Path


FONT = 'DejaVu Sans, Arial, sans-serif'
PALETTE = {
    'blue': '#2563eb',
    'indigo': '#4f46e5',
    'teal': '#0d9488',
    'amber': '#d97706',
    'rose': '#e11d48',
    'slate': '#475569',
    'muted': '#64748b',
    'grid': '#e2e8f0',
    'axis': '#334155',
    'bg': '#ffffff',
}


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def _svg_wrap(width: int, height: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:{PALETTE["bg"]};font-family:{FONT};">\n'
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{PALETTE["bg"]}"/>\n'
        f'{body}\n</svg>\n'
    )


def _save_figure(svg_text: str, out_png: Path) -> Path:
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    svg_path = out_png.with_suffix('.svg')
    svg_path.write_text(svg_text, encoding='utf-8')
    convert = shutil.which('convert')
    if convert:
        subprocess.run(
            [convert, '-density', '180', str(svg_path), '-background', 'white', '-flatten', str(out_png)],
            check=True,
            capture_output=True,
        )
        svg_path.unlink(missing_ok=True)
        return out_png
    return svg_path


def _text(x: float, y: float, label: str, size: int = 12, color: str = '#0f172a',
          anchor: str = 'middle', weight: str = 'normal', rotate: str | None = None) -> str:
    tr = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate else ''
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
        f'fill="{color}" text-anchor="{anchor}" font-family="{FONT}"{tr}>{html.escape(label)}</text>'
    )


def plot_ranking_metrics(
    summary_path: Path,
    by_type_path: Path,
    out_png: Path,
) -> Path:
    """Grouped bar chart of All / Quotes / Situations nDCG@10 across all 9 systems."""
    sum_rows = {r['system']: float(r['ndcg_at_10']) for r in _read_tsv(summary_path)}
    type_rows = {(r['system'], r['query_type']): float(r['ndcg_at_10']) for r in _read_tsv(by_type_path)}
    order = ['bm25', 'dense_exact', 'hybrid_rrf', 'clip_image', 'final', 'final_weighted', 'clip_rerank', 'clip_candidates', 'clip_both']
    systems = [s for s in order if s in sum_rows]

    w, h = 1160, 500
    ml, mr, mt, mb = 75, 30, 80, 95
    pw, ph = w - ml - mr, h - mt - mb
    parts = [
        _text(w / 2, 32, 'Качество поиска на test (nDCG@10): All vs Цитаты vs Ситуации', 18, '#0f172a', weight='bold'),
        _text(w / 2, 54, '24 запроса, 868 оценок qrels (0 пропусков в top-10 по всем 9 системам)', 12, PALETTE['muted']),
    ]

    # Horizontal grid 0.0 .. 0.9
    for tick in [0.0, 0.2, 0.4, 0.6, 0.8]:
        y = mt + ph - (tick / 0.9) * ph
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w - mr}" y2="{y:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        parts.append(_text(ml - 10, y + 4, f'{tick:.1f}', 11, PALETTE['muted'], anchor='end'))

    parts.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{w - mr}" y2="{mt + ph}" stroke="{PALETTE["axis"]}" stroke-width="1.5"/>')
    parts.append(_text(22, mt + ph / 2, 'nDCG@10', 12, PALETTE['axis'], weight='bold', rotate='-90'))

    colors = [PALETTE['blue'], PALETTE['teal'], PALETTE['amber']]
    labels = ['All (24)', 'Цитаты (12)', 'Ситуации (12)']
    n_groups = len(systems)
    group_w = pw / n_groups
    bar_w = min(22.0, group_w * 0.24)

    for idx, sys_name in enumerate(systems):
        cx = ml + (idx + 0.5) * group_w
        vals = [
            sum_rows[sys_name],
            type_rows[(sys_name, 'quote')],
            type_rows[(sys_name, 'situation')],
        ]
        offsets = [-bar_w - 2, 0, bar_w + 2]
        for v, off, col in zip(vals, offsets, colors):
            bh = (v / 0.9) * ph
            bx = cx + off - bar_w / 2
            by = mt + ph - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            parts.append(_text(bx + bar_w / 2, by - 5, f'{v:.2f}', 9, '#1e293b'))
        short_name = sys_name.replace('clip_candidates', 'clip_cand').replace('final_weighted', 'final_w0.25')
        weight = 'bold' if sys_name in ('bm25', 'final', 'clip_both') else 'normal'
        parts.append(_text(cx, mt + ph + 22, short_name, 11, '#0f172a', weight=weight))

    # Legend
    lx = w - mr - 330
    for i, (lbl, col) in enumerate(zip(labels, colors)):
        x0 = lx + i * 112
        parts.append(f'<rect x="{x0}" y="60" width="12" height="12" rx="2" fill="{col}"/>')
        parts.append(_text(x0 + 18, 70, lbl, 11, '#1e293b', anchor='start'))

    return _save_figure(_svg_wrap(w, h, '\n'.join(parts)), out_png)


def plot_ann_tradeoff(
    ivf_test_path: Path,
    idx_comp_path: Path,
    out_png: Path,
) -> Path:
    """Two-panel figure: IVF-64 recall vs nprobe (left) and compression/rerank Recall@10 comparison (right)."""
    ivf_rows = [r for r in _read_tsv(ivf_test_path) if r['method'] != 'exact']
    comp_map = {r['method']: r for r in _read_tsv(idx_comp_path)}

    w, h = 1160, 460
    parts = [
        _text(w / 2, 30, 'Масштабирование векторного индекса: IVF-64 и сжатие (SQ8 / PQ16 + Rerank)', 17, '#0f172a', weight='bold'),
        _text(w / 2, 50, 'Корпус MiniLM 6 962 x 384d, 24 test-запроса (ANN Recall@K относительно точного поиска)', 12, PALETTE['muted']),
    ]

    # Left panel: IVF Recall vs nprobe
    ml, mt, pw, ph = 70, 85, 450, 290
    parts.append(_text(ml + pw / 2, 72, 'IVF-64: Recall@K vs nprobe (test)', 13, '#0f172a', weight='bold'))
    for tick in [0.2, 0.4, 0.6, 0.8, 0.9, 1.0]:
        y = mt + ph - tick * ph
        dash = ' stroke-dasharray="5,4"' if tick == 0.9 else ''
        col = PALETTE['rose'] if tick == 0.9 else PALETTE['grid']
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}" stroke="{col}" stroke-width="1.2"{dash}/>')
        parts.append(_text(ml - 8, y + 4, f'{tick:.2f}' if tick == 0.9 else f'{tick:.1f}', 10, PALETTE['rose'] if tick == 0.9 else PALETTE['muted'], anchor='end'))

    parts.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="{PALETTE["axis"]}" stroke-width="1.4"/>')
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="{PALETTE["axis"]}" stroke-width="1.4"/>')

    xs = [ml + (i + 0.5) * (pw / len(ivf_rows)) for i in range(len(ivf_rows))]
    pts10, pts50 = [], []
    for x, r in zip(xs, ivf_rows):
        r10 = float(r['ann_recall_at_10'])
        r50 = float(r['ann_recall_at_50'])
        y10 = mt + ph - r10 * ph
        y50 = mt + ph - r50 * ph
        pts10.append(f'{x:.1f},{y10:.1f}')
        pts50.append(f'{x:.1f},{y50:.1f}')
        parts.append(_text(x, mt + ph + 18, f"np={r['nprobe']}", 10, '#0f172a'))
        parts.append(_text(x, mt + ph + 33, f"{float(r['candidate_fraction']) * 100:.0f}%", 9, PALETTE['muted']))

    parts.append(f'<polyline fill="none" stroke="{PALETTE["blue"]}" stroke-width="2.5" points="{" ".join(pts10)}"/>')
    parts.append(f'<polyline fill="none" stroke="{PALETTE["teal"]}" stroke-width="2.5" stroke-dasharray="6,3" points="{" ".join(pts50)}"/>')
    for x, r in zip(xs, ivf_rows):
        r10 = float(r['ann_recall_at_10'])
        r50 = float(r['ann_recall_at_50'])
        y10 = mt + ph - r10 * ph
        y50 = mt + ph - r50 * ph
        parts.append(f'<circle cx="{x:.1f}" cy="{y10:.1f}" r="4.5" fill="{PALETTE["blue"]}"/>')
        parts.append(f'<circle cx="{x:.1f}" cy="{y50:.1f}" r="4" fill="{PALETTE["teal"]}"/>')
        parts.append(_text(x, y10 - 9, f'{r10:.2f}', 9, PALETTE['blue'], weight='bold'))

    parts.append(_text(ml + pw / 2, mt + ph + 54, 'nprobe (ниже — доля просмотренных векторов)', 11, PALETTE['muted']))
    parts.append(f'<rect x="{ml + pw - 140}" y="{mt + ph - 52}" width="12" height="4" fill="{PALETTE["blue"]}"/>')
    parts.append(_text(ml + pw - 122, mt + ph - 46, 'ANN Recall@10', 10, '#0f172a', anchor='start'))
    parts.append(f'<rect x="{ml + pw - 140}" y="{mt + ph - 34}" width="12" height="4" fill="{PALETTE["teal"]}"/>')
    parts.append(_text(ml + pw - 122, mt + ph - 28, 'ANN Recall@50', 10, '#0f172a', anchor='start'))

    # Right panel: Compression & PQ Rerank horizontal bars
    rx, ry, rpw, rph = 710, 85, 405, 290
    parts.append(_text(rx + rpw / 2 - 40, 72, 'Сравнение методов сжатия и PQ+Rerank', 13, '#0f172a', weight='bold'))
    picked = [
        ('flat_fp32', 'Flat FP32 (1.0x)', PALETTE['slate']),
        ('flat_sq8', 'Flat SQ8 (3.89x)', PALETTE['teal']),
        ('ivf64_sq8_np32', 'IVF-SQ8 np=32 (3.76x)', PALETTE['blue']),
        ('pq16_rerank100_np64', 'PQ16 + Rerank100', PALETTE['indigo']),
        ('ivf64_pq16_rerank100_np32', 'IVF-PQ16 + Rerank100 (np=32)', PALETTE['amber']),
        ('ivf64_pq16_np64', 'IVF-PQ16 без rerank (15.4x)', PALETTE['rose']),
    ]
    picked = [p for p in picked if p[0] in comp_map]
    row_h = rph / len(picked)
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        gx = rx + tick * rpw
        parts.append(f'<line x1="{gx:.1f}" y1="{ry}" x2="{gx:.1f}" y2="{ry + rph}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        parts.append(_text(gx, ry + rph + 18, f'{tick:.2f}', 10, PALETTE['muted']))

    for idx, (mkey, mlabel, mcol) in enumerate(picked):
        row = comp_map[mkey]
        val = float(row['ann_recall_at_10'])
        cy = ry + (idx + 0.5) * row_h
        bh = min(26.0, row_h * 0.58)
        bw = val * rpw
        parts.append(_text(rx - 10, cy + 4, mlabel, 11, '#0f172a', anchor='end'))
        parts.append(f'<rect x="{rx}" y="{cy - bh / 2:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{mcol}"/>')
        txt = f"{val:.4f} ({float(row['total_mb']):.1f} МБ, {float(row['p50_ms']):.2f} мс)"
        tx = rx + bw + 6 if val < 0.72 else rx + bw - 8
        tanchor = 'start' if val < 0.72 else 'end'
        tcol = '#0f172a' if val < 0.72 else '#ffffff'
        parts.append(_text(tx, cy + 4, txt, 10, tcol, anchor=tanchor, weight='bold'))

    parts.append(_text(rx + rpw / 2, ry + rph + 40, 'ANN Recall@10 относительно Flat FP32', 11, PALETTE['muted']))
    return _save_figure(_svg_wrap(w, h, '\n'.join(parts)), out_png)


def plot_rerank_depth_tradeoff(
    ablation_path: Path,
    latency_path: Path,
    out_png: Path,
) -> Path:
    """Plot nDCG@10 vs CPU p50 latency for CE prefix depth 0 (hybrid), 10, 20, 50."""
    abl_rows = {(r['split'], r['config']): float(r['ndcg_at_10']) for r in _read_tsv(ablation_path)}
    lat_rows = {r['system']: float(r['total_ms_p50']) for r in _read_tsv(latency_path)}

    configs = [
        ('hybrid_rrf_no_ce', 'hybrid_rrf', 'depth=0 (без CE)'),
        ('final_depth10', 'final_depth10', 'depth=10'),
        ('final_depth20', 'final', 'depth=20 (прод)'),
        ('final_depth50', 'final_depth50', 'depth=50'),
    ]

    w, h = 880, 450
    ml, mr, mt, mb = 75, 45, 80, 75
    pw, ph = w - ml - mr, h - mt - mb
    parts = [
        _text(w / 2, 30, 'Компромисс глубины реранкера Cross-Encoder (prefix_depth)', 17, '#0f172a', weight='bold'),
        _text(w / 2, 50, 'depth=20 забирает почти весь прирост качества, не удваивая задержку как depth=50', 12, PALETTE['muted']),
    ]

    max_x, min_y, max_y = 195.0, 0.50, 0.75
    for tick in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
        y = mt + ph - ((tick - min_y) / (max_y - min_y)) * ph
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w - mr}" y2="{y:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        parts.append(_text(ml - 10, y + 4, f'{tick:.2f}', 11, PALETTE['muted'], anchor='end'))
    for xtick in [0, 30, 60, 90, 120, 150, 180]:
        x = ml + (xtick / max_x) * pw
        parts.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        parts.append(_text(x, mt + ph + 20, f'{xtick} мс', 11, PALETTE['muted']))

    parts.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{w - mr}" y2="{mt + ph}" stroke="{PALETTE["axis"]}" stroke-width="1.5"/>')
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="{PALETTE["axis"]}" stroke-width="1.5"/>')
    parts.append(_text(w / 2, h - 18, 'Задержка CPU p50 (мс)', 12, PALETTE['axis'], weight='bold'))
    parts.append(_text(22, mt + ph / 2, 'nDCG@10', 12, PALETTE['axis'], weight='bold', rotate='-90'))

    for split_name, col, label_txt, dy in [('dev', PALETTE['teal'], 'dev (8 зап., 305 пар)', -12), ('test', PALETTE['blue'], 'test (24 зап., 868 пар)', 18)]:
        pts = []
        coords = []
        for cfg_key, lat_key, lbl in configs:
            if (split_name, cfg_key) not in abl_rows or lat_key not in lat_rows:
                continue
            lat_ms = lat_rows[lat_key]
            ndcg = abl_rows[(split_name, cfg_key)]
            x = ml + (lat_ms / max_x) * pw
            y = mt + ph - ((ndcg - min_y) / (max_y - min_y)) * ph
            pts.append(f'{x:.1f},{y:.1f}')
            coords.append((x, y, lbl, ndcg, lat_ms, cfg_key == 'final_depth20'))
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.5" points="{" ".join(pts)}"/>')
        for x, y, lbl, ndcg, lat_ms, is_prod in coords:
            rad = 6.5 if is_prod else 4.5
            stroke = '#0f172a' if is_prod else col
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" fill="{col}" stroke="{stroke}" stroke-width="1.5"/>')
            tx = x + 6 if 'depth=0' in lbl else x
            tanchor = 'start' if 'depth=0' in lbl else ('end' if 'depth=50' in lbl else 'middle')
            tdy = dy - 4 if (split_name == 'dev' and is_prod) else (dy + 3 if (split_name == 'test' and is_prod) else dy)
            parts.append(_text(tx, y + tdy, f'{lbl}: {ndcg:.3f}', 10, col if not is_prod else '#0f172a', anchor=tanchor, weight='bold' if is_prod else 'normal'))

    parts.append(f'<rect x="{w - mr - 190}" y="{mt + 12}" width="12" height="4" fill="{PALETTE["teal"]}"/>')
    parts.append(_text(w - mr - 172, mt + 18, 'dev (настройка)', 11, '#0f172a', anchor='start'))
    parts.append(f'<rect x="{w - mr - 190}" y="{mt + 32}" width="12" height="4" fill="{PALETTE["blue"]}"/>')
    parts.append(_text(w - mr - 172, mt + 38, 'test (оценка)', 11, '#0f172a', anchor='start'))

    return _save_figure(_svg_wrap(w, h, '\n'.join(parts)), out_png)


def plot_pareto_efficiency(
    summary_path: Path,
    hw_path: Path,
    model_opt_path: Path,
    out_png: Path,
) -> Path:
    """Pareto efficiency scatter: log10(CPU p50 ms) vs test nDCG@10 with Peak RAM & QPS."""
    sum_map = {r['system']: float(r['ndcg_at_10']) for r in _read_tsv(summary_path)}
    hw_map = {r['mode']: r for r in _read_tsv(hw_path)}
    ce_int8_row = next((r for r in _read_tsv(model_opt_path) if r['variant'] == 'cross_encoder_int8_dyn'), None)

    points = []
    for mode, label, col, dx, dy in [
        ('bm25', 'BM25 (50 МБ)', PALETTE['slate'], 8, -10),
        ('dense_exact', 'Dense exact (515 МБ)', PALETTE['muted'], 10, 14),
        ('clip_image', 'CLIP Image B (455 МБ)', PALETTE['teal'], 10, -8),
        ('hybrid_rrf', 'Hybrid RRF (527 МБ)', PALETTE['amber'], 10, 14),
        ('final', 'Final FP32 (609 МБ)', PALETTE['blue'], -12, -14),
        ('clip_both', 'CLIP Both (989 МБ)', PALETTE['rose'], -10, -14),
    ]:
        if mode in sum_map and mode in hw_map:
            points.append({
                'label': label,
                'ms': float(hw_map[mode]['p50_ms']),
                'ndcg': sum_map[mode],
                'qps': float(hw_map[mode]['single_worker_qps']),
                'ram': float(hw_map[mode]['peak_rss_mb']),
                'color': col,
                'dx': dx,
                'dy': dy,
                'pareto': mode in ('bm25', 'clip_image', 'final', 'clip_both'),
            })

    if ce_int8_row and 'final' in hw_map:
        # Estimated pipeline latency = hybrid_rrf base (~16 ms) + CE INT8 rerank p50
        est_ms = 16.4 + float(ce_int8_row['p50_ms'])
        points.append({
            'label': f'Final CE INT8 (~{est_ms:.0f} мс)',
            'ms': est_ms,
            'ndcg': float(ce_int8_row['ndcg_at_10']),
            'qps': round(1000.0 / est_ms, 1),
            'ram': 580.0,
            'color': PALETTE['indigo'],
            'dx': -8,
            'dy': -24,
            'pareto': False,
        })

    w, h = 980, 490
    ml, mr, mt, mb = 75, 50, 80, 75
    pw, ph = w - ml - mr, h - mt - mb
    min_log, max_log = math.log10(3.0), math.log10(200.0)
    min_y, max_y = 0.44, 0.75

    def px(ms: float) -> float:
        return ml + ((math.log10(ms) - min_log) / (max_log - min_log)) * pw

    def py(ndcg: float) -> float:
        return mt + ph - ((ndcg - min_y) / (max_y - min_y)) * ph

    parts = [
        _text(w / 2, 30, 'Парето-фронт эффективности: Качество vs Задержка CPU и RAM', 17, '#0f172a', weight='bold'),
        _text(w / 2, 50, 'Размер точки пропорционален Peak RAM (МБ); пунктир — Парето-оптимальные конфигурации', 12, PALETTE['muted']),
    ]

    for tick in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]:
        y = py(tick)
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w - mr}" y2="{y:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        parts.append(_text(ml - 10, y + 4, f'{tick:.2f}', 11, PALETTE['muted'], anchor='end'))
    for ms_tick in [3, 5, 10, 20, 50, 100, 150]:
        x = px(ms_tick)
        parts.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        parts.append(_text(x, mt + ph + 20, f'{ms_tick} мс', 11, PALETTE['muted']))

    parts.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{w - mr}" y2="{mt + ph}" stroke="{PALETTE["axis"]}" stroke-width="1.5"/>')
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="{PALETTE["axis"]}" stroke-width="1.5"/>')
    parts.append(_text(w / 2, h - 18, 'Онлайн-задержка CPU p50 (мс, логарифмическая шкала)', 12, PALETTE['axis'], weight='bold'))
    parts.append(_text(22, mt + ph / 2, 'test nDCG@10', 12, PALETTE['axis'], weight='bold', rotate='-90'))

    pareto_pts = sorted([p for p in points if p['pareto']], key=lambda p: p['ms'])
    poly = ' '.join(f"{px(p['ms']):.1f},{py(p['ndcg']):.1f}" for p in pareto_pts)
    parts.append(f'<polyline fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="6,4" points="{poly}"/>')

    for p in points:
        cx, cy = px(p['ms']), py(p['ndcg'])
        r = max(6.0, math.sqrt(p['ram']) * 0.45)
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{p["color"]}" fill-opacity="0.82" stroke="#0f172a" stroke-width="1.2"/>')
        anchor = 'end' if p['dx'] < 0 else 'start'
        parts.append(_text(cx + p['dx'], cy + p['dy'], p['label'], 11, '#0f172a', anchor=anchor, weight='bold'))
        parts.append(_text(cx + p['dx'], cy + p['dy'] + 13, f"{p['ndcg']:.3f} | {p['ms']:.1f} мс | {p['qps']:.0f} QPS", 9, PALETTE['muted'], anchor=anchor))

    return _save_figure(_svg_wrap(w, h, '\n'.join(parts)), out_png)


def plot_vector_spectrum(
    analytics_path: Path,
    pca_path: Path,
    out_png: Path,
) -> Path:
    """Plot cumulative variance & PCA/SVD recall retention for MiniLM 384d vs CLIP B 512d."""
    analytics = json.loads(analytics_path.read_text(encoding='utf-8'))
    pca_rows = _read_tsv(pca_path)

    w, h = 1100, 450
    ml, mt, pw, ph = 70, 85, 420, 280
    parts = [
        _text(w / 2, 30, 'Спектральный анализ эмбеддингов (MiniLM 384d vs CLIP B 512d)', 17, '#0f172a', weight='bold'),
        _text(w / 2, 50, 'Слева: накопленная дисперсия SVD; справа: ANN Recall@10 при линейном сжатии размерности', 12, PALETTE['muted']),
    ]

    # Left panel: Cumulative variance ratio
    parts.append(_text(ml + pw / 2, 72, 'Накопленная дисперсия SVD', 13, '#0f172a', weight='bold'))
    for tick in [0.2, 0.4, 0.6, 0.8, 1.0]:
        y = mt + ph - tick * ph
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        parts.append(_text(ml - 8, y + 4, f'{tick:.1f}', 10, PALETTE['muted'], anchor='end'))
    for dt in [0, 128, 256, 384, 512]:
        x = ml + (dt / 512.0) * pw
        parts.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        parts.append(_text(x, mt + ph + 18, str(dt), 10, PALETTE['muted']))
    parts.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="{PALETTE["axis"]}" stroke-width="1.4"/>')
    parts.append(_text(ml + pw / 2, mt + ph + 40, 'Число SVD-компонент (d)', 11, PALETTE['muted']))

    for key, col, lbl in [
        ('minilm_384d', PALETTE['blue'], f"MiniLM 384d (eff_rank={analytics['minilm_384d']['effective_rank']}, mean_norm={analytics['minilm_384d']['mean_vector_norm']:.2f})"),
        ('clip_b_512d', PALETTE['rose'], f"CLIP B 512d (eff_rank={analytics['clip_b_512d']['effective_rank']}, mean_norm={analytics['clip_b_512d']['mean_vector_norm']:.2f})"),
    ]:
        cv = analytics[key]['cumulative_variance_ratio']
        pts = [(int(d), float(val)) for d, val in sorted(((int(k), v) for k, v in cv.items()), key=lambda t: t[0])]
        poly = ' '.join(f'{ml + (d / 512.0) * pw:.1f},{mt + ph - v * ph:.1f}' for d, v in pts)
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.5" points="{poly}"/>')
        for d, v in pts:
            x, y = ml + (d / 512.0) * pw, mt + ph - v * ph
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{col}"/>')
        y_leg = mt + ph - (36 if key.startswith('minilm') else 18)
        parts.append(_text(ml + 12, y_leg, lbl, 10, col, anchor='start', weight='bold'))

    # Right panel: ANN Recall@10 vs target_dim
    rx, rpw = 610, 430
    parts.append(_text(rx + rpw / 2, 72, 'ANN Recall@10 после сжатия (PCA / uncentered SVD)', 13, '#0f172a', weight='bold'))
    for tick in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        y = mt + ph - tick * ph
        parts.append(f'<line x1="{rx}" y1="{y:.1f}" x2="{rx + rpw}" y2="{y:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        parts.append(_text(rx - 8, y + 4, f'{tick:.1f}', 10, PALETTE['muted'], anchor='end'))
    for dt in [64, 128, 192, 256, 384, 512]:
        x = rx + (dt / 512.0) * rpw
        parts.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        parts.append(_text(x, mt + ph + 18, str(dt), 10, PALETTE['muted']))
    parts.append(f'<line x1="{rx}" y1="{mt + ph}" x2="{rx + rpw}" y2="{mt + ph}" stroke="{PALETTE["axis"]}" stroke-width="1.4"/>')
    parts.append(_text(rx + rpw / 2, mt + ph + 40, 'Целевая размерность', 11, PALETTE['muted']))

    for space_key, col, lbl in [
        ('minilm_384d', PALETTE['blue'], 'MiniLM (centered PCA)'),
        ('clip_b_512d', PALETTE['rose'], 'CLIP B (uncentered SVD)'),
    ]:
        rows = sorted([r for r in pca_rows if r['space'] == space_key], key=lambda r: int(r['target_dim']))
        poly = ' '.join(
            f"{rx + (int(r['target_dim']) / 512.0) * rpw:.1f},{mt + ph - float(r['ann_recall_at_10']) * ph:.1f}"
            for r in rows
        )
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.5" points="{poly}"/>')
        for r in rows:
            d = int(r['target_dim'])
            rec = float(r['ann_recall_at_10'])
            x, y = rx + (d / 512.0) * rpw, mt + ph - rec * ph
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{col}"/>')
            if d in (64, 128, 256):
                dy = -9 if space_key.startswith('minilm') else 16
                anchor = 'start' if (space_key.startswith('minilm') and d == 256) else 'middle'
                dx = 6 if (space_key.startswith('minilm') and d == 256) else 0
                parts.append(_text(x + dx, y + dy, f'{rec:.2f}', 9, col, anchor=anchor, weight='bold'))

    parts.append(f'<line x1="{rx + 14}" y1="{mt + 18}" x2="{rx + 36}" y2="{mt + 18}" stroke="{PALETTE["blue"]}" stroke-width="2.5"/>')
    parts.append(_text(rx + 42, mt + 22, 'MiniLM (centered PCA)', 10, '#0f172a', anchor='start'))
    parts.append(f'<line x1="{rx + 14}" y1="{mt + 36}" x2="{rx + 36}" y2="{mt + 36}" stroke="{PALETTE["rose"]}" stroke-width="2.5"/>')
    parts.append(_text(rx + 42, mt + 40, 'CLIP B (uncentered SVD; centered=0.00!)', 10, '#0f172a', anchor='start'))

    return _save_figure(_svg_wrap(w, h, '\n'.join(parts)), out_png)


def generate_all_figures(
    final_dir: str | Path = 'artifacts/final',
    opt_dir: str | Path = 'artifacts/benchmarks/optimization',
    latency_path: str | Path = 'artifacts/benchmarks/latency/latency.tsv',
    output_dir: str | Path = 'docs/figures',
) -> list[str]:
    """Generate all 5 project figures into `output_dir` and return generated file paths."""
    final_root = Path(final_dir)
    opt_root = Path(opt_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    generated = [
        str(plot_ranking_metrics(final_root / 'metrics_summary.tsv', final_root / 'metrics_by_type.tsv', out_root / 'ranking_metrics.png')),
        str(plot_ann_tradeoff(final_root / 'ivf/ivf_test.tsv', opt_root / 'index_compression.tsv', out_root / 'ann_tradeoff.png')),
        str(plot_rerank_depth_tradeoff(opt_root / 'branch_ablations.tsv', Path(latency_path), out_root / 'rerank_depth_tradeoff.png')),
        str(plot_pareto_efficiency(final_root / 'metrics_summary.tsv', opt_root / 'hardware_profile.tsv', opt_root / 'model_optimization.tsv', out_root / 'pareto_efficiency.png')),
        str(plot_vector_spectrum(opt_root / 'vector_analytics.json', opt_root / 'pca_compression.tsv', out_root / 'vector_spectrum.png')),
    ]
    return generated
