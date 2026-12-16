"""Generate compact, versionable outputs offline."""
import csv
import json
from pathlib import Path
from html import escape

from .study import run

TITLE = 'Average precision on held-out firms'
METRIC = 'ap'


def chart(rows):
    values = [r[METRIC] for r in rows]
    scale = max(max(map(abs, values)), 1e-10)
    width = 340 if min(values) < 0 else 420
    origin = 265 if min(values) < 0 else 200
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="{90+46*len(rows)}">',
             '<rect width="100%" height="100%" fill="#f3f7fa"/>',
             '<g font-family="sans-serif" fill="#163048" font-size="16">',
             f'<text x="24" y="37" font-size="21" font-weight="bold">{escape(TITLE)}</text>']
    for i, (row, value) in enumerate(zip(rows, values)):
        y = 64 + i*46
        bar = width*abs(value)/scale
        x = origin if value >= 0 else origin-bar
        parts.extend([f'<text x="24" y="{y+17}">{escape(str(next(iter(row.values()))))}</text>',
                      f'<rect x="{x:.2f}" y="{y}" width="{bar:.2f}" height="22" rx="4" fill="#087e82"/>',
                      f'<text x="730" y="{y+17}" text-anchor="end">{value:.4f}</text>'])
    return '\n'.join(parts + ['</g></svg>'])


def main():
    out = Path('reports')
    out.mkdir(exist_ok=True)
    rows = json.loads(json.dumps(run(), allow_nan=False),
                      parse_float=lambda v: round(float(v), 6))
    result = json.dumps(rows, indent=2) + '\n'
    (out / 'metrics.json').write_text(result)
    with (out / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (out / 'comparison.svg').write_text(chart(rows) + '\n')
    print(result)


if __name__ == '__main__':
    main()
