from __future__ import annotations

import html
import json
from pathlib import Path


def _write_page(directory, title, body):
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{html.escape(title)}</title><style>'
            'body{font:16px system-ui;background:#101b25;color:#e6edf3;margin:24px;line-height:1.6}'
            'a{color:#72dbc8}table{border-collapse:collapse;display:block;overflow:auto}'
            'td,th{padding:10px;border-bottom:1px solid #40505b;text-align:left}'
            'pre{white-space:pre-wrap}svg{max-width:100%;background:#172936}'
            '</style>' + f'<h1>{html.escape(title)}</h1>' + body + '</html>')
    (directory / 'index.html').write_text(page)


def render_game_replays(directory):
    from mjgpt_inference.report import embed_json
    template = (Path(__file__).parents[1] / 'mjgpt_inference' / 'replay.html').read_text()
    for game in (directory / 'games').glob('*'):
        from mjgpt_inference.runner import read_jsonl
        result = json.loads((game / 'result.json').read_text())
        data = dict(result=result, events=read_jsonl(game / 'events.mjai.jsonl'),
                    decisions=read_jsonl(game / 'decisions.jsonl'))
        (game / 'replay.html').write_text(template.replace('/*__REPLAY_DATA__*/null', embed_json(data)))


def _links(directory):
    return '<ul>' + ''.join(f'<li><a href="games/{html.escape(p.name)}/replay.html">{html.escape(p.name)}</a></li>'
                           for p in sorted((directory / 'games').glob('*'))) + '</ul>'


def render_rollout(directory, episodes):
    render_game_replays(directory)
    rows = []
    for episode in episodes:
        rewards = episode.reward_details.get('round_rewards', [])
        values = episode.reward_details.get('values', [])
        probabilities = episode.reward_details.get('probabilities', [])
        details = ''.join(f'<tr><td>{i + 1}</td><td>{v:+.3f}</td><td>{r:+.3f}</td>'
                          f'<td>{html.escape(" / ".join(f"{p:.1%}" for p in probabilities[i]))}</td></tr>'
                          for i, (v, r) in enumerate(zip(values, rewards)))
        rows.append(f'<details><summary>{html.escape(episode.game_id)} · 顺位 {episode.rank} · '
                    f'得分 {episode.score} · {len(episode.decisions)} 条学习决策</summary>'
                    '<table><tr><th>局</th><th>局初期望奖励</th><th>局末差分奖励</th>'
                    f'<th>一至四位概率</th></tr>{details}</table></details>')
    _write_page(directory, 'RL 采样与 GRP 奖励', '<p>概率为最终顺位预测；奖励为相邻预测差分，末局由真实结果校正。</p>'
                + ''.join(rows) + '<h2>牌桌回放</h2>' + _links(directory))


def render_evaluation(directory, results, summary):
    render_game_replays(directory)
    _write_page(directory, 'RL 固定对手评测', '<pre>' + html.escape(json.dumps(summary, ensure_ascii=False, indent=2))
                + '</pre><h2>保留回放</h2>' + _links(directory))


def render_training(root):
    logs = [json.loads(s) for s in (root / 'train.log.jsonl').read_text().splitlines()]
    max_round = max((r['round'] for r in logs), default=1) or 1
    curves = []
    for metric, color in [('fast_evaluation', '#ffcd80'), ('evaluation', '#72dbc8')]:
        points = [(r['round'], r[metric]['average_rank']) for r in logs if metric in r]
        if points:
            coords = ' '.join(f'{30 + x / max_round * 540:.1f},{30 + (y - 1) / 3 * 240:.1f}' for x, y in points)
            curves.append(f'<polyline points="{coords}" stroke="{color}" fill="none" stroke-width="3"/>')
    chart = ''
    if curves:
        chart = ('<p>开发平均顺位（1—4，越低越好） · <span style="color:#72dbc8">精评</span>'
                 ' · <span style="color:#ffcd80">快评</span></p>'
                 '<svg viewBox="0 0 620 310" width="620"><text x="5" y="35" fill="white">1</text>'
                 '<text x="5" y="275" fill="white">4</text>' + ''.join(curves) + '</svg>')
    links = ('<li><a href="replays/index.html">最近一轮 GRP 奖励与回放</a></li>'
             if (root / 'replays/index.html').exists() else '')
    links += ''.join(f'<li><a href="{html.escape(str(p.relative_to(root)))}/index.html">'
                    f'{html.escape(str(p.relative_to(root)))}</a></li>'
                    for p in sorted(root.glob('evaluation/*')) if (p / 'index.html').exists())
    _write_page(root, 'MJGPT 强化学习试验', chart + '<ul>' + links + '</ul><pre>'
                + html.escape(json.dumps(logs, ensure_ascii=False, indent=2)) + '</pre>')
