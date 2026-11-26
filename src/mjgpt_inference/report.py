from __future__ import annotations

import html
import json
from pathlib import Path

from .runner import read_jsonl, summarize


def embed_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def render_run(output_dir: Path, *, force: bool = False) -> Path:
    summary = summarize(output_dir)
    template = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
    for result in summary["games"]:
        game_dir = output_dir / "games" / result["game_id"]
        page = game_dir / "replay.html"
        if force or not page.exists():
            data = {"result": result, "events": read_jsonl(game_dir / "events.mjai.jsonl"),
                    "decisions": read_jsonl(game_dir / "decisions.jsonl")}
            content = template.replace("/*__REPLAY_DATA__*/null", embed_json(data)) if data["events"] else (
                '<!doctype html><meta charset="utf-8"><a href="../../index.html">返回评测首页</a>'
                '<h1>比赛未产生牌谱</h1><pre>' + html.escape(result.get("error", result["status"])) + '</pre>'
            )
            page.write_text(content, encoding="utf-8")
    def percent(value):
        return f"{value * 100:.1f}%"

    rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{s['games']}</td><td>{s['hands']}</td>"
        f"<td>{s['average_rank']:.2f}</td><td>{percent(s['first_rate'])}</td>"
        f"<td>{s['average_net_score']:+.0f}</td><td>{percent(s['win_rate'])}</td>"
        f"<td>{percent(s['deal_in_rate'])}</td><td>{percent(s['riichi_rate'])}</td></tr>"
        for name, s in summary["agents"].items()
    )
    games = "".join(
        f"<tr><td><a href='games/{html.escape(r['game_id'])}/replay.html'>{html.escape(r['game_id'])}</a></td>"
        f"<td>{html.escape(r['status'])}</td><td>{html.escape(' / '.join(r['agents']))}</td>"
        f"<td>{html.escape(str(r.get('scores', [])))}</td><td>{r['elapsed_seconds']:.1f}s</td>"
        f"<td>{html.escape(r.get('error', ''))}</td></tr>" for r in summary["games"]
    )
    run = json.loads((output_dir / "run.json").read_text(encoding="utf-8"))
    elapsed = summary["elapsed_seconds"]
    speed = summary["decisions"] / elapsed if elapsed else 0
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>MJGPT 对局评测</title>
<style>body{{margin:0;background:#101b25;color:#e6edf3;font:15px system-ui,sans-serif}}main{{max-width:1400px;margin:auto;padding:36px 24px}}h1{{margin-bottom:6px}}p{{color:#b6c9d7;line-height:1.7}}a{{color:#72dbc8}}section{{background:#172936;border:1px solid #2b414e;border-radius:16px;padding:24px;margin:22px 0;overflow:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap}}th,td{{text-align:left;padding:13px 12px;border-bottom:1px solid #2b414e}}th{{color:#9ab3c5;font-weight:500}}.badges{{display:flex;gap:16px;flex-wrap:wrap}}.badge{{background:#234438;border-radius:10px;padding:14px 22px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;color:#b6c9d7}}</style>
<main><h1>MJGPT · 实战评测</h1><p>四人立直麻将 · 天凤规则 · {html.escape(run['mode'])} · 点击比赛进入离线牌桌回放</p>
<div class="badges"><div class="badge">完成 {summary['complete_games']} 场</div><div class="badge">未完成 {summary['failed_games']} 场</div><div class="badge">用时 {elapsed / 60:.1f} 分钟</div><div class="badge">{speed:.1f} 次决策 / 秒</div></div>
<section><h2>模型与基线对比</h2><table><thead><tr><th>策略</th><th>参赛次数</th><th>参赛手数</th><th>平均顺位 ↓</th><th>一位率 ↑</th><th>平均净得分 ↑</th><th>和牌率 ↑</th><th>放铳率 ↓</th><th>立直率</th></tr></thead><tbody>{rows}</tbody></table>
<p>平均顺位、一位率和净得分按参赛次数统计；和牌、放铳、立直按参赛手数统计，多家荣和只计一次放铳。同一策略控制多家时，每个座位分别计一次参赛；自我对局用于观察行为，同模型平均顺位固定为 2.5。选择概率表示策略偏好，不是胜率。</p></section>
<section><h2>比赛回放</h2><table><thead><tr><th>比赛</th><th>状态</th><th>东 / 南 / 西 / 北起始座位的策略</th><th>最终得分</th><th>耗时</th><th>错误</th></tr></thead><tbody>{games}</tbody></table></section>
<section><details><summary>运行参数与数据文件</summary><pre>{html.escape(json.dumps(run, ensure_ascii=False, indent=2))}</pre><p>原始牌谱：每场目录中的 events.mjai.jsonl；候选动作与概率：decisions.jsonl；统计：summary.json。</p></details></section></main></html>"""
    target = output_dir / "index.html"
    target.write_text(page, encoding="utf-8")
    return target
