"""Build outputs/dashboard.html (offline, one file)."""
import base64, json
from pathlib import Path
R = Path(__file__).resolve().parents[1]
m = json.loads((R / "outputs/metrics.json").read_text())
img = lambda n: f'<img alt="{n}" src="data:image/png;base64,{base64.b64encode((R/"figures"/n).read_bytes()).decode()}">'
rows = "".join(f"<tr><td>{n}</td><td>{m[k]['acc_80_20']:.1%}</td><td>{m[k]['A_shuffled'][0]:.3f}</td><td>{m[k]['B_new_looms'][0]:.3f}</td></tr>"
               for n, k in (("3 numbers", "basic3"), ("12 features", "full")))
html = f"""<!doctype html><meta charset="utf-8"><title>Loom fault dashboard</title>
<style>body{{font-family:Arial;max-width:960px;margin:auto;padding:16px;background:#fff;color:#111}}img{{max-width:100%}}td,th{{border:1px solid #bbb;padding:6px 12px}}table{{border-collapse:collapse}}</style>
<h1>Loom fault classifier</h1><p>{m['usable']} usable recordings. Synthetic data: not for safety decisions.</p>
<table><tr><th>Model</th><th>80/20 accuracy</th><th>Macro-F1, shuffled</th><th>Macro-F1, new looms</th></tr>{rows}</table>
""" + "".join(img(n) for n in ["counts.png", "cm_basic3_holdout.png", "cm_full_B_new_looms.png", "importance.png", "signals.png"])
(R / "outputs/dashboard.html").write_text(html)
