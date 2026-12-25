"""Short summary of the last plan and the plan backtest (for pasting into a chat)."""

import json
from pathlib import Path

d = Path("data/models/plans")
p = json.loads((d / "last_plan.json").read_text())
pl = p["plan"]
keys = ("spent", "creators", "posts", "niches", "total_views_p10_p50_p90",
        "cost_per_1000_views_p50", "candidates", "evidence")
out = {
    "plan": {k: pl[k] for k in keys},
    "top5": [{k: a[k] for k in ("creator", "niche", "posts", "spend", "views_p50")}
             for a in pl["allocation"][:5]],
    "conflicts": len(pl["conflicts"]),
    "budget_change": {k: v for k, v in p.get("budget_change", {}).items() if k != "changes"},
    "budget_curve": p.get("budget_curve"),
    "price_sensitivity": p.get("price_sensitivity"),
    "backtest": json.loads((d / "backtest.json").read_text())
    if (d / "backtest.json").exists() else None,
}
print(json.dumps(out, indent=1))
