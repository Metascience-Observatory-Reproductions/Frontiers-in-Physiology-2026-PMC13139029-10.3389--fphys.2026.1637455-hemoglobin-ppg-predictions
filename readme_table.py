"""Print the HTML table of README.md, "Published vs generated values", from compare.csv and MLP_net6.csv."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
c = {(r["variable"], int(r["element"])): r for r in csv.DictReader(open(HERE / "compare.csv", encoding="utf-8"))}
target = {int(r["element"]): r["value"] for r in csv.DictReader(open(HERE / "MLP_net6.csv", encoding="utf-8"))
          if r["variable"] == "target"}


def f(x):
    return f"{float(x):.6f}"


out = ["<table>",
       '<tr><th rowspan="2">vector, element</th><th rowspan="2">subject</th><th rowspan="2">target (g/dL)</th>'
       '<th colspan="2">noise (TR / TE / TV)</th><th colspan="2">stored prediction</th></tr>',
       "<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>"]
for noise, pred, elements in (("TR", "trainoutputs", [1, 2, 3, 48]), ("TE", "testoutputs", [1, 2, 10]),
                              ("TV", "valoutputs", [1, 2, 10])):
    for e in elements:
        n, o = c[(noise, e)], c[(pred, e)]
        out.append(f"<tr><td>{noise} {e}</td><td>{n['subject']}</td><td>{target[int(n['subject'])]}</td>"
                   f"<td>{f(n['published'])}</td><td>{f(n['generated'])}</td>"
                   f"<td>{f(o['published'])}</td><td>{f(o['generated'])}</td></tr>")
out.append("</table>")
print("\n".join(out))
