import csv, sys, collections
rows = list(csv.reader(l for l in sys.stdin if l.startswith('"')))
hdr = rows[0]; ix = {h: i for i, h in enumerate(hdr)}
res = collections.OrderedDict()
for r in rows[1:]:
    if r[ix["ID"]] == "ID": continue
    key = (r[ix["ID"]], r[ix["Kernel Name"]].split("(")[0][:60], r[ix["Grid Size"]] if "Grid Size" in ix else "", r[ix["Block Size"]] if "Block Size" in ix else "")
    res.setdefault(key, {})[r[ix["Metric Name"]]] = r[ix["Metric Value"]]
for k, v in res.items():
    print(k[0], k[1], k[2], k[3], " ".join(f"{m.split('__')[1].split('.')[0]}={val}" for m, val in v.items()))
