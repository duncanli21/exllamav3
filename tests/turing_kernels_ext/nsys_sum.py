import csv, sys
r = [row for row in csv.reader(sys.stdin) if len(row) > 3]
h = r[0]
col = lambda key: next(n for n, k in enumerate(h) if k.startswith(key))
avg, inst, name = col("Avg"), col("Instances"), col("Name")
for row in r[1:]:
    print(f"{float(row[avg]) / 1000:8.2f} us  x{row[inst]:>6}  {row[name][:110]}")
