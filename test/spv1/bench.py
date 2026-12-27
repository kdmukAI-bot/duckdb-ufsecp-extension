"""
Times spv1_scan on the GPU in DuckDB, table reads included, for each curve the inputs can
be on. (For the CPU, use engine_test: DuckDB scans in parallel only by row groups of
122,880 rows, so a table small enough for a short test keeps most threads idle.)

    python3 test/spv1/bench.py <duckdb shell> <cases file for sql_test.py> [rows]

The paycodes have both scan keys. One has policy 0 with no escape hatch, the least that a
row costs, and one is hybrid with an escape hatch. Label 0 is scanned as always.
"""
import re
import subprocess
import sys


def main():
    shell, cases = sys.argv[1:3]
    rows = int(sys.argv[3]) if len(sys.argv) > 3 else 400_000
    points, plans = {}, {}
    for line in open(cases):
        _, _, payload, scan_x, scan_p, _, tweak_x, tweak_p, _, _ = line.split()
        if len(tweak_x) > 1 and len(tweak_p) > 1:
            points = {"x": f"unhex('{tweak_x}')", "p": f"unhex('{tweak_p}')"}
        # the payload is 33 + 67 bytes of scan keys, the spend keys, S, and a policy byte
        if scan_x != "-" and scan_p != "-":
            plans[len(payload)] = f"unhex('{payload}'), unhex('{scan_x}'), unhex('{scan_p}'), [0]::UINTEGER[]"
    sql = [".mode csv", ".headers off", "SELECT spv1_backend();"]
    for table, x, p in (("secp256k1", 1, 0), ("p521", 0, 1), ("both_curves", 1, 1)):
        sql.append(f"CREATE TABLE {table} AS SELECT 'x'::BLOB AS txid, i::INTEGER AS height, {points['x'] if x else 'NULL::BLOB'} AS tweak_x, "
                   f"{points['p'] if p else 'NULL::BLOB'} AS tweak_p, [i]::BIGINT[] AS outputs FROM range({rows}) t(i);")
    sql.append(".timer on")
    runs = []
    for size in (min(plans), max(plans)):
        for table in ("secp256k1", "p521", "both_curves"):
            # the first run of each is a warm-up
            for warm in (True, False):
                runs.append((f"{size // 2}-byte paycode, inputs on {table}", warm))
                sql.append(f"SELECT COUNT(*) FROM spv1_scan((FROM {table}), {plans[size]}, backend := 'gpu');")
    out = subprocess.run([shell], input="\n".join(sql), capture_output=True, text=True)
    if out.returncode:
        sys.exit(out.stderr or out.stdout)
    print(out.stdout.splitlines()[0], out.stderr.strip())
    times = [float(t) for t in re.findall(r"real ([0-9.]+)", out.stdout)]
    assert len(times) == len(runs), out.stdout
    for (name, warm), seconds in zip(runs, times):
        if not warm:
            print(f"{name}: {rows / seconds:,.0f} transactions/s ({seconds:.2f} s)")


main()
