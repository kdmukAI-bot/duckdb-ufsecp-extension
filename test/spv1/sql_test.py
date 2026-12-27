"""
Runs the engine test's cases (vectors.py) through DuckDB, with one scan for each paycode.

    python3 test/spv1/sql_test.py <duckdb shell> <cases file> [cpu|gpu]

The transactions come with their counted keys, and the index holds tweak points, so this
needs the points: engine_test writes them with `tweaks` in place of the backend.
"""
import collections
import subprocess
import sys


def blob(hex_or_dash):
    return "NULL::BLOB" if hex_or_dash == "-" else f"unhex('{'' if hex_or_dash == '0' else hex_or_dash}')"


def main():
    shell, cases, backend = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "cpu"
    rows, scans, expected = {}, {}, collections.defaultdict(set)
    for line in open(cases):
        tx, address, payload, scan_x, scan_p, labels, tweak_x, tweak_p, roots, paid = line.split()
        prefixes = ",".join(str(int.from_bytes(bytes.fromhex(root), "big", signed=True)) for root in roots.split(","))
        rows[int(tx)] = f"('{tx}'::BLOB, {tx}, {blob(tweak_x)}, {blob(tweak_p)}, [{prefixes}]::BIGINT[])"
        scans[int(address)] = f"{blob(payload)}, {blob(scan_x)}, {blob(scan_p)}, [{labels}]::UINTEGER[]"
        if paid == "1":
            expected[int(address)].add(int(tx))
    sql = ["CREATE TABLE t(txid BLOB, height INTEGER, tweak_x BLOB, tweak_p BLOB, outputs BIGINT[]);",
           "INSERT INTO t VALUES " + ",".join(rows.values()) + ";"]
    for address, scan in scans.items():
        # The points that come back are the ones that went in
        sql.append(f"SELECT {address}, s.height, s.tweak_x IS NOT DISTINCT FROM (CASE WHEN octet_length(t.tweak_x) > 0 THEN t.tweak_x END) "
                   f"AND s.tweak_p IS NOT DISTINCT FROM (CASE WHEN octet_length(t.tweak_p) > 0 THEN t.tweak_p END) "
                   f"FROM spv1_scan((SELECT * FROM t), {scan}, backend := '{backend}') s JOIN t USING (height);")
    run = subprocess.run([shell, "-csv", "-noheader"], input="\n".join(sql), capture_output=True, text=True)
    if run.returncode or run.stderr:
        sys.exit(run.stderr or f"the shell returned {run.returncode}")
    found = collections.defaultdict(set)
    for line in run.stdout.split():
        address, tx, same = line.split(",")
        if same != "true":
            sys.exit(f"paycode {address}, transaction {tx}: other tweak points came back")
        found[int(address)].add(int(tx))
    wrong = [a for a in scans if found[a] != expected[a]]
    print(f"{backend}: {len(scans)} paycodes, {len(rows)} transactions, {sum(map(len, expected.values()))} payments, "
          f"{len(wrong)} paycodes wrong {wrong or ''}")
    sys.exit(bool(wrong))


main()
