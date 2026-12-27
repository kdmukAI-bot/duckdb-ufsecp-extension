"""
Turns the draft BIP's test vectors into the engine test's input: one line for each paycode
and transaction, with the answer that the draft's Rust core gives.

    python3 test/spv1/vectors.py <test-vectors.json> <output file>

The answer is whether the transaction pays the paycode at k = 0 under the vectors' labels.
"""
import json
import sys


def main():
    vectors = json.load(open(sys.argv[1]))
    secret = vectors["key_material"]
    labels = [str(entry["m"]) for entry in vectors["labeled_addresses"]["labels"] if entry["m"]]
    lines = []
    for number, payment in enumerate(vectors["payments"]):
        if "receiving" not in payment:
            continue
        keys = payment["expected"]["keys"]
        if keys["spends_v3_plus"]:
            continue

        def counted(curve):
            return ",".join(key[curve] for key in payment["expected"]["counted_keys"] if key.get(curve)) or "-"

        roots = [o["script_pubkey"][4:20] for o in payment["expected"]["outputs"]
                 if o["script_pubkey"].startswith("5220")]
        if not roots:
            continue
        paid = {index for coin in payment["receiving"]["found"] if coin["version"] == 1 and coin["k"] == 0
                for index in coin["addresses"]}
        for index, address in enumerate(vectors["addresses"]):
            scan = address["config"]["scan"]
            payload = address["payload"]
            lines.append(" ".join([
                str(number), str(index), payload, secret["scan_x"] if scan != "p" else "-",
                secret["scan_p"] if scan != "x" else "-",
                ",".join(labels), keys["outpoint_l"], counted("x"), counted("p"),
                ",".join(roots), str(int(index in paid))]))
    with open(sys.argv[2], "w") as out:
        out.write("\n".join(lines) + "\n")
    print(len(lines), "cases")


main()
