"""Recompute the illustrative update and recovery tables in paper 4."""

updates = [("General namespace rewrite", 400.0, 4000.0, 0.56), ("Append-only delta log", 400.0, 720.0, 0.20)]
for name, logical_mb, physical_mb, seconds in updates:
    wa = physical_mb / logical_mb
    logical_bw = logical_mb / seconds / 1000.0
    physical_bw = physical_mb / seconds / 1000.0
    print(f"{name:28s} WA={wa:.1f}x logical_bw={logical_bw:.2f} GB/s physical_bw={physical_bw:.2f} GB/s")

assert updates[0][2] / updates[0][1] == 10.0
assert updates[1][2] / updates[1][1] == 1.8
assert round(updates[0][1] / updates[0][3] / 1000.0, 2) == 0.71
assert round(updates[1][1] / updates[1][3] / 1000.0, 2) == 2.00

recovery = [("70B-class", 17.5, 26.2, 0.98, 927, 1218), ("405B-class", 101.0, 151.5, 0.25, 5300, 6984)]
for row in recovery:
    print(f"{row[0]:10s} overhead={row[2] / row[1]:.2f}x recovery={row[4]} / {row[5]} ms")
assert recovery[0][2] / recovery[0][1] == 1.497142857142857
