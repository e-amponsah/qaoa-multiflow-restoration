# Data

The experiments use five SNDlib networks (abilene, geant, janos-us, nobel-germany, polska) in the
JSON format of TopoHub. The files are not redistributed here. Download them with

```
python data/fetch_data.py
```

The script fetches each file from TopoHub at commit `7a6cc7f6bdddad87ea3e63c4d73dcb3ca14f98cb` and
checks it against `sndlib_topohub/SHA256SUMS`, so the files are byte-identical to those used for the
paper.

| Source | What is used | Reference |
|---|---|---|
| TopoHub (MIT licence), <https://github.com/piotrjurkiewicz/topohub>, files `data/sndlib/<name>.json` | node coordinates, demand matrices, link lengths | P. Jurkiewicz, "TopoHub: A repository of reference Gabriel graph and real-world topologies for networking research," *SoftwareX* 24:101540, 2023, doi:10.1016/j.softx.2023.101540 |
| SNDlib, <https://sndlib.put.poznan.pl> (original data, parsed by TopoHub) | | S. Orlowski, R. Wessäly, M. Pióro, A. Tomaszewski, "SNDlib 1.0 — Survivable Network Design Library," *Networks* 55(3):276–286, 2010, doi:10.1002/net.20371 |

**How TopoHub derives the fields:**
- Node coordinates and demand values are copied verbatim from SNDlib.
- Link lengths are great-circle distances that TopoHub computes from the coordinates.

**Capacities:** SNDlib link capacities are not used. Our code dimensions capacities itself (paper Sec. II).
