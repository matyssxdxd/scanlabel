import numpy as np

import synth
from helpers import perm, set_flags
from scanlabel.algo import noise
from scanlabel.cache import ingest, layout

OFF = np.array([474980.0, 313667.0, 8.0])


def test_specks_and_floating_blob(tmp_path, rooms):
    P, L = rooms
    rng = np.random.default_rng(3)
    lo, hi = P.min(0), P.max(0)
    # isolated specks in mid-air, well away from every surface and from each other
    specks = rng.uniform(lo + 0.6, hi - 0.6, size=(4000, 3))
    specks = specks[np.abs(specks[:, 2] - (lo[2] + hi[2]) / 2) < 0.4][:60]
    # a small floating blob (debris / ghost fragment) of 80 points in a 6 cm ball
    c = (lo + hi) / 2 + np.array([0.3, 0.2, 0.5])
    blob = c + rng.normal(0, 0.02, size=(80, 3))
    Q = np.vstack([P, specks, blob])
    lab = np.concatenate([L, np.full(len(specks), 20), np.full(len(blob), 21)]).astype(np.uint8)
    f = synth.write_las(tmp_path / "noisy.las", Q + OFF, lab)
    sid, meta = ingest.build(str(f))
    d = layout.scene_dir(sid)
    n = meta["points"]
    src = perm(d, meta)
    # delete a few room points: they must get code 0 and be ignored
    set_flags(d, meta, np.arange(0, n, 997), layout.DELETED)

    res = noise.run(d, 0.05)
    dens = np.fromfile(d / "noise_density.bin", np.uint8)
    clus = np.fromfile(d / "noise_cluster.bin", np.uint8)
    assert len(dens) == n and len(clus) == n
    flags = np.fromfile(d / "flags.bin", np.uint8)
    deleted = (flags & layout.DELETED) > 0
    assert np.all(dens[deleted] == 0) and np.all(clus[deleted] == 0)

    is_speck = (src >= len(P)) & (src < len(P) + len(specks))
    is_blob = src >= len(P) + len(specks)
    room = (src < len(P)) & ~deleted
    count = lambda code, s: 2 ** (code / s)
    # specks: almost alone in their 15 cm neighbourhood; room surfaces: far denser
    assert np.median(count(dens[is_speck], res["density_scale"]) - 1) <= 2
    # synthetic surfaces are sampled every 4 cm: ~14 points per 15 cm block
    assert np.percentile(count(dens[room], res["density_scale"]) - 1, 5) > 8
    # the blob is its own small component; room points belong to a huge one
    sizes_blob = count(clus[is_blob], res["cluster_scale"])
    assert np.all((sizes_blob > 60) & (sizes_blob < 110))
    assert np.percentile(count(clus[room], res["cluster_scale"]), 5) > 10_000
    # histograms cover exactly the alive points
    assert sum(res["hist_density"]) == int((~deleted).sum()) == sum(res["hist_cluster"])
