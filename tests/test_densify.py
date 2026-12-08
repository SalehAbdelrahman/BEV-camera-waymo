import torch

from wlr.densify import fill_holes


def _plane(H=60, W=80):
    """Depth of a slanted plane: inverse depth linear in pixel coordinates."""
    v, u = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
    return 1.0 / (0.05 + 0.002 * u + 0.003 * v)


def test_holes_on_a_plane_are_filled_exactly():
    truth = _plane()
    d = truth.clone()
    d[20:30, 30:42] = 0                                     # a 10 x 12 hole
    out = fill_holes(d, max_gap=16, same_surface=0.1)
    assert (out[20:30, 30:42] > 0).all()
    assert torch.allclose(out, truth, rtol=1e-4)


def test_no_bridging_across_depth_edges_or_into_open_borders():
    d = _plane()
    d[:, 40:] *= 2.0                                        # a depth edge at column 40 (2x farther)
    d[:, 38:42] = 0                                         # hole straddling the edge
    d[:10] = 0                                              # top rows: open to the border (sky)
    out = fill_holes(d, max_gap=16, same_surface=0.1)
    assert (out[15:, 38:42] == 0).all()                     # edge not bridged
    assert (out[:10] == 0).all()                            # nothing extrapolated upwards
    assert (fill_holes(d, max_gap=2, same_surface=0.1)[15:, 38:42] == 0).all()
