from fractions import Fraction

from src.certificates.lp_witness import encode, make_lp_witnesses
from src.certificates.rational import box_at, forward_bounds, rational
from src.certificates.schema import digest


def test_lossless_and_quantised_dyadic_weights():
    x = 0.10000000149011612
    assert rational(x) == Fraction(13421773, 134217728)
    assert rational(x, 4) == Fraction(1, 8)
    assert rational(1 / 32, 4) == 0
    assert digest([rational(x)]) != digest([rational(x, 4)])


def test_lp_residual_certificate_reconstructs_the_bound():
    f = Fraction
    net = [[([f(1)], f(-1, 2))], [([f(0)], f(1)), ([f(3, 5)], f(0))]]
    box = box_at([f(1, 2)], f(1, 5))
    trace = forward_bounds(net, box)
    rows, bounds, outputs = encode(net, box, trace)
    cert = make_lp_witnesses(net, box, trace, 0)[1]
    assert cert["upper_bound"] >= f(-22, 25)
    assert cert["upper_bound"] < f(-87, 100)
    assert len(cert["multipliers"]) == len(rows)
    assert outputs == [3, 4]
    assert bounds[1] == (f(-1, 5), f(1, 5))


def test_json_round_trip_preserves_exact_values(tmp_path):
    from src.certificates.schema import read_json, save_json

    data = {"weights": [Fraction(1, 255), Fraction(-5, 2**130), Fraction(0)]}
    path = tmp_path / "exact.json"
    save_json(path, data)
    assert read_json(path) == data
