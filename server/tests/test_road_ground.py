"""grading.road_ground (#154, #1100): under a road the ground is that road's solved surface (grade3d.ribbons.ground), whatever the
grading round it did there: on synthetic plans, each a road solved as its plan has it (surface_of)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import grading  # noqa: E402
from grade3d import outputs, ribbons  # noqa: E402


def surface_of(plans):
    """The ground's Surface of the plans, each a road of its own solved with its plan's line, heights and bank: a sample every 4 m
    and at its points."""
    strips, named = [], []
    for k, p in enumerate(plans):
        xy, z = np.asarray(p.xy, np.float64)[:, :2], np.asarray(p.z, np.float64)
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        at = np.unique(np.r_[s, np.linspace(0.0, s[-1], int(s[-1] // 4.0) + 2)])
        at = at[np.r_[True, np.diff(at) > 1e-3]]
        grade = np.gradient(z, s) if len(s) > 2 else np.full(2, (z[-1] - z[0]) / s[-1])
        bank = np.zeros(len(s)) if p.bank is None else np.asarray(p.bank, np.float64)
        cols = [np.interp(at, s, v) for v in (xy[:, 0], xy[:, 1], s, z, grade, bank)]
        strips.append(outputs.Strip(np.c_[tuple(cols) + (np.full(len(at), p.road_half),)], [(f"r{k}", "set", 0)],
                                    (50.0, float(p.road_half), float(s[-1]))))
        named.append((f"r{k}", p))
    return ribbons.ground(strips, named)


def ground_at(plans, pts, lift=0.0, decks=None):
    """(surface, share) at the points, the plans' heights taken as the driven surface's. decks: [(line (k, 3), slab half width)]."""
    pts = np.asarray(pts, np.float64)
    return grading.road_ground(pts[:, 0], pts[:, 1], surface_of(plans), grading.ROAD_LIFT + lift,
                               None if decks is None else grading.DeckPack(decks))


def _plan(y, z0, z1, road_half=3.5, bank=None, **flags):
    x = np.linspace(0.0, 100.0, 21)
    p = grading.Plan(np.c_[x, np.full_like(x, y)], np.linspace(z0, z1, len(x)), road_half + 1.5, road_half=road_half)
    if bank is not None:
        p.bank = np.full(len(x), bank)
    for k, v in flags.items():
        setattr(p, k, v)
    return p


def _deck(x0, x1, z0, z1, y=0.0, half=4.35):
    x = np.linspace(x0, x1, 24)
    return np.c_[x, np.full_like(x, y), np.linspace(z0, z1, len(x))], half


def test_the_carriageway_is_the_solved_line_its_shoulder_fades_and_its_core_ends_round():
    z, share = ground_at([_plan(0.0, 10.0, 20.0)], [(50, 0), (50, 3.4), (50, -3.4), (50, 4.25), (50, 5.1), (0, 0), (-3, 0), (-5.1, 0),
                                                    (103, 0), (-4.25, 0)], lift=0.04)
    assert np.allclose(z[:3], 15.04) and np.allclose(share[:3], 1.0)
    assert np.isclose(z[3], 15.04) and np.isclose(share[3], 0.5)        # (half way over its 1.5 m shoulder)
    assert share[4] == 0.0
    # (past its end, round as the grading's core, its line straight on: the first metres under the deck it goes on into, #1115)
    assert np.allclose(share[5:7], 1.0) and share[7] == 0.0 and np.isclose(share[8], 1.0) and np.isclose(share[9], 0.5)
    assert np.isclose(z[6], 9.74) and np.isclose(z[8], 20.34)


def test_the_ground_has_a_height_wherever_a_road_has_a_share_of_it():
    # (a point a whole number of metres past a road's end lay on its band's edge to 1e-6 m: a share of 1e-13 of no height, Silistra, #1115)
    inside = np.r_[0.0, 10.0 ** -np.arange(3.0, 16.0)]
    edge = np.r_[5.0 - inside, 5.0 + inside]
    for pts in (np.c_[100.0 + edge, 0.0 * edge], np.c_[0.0 * edge + 50.0, edge]):
        z, share = ground_at([_plan(0.0, 10.0, 20.0)], pts)
        assert (share > 0.0).any() and np.isfinite(z[share > 0.0]).all()


def test_a_banked_road_tilts_across_its_carriageway_toward_its_left():
    z, _share = ground_at([_plan(0.0, 10.0, 10.0, bank=0.05)], [(50, 2.0), (50, -2.0)])
    assert np.allclose(z, [10.1, 9.9])


def test_overlapping_carriageways_at_one_level_go_from_one_surface_to_the_other_with_no_ledge():
    # (two roads 4 m apart, 3.5 m half carriageways, 0.4 m apart in height where their lanes overlap)
    y = np.linspace(-3.0, 7.0, 101)
    z, share = ground_at([_plan(0.0, 10.0, 10.0), _plan(4.0, 10.4, 10.4)], np.c_[np.full_like(y, 50.0), y])
    assert np.allclose(share, 1.0)
    # (the first in the roads' order keeps its own line exactly; the other is drawn to it by what is left of its band there)
    assert np.isclose(z[np.argmin(abs(y))], 10.0, atol=1e-6)
    assert np.isclose(z[np.argmin(abs(y - 4.0))], 10.4, atol=0.06)
    assert np.allclose(z[y <= -1.0], 10.0) and np.allclose(z[y >= 5.0], 10.4)
    assert z.min() > 10.0 - 1e-9 and z.max() < 10.4 + 1e-9 and np.abs(np.diff(z)).max() < 0.02      # (between the two; 20 % at the most across)


def test_the_road_crossing_a_tunnel_s_cover_keeps_its_ground_past_the_trench_s_end():
    # (a trunk's open trench floor goes on into a covered section; a road crosses the cover 5.8 m higher, its carriageway's edge
    # reaching to 9 m past the trench's end: a 5.3 m step on the solved line of Porte Maillot's bb5e4cb6, #546)
    trench = grading.Plan(np.c_[np.linspace(0.0, 60.0, 13), np.zeros(13)], np.full(13, 32.0), 11.6, road_half=8.6)
    trench.cut = np.tile([10.0, np.nan, np.nan, 10.0, np.nan, np.nan], (12, 1))     # (its cutting's walls, 10 m off)
    over = grading.Plan(np.c_[np.full(21, -18.0), np.linspace(-50.0, 50.0, 21)], np.full(21, 37.8), 13.9, road_half=10.9)
    x = np.linspace(-14.0, -9.0, 21)
    z, share = ground_at([trench, over], np.c_[x, np.zeros_like(x)])
    assert np.allclose(share, 1.0) and np.allclose(z, 37.8, atol=0.01), z


def test_a_road_s_carriageway_is_its_own_whatever_a_neighbour_s_core_reaches_over_it():
    # (#317, Porte Maillot: the Peripherique's ground carriageway, 6.55 m half, and a trunk 1.66 m higher, 13.1 m off, its 11.6 m
    # core reaching 6 m over the other's)
    x = np.linspace(0.0, 100.0, 21)
    trunk = grading.Plan(np.c_[x, np.full_like(x, 13.1)], np.full_like(x, 33.91), 11.6, road_half=5.0)
    y = np.linspace(-6.5, 13.1, 197)
    z, share = ground_at([_plan(0.0, 32.25, 32.25, road_half=6.55), trunk], np.c_[np.full_like(y, 50.0), y])
    own, other = np.abs(y) <= 6.55, np.abs(y - 13.1) <= 5.0
    assert np.allclose(z[own], 32.25, atol=1e-9) and np.allclose(share[own], 1.0)
    assert np.allclose(z[other], 33.91, atol=1e-9)


def test_a_road_s_carriageway_is_its_own_whatever_another_level_s_cutting_line_reaches_over_it():
    # (#775, DC's Capitol Crossing: a tertiary 6.7 m over a motorway beside it, 8 m between their lines, its cutting's line 14 m off
    # on the motorway's side: a 6.7 m ramp across the motorway's lanes)
    motorway = _plan(0.0, 5.4, 5.4, road_half=7.0)
    tertiary = grading.Plan(np.c_[np.linspace(0.0, 100.0, 21), np.full(21, 8.0)], np.full(21, 12.17), 6.15, road_half=2.0)
    tertiary.cut = np.tile([np.nan, np.nan, np.nan, 14.15, np.nan, np.nan], (20, 1))    # (its right: the motorway's side)
    y = np.linspace(-6.9, 5.9, 65)
    z, share = ground_at([motorway, tertiary], np.c_[np.full_like(y, 50.0), y])
    assert np.allclose(z, 5.4, atol=1e-9) and np.allclose(share, 1.0)
    z, _share = ground_at([motorway, tertiary], [(50.0, 8.0), (50.0, 9.9)])     # (and the tertiary keeps its own lanes)
    assert np.allclose(z, 12.17, atol=1e-9)


def test_under_the_deck_it_goes_on_into_a_road_has_no_carriageway():
    # (#321, the A61: a motorway's plan stops at its deck's abutment and the deck goes on over a road 6 m lower)
    x = np.linspace(-50.0, 50.0, 21)
    under = grading.Plan(np.c_[np.full_like(x, 105.0), x], np.full_like(x, 4.0), 8.0, road_half=2.0)
    z, _share = ground_at([_plan(0.0, 10.0, 10.0), under], [(99.0, 0.0), (103.5, 0.0)], decks=[_deck(100.0, 123.0, 10.0, 10.0)])
    assert np.isclose(z[0], 10.0) and np.isclose(z[1], 4.0)


def test_where_two_levels_overlap_the_point_is_the_road_s_whose_carriageway_it_lies_deepest_in():
    # (A20: a small road 9.4 m under the motorway where the map's bridge ends short of it: the motorway keeps its own)
    z, _share = ground_at([_plan(0.0, 34.0, 34.0, road_half=7.0), _plan(1.0, 24.6, 24.6, road_half=1.75)], [(50, 0), (50, 1)])
    assert np.allclose(z, 34.0)
    # (two roads 6 m apart at two levels, their lanes overlapping by 1 m: split at its middle, 3 m from each)
    z, share = ground_at([_plan(0.0, 34.0, 34.0), _plan(6.0, 24.0, 24.0)], [(50, 2.9), (50, 3.1)])
    assert np.allclose(z, [34.0, 24.0]) and np.allclose(share, 1.0)


def test_a_trench_s_floor_holds_its_surface_where_a_ramp_forks_from_it():
    # (#229, Paris's Voie AX at the Porte Maillot: its trench's floor level into its portal, a ramp forking from it and dropping
    # beside it, their carriageways overlapping 3 m apart: the floor was the ramp's ground, 10 cm under it at the portal)
    trench = _plan(0.0, 10.0, 10.0, road_half=7.0, tunnel_section=True)
    ramp = _plan(3.0, 10.0, 9.6, road_half=7.0, open_tunnel=True)
    y = np.linspace(-6.0, 9.0, 61)
    z, share = ground_at([trench, ramp], np.c_[np.full_like(y, 100.0), y])
    assert np.allclose(share, 1.0)
    assert np.allclose(z[y <= -5.5], 10.0) and np.isclose(z[np.argmin(abs(y))], 10.0, atol=1e-6)    # (its floor, and on its line)
    assert z.min() > 9.6 - 1e-9 and z.max() < 10.0 + 1e-9 and np.abs(np.diff(z)).max() < 0.02   # (between the two, no ledge)
    assert z[y <= 0.0].min() > 9.97                 # (the ramp's band draws the floor beside its line by 3 cm at most)


def test_a_tunnel_s_floor_gives_way_to_a_street_on_its_cover_however_deep_in_its_core():
    # (#229: the trench's floor 6 m under a street beside it on its cover: a 7 to 14 m step at the Porte Maillot)
    trench = _plan(0.0, 4.0, 4.0, road_half=9.0, tunnel_section=True)
    street = _plan(7.0, 10.0, 10.0, road_half=3.0)
    z, share = ground_at([trench, street], [(50, 5.0), (50, 7.0), (50, -5.0)])
    assert np.allclose(z[:2], 10.0) and np.allclose(share[:2], 1.0)     # (the street's, over the trench's core)
    assert np.isclose(z[2], 4.0)                    # (the floor where no other road is)


def test_an_open_tunnel_s_floor_gives_way_to_a_road_at_another_level():
    # (Porte Maillot's f222a, Voie BF/17: a primary crossing the Peripherique's open section 2.65 m above its floor, which took the
    # road's outer lane: a 2.665 m pit)
    x = np.linspace(0.0, 100.0, 21)
    for flag in ("open_tunnel", "tunnel_section"):
        tun = grading.Plan(np.c_[x, np.zeros_like(x)], np.full(len(x), 32.45), 11.0, road_half=9.0)
        setattr(tun, flag, True)
        road = grading.Plan(np.c_[np.full_like(x, 50.0), x], np.full(len(x), 35.1), 9.6, road_half=7.6)
        z, share = ground_at([tun, road], [(56.6, 10.0), (56.6, 20.0), (75.0, 2.0)])
        assert np.allclose(z[:2], 35.1) and np.allclose(share[:2], 1.0)
        assert np.isclose(z[2], 32.45) and np.isclose(share[2], 1.0)


def test_a_trench_s_floor_holds_beside_its_line_not_past_the_joint_at_its_ends():
    # (#229, Casagranda: the floor's last height, round past its end, stood the ground 0.6 m over the deck its road comes off)
    _z, share = ground_at([_plan(0.0, 5.0, 5.0, tunnel_section=True)], [(-1.6, 0.0), (50.0, 0.0), (101.6, 0.0)])
    assert share.tolist() == [0.0, 1.0, 0.0]
    bent = grading.Plan(np.array([[-9.3, -30.8], [-8.8, -27.0], [-8.3, -23.3], [-7.7, -21.8]]),
                        np.array([81.37, 81.03, 80.68, 80.54]), 8.0, road_half=8.0)
    bent.tunnel_section = True
    _z, share = ground_at([bent], [(-6.0, -17.5), (-8.6, -25.0)])
    assert share[0] == 0.0 and share[1] == 1.0


def test_past_its_end_a_road_s_ground_stays_under_the_deck_it_goes_on_into():
    # (#235, Mount Fuji's Subaru Line at 35.39279 N 138.72339 E: an 8 m deck falling at 10 % from the road it comes off)
    road, pts = _plan(0.0, 10.0, 10.0), [(98.0, 0.0), (100.0, 3.0), (101.0, 0.0), (101.2, 2.0), (100.5, -3.0)]
    z, share = ground_at([road], pts)
    assert np.allclose(z, 10.0) and (share > 0).all()           # (with no deck: its last height goes on)
    z2, share2 = ground_at([road], pts, decks=[_deck(100.0, 123.0, 10.0, 7.7)])
    assert np.array_equal(share2, share)
    assert np.allclose(z2, [10.0, 10.0, 9.9, 9.88, 9.95])       # (up to its end its solved surface; past it the deck's top)


def test_past_its_end_a_road_s_ground_is_under_the_deck_it_goes_on_into_not_any_deck_over_the_point():
    # (Boston's Bowker Overpass: a ramp's deck climbs from its road's end, a wide deck beside it lies lower, its band over the ramp's
    # end too. Prague: two decks forking from one point end 6 m apart, 0.6 m apart in height)
    road, own = _plan(0.0, 10.0, 10.0), _deck(100.0, 123.0, 10.0, 12.3)
    wide = _deck(60.0, 140.0, 9.0, 9.0, y=10.0, half=18.0)       # (its band reaches over the road's end, 1 m lower)
    for decks in ([own, wide], [wide]):
        z, share = ground_at([road], [(101.0, 0.0), (101.0, 2.0)], decks=decks)
        assert (share > 0).all() and np.allclose(z, 10.0)
    fork = (np.c_[np.linspace(100.0, 123.0, 24), np.linspace(0.0, 6.0, 24), np.linspace(10.0, 8.0, 24)], 4.35)
    z, _share = ground_at([road], [(101.0, 0.0)], decks=[own, fork])  # (two decks from its end: under the lower of the two)
    assert 9.9 < z[0] < 9.95


def test_past_its_end_a_road_does_not_run_on_over_the_road_under_its_deck():
    # (#1052: Porte Maillot's primary ea7bf85b goes on into its deck over a road in a cutting: a wall of 7.6 m across its lanes)
    x, y = np.linspace(80.0, 100.0, 21), np.linspace(-40.0, 40.0, 81)
    road = grading.Plan(np.c_[x, 0.0 * x], 0.0 * x + 10.0, 5.0, road_half=3.5)
    under = grading.Plan(np.c_[0.0 * y + 104.0, y], 0.0 * y + 2.0, 5.0, road_half=3.5)
    for plans in ([road, under], [under, road]):
        z, _share = ground_at(plans, [(98.0, 0.0), (101.5, 0.0), (102.0, 1.0), (104.0, 0.0)], decks=[_deck(100.0, 123.0, 10.0, 10.0)])
        assert np.allclose(z, [10.0, 2.0, 2.0, 2.0])


def test_a_road_s_end_line_is_its_own_whichever_side_of_it_a_point_s_round_off_falls():
    # (a side road meeting a deck's end square to it (#967's site in Italy): along its end line the deck's line runs back from the
    # node, falling at 10 %)
    deck = (np.c_[np.full(31, 100.0), np.linspace(-30.0, 0.0, 31), np.linspace(7.0, 10.0, 31)], 4.35)
    z, _share = ground_at([_plan(0.0, 10.0, 10.0)], [(100.0 - 1e-7, -2.5), (100.0, -2.5), (100.0 + 1e-7, -2.5), (100.5, -2.5)], decks=[deck])
    assert np.allclose(z, [10.0, 10.0, 10.0, 9.75])


def test_a_road_s_end_stays_beside_the_deck_and_under_a_deck_that_climbs_from_it():
    wide = _plan(0.0, 10.0, 10.0, road_half=8.0)
    band = 4.35 + grading.DECK_UNDER_PAST_M
    z, _share = ground_at([wide], [(101.0, band + 0.2), (101.0, band - 0.2)], decks=[_deck(100.0, 123.0, 10.0, 7.7)])
    assert np.allclose(z, [10.0, 9.9])              # (beside the deck: the abutment's ground; under its slab and the square past it)
    z, _share = ground_at([_plan(0.0, 10.0, 10.0)], [(101.0, 0.0), (101.0, 2.0)], decks=[_deck(100.0, 123.0, 10.0, 12.3)])
    assert np.allclose(z, 10.0)                     # (a deck climbing away: the ground is under it already)


def test_beside_its_line_a_road_keeps_its_solved_surface_whatever_deck_is_over_the_point():
    z, share = ground_at([_plan(0.0, 10.0, 10.0)], [(60.0, 1.0), (70.0, -2.0)], decks=[_deck(50.0, 80.0, 9.0, 9.0, y=3.0)])
    assert np.allclose(z, 10.0) and np.allclose(share, 1.0)
