//! grade3d.ribbons.Surface's query: the roads' one smooth surface at many points (#1100). The tables are Python's
//! (ribbons.Surface); the operations are the module doc's there, in one fixed order, each point from its own candidates
//! alone: the same bits on any number of threads.
use crate::{dm::Dm, par};

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::{exceptions::PyValueError, prelude::*};

/// Steps from the nearest chord to the foot on the spline (each squares what is left of centimetres).
const NEWTON: usize = 3;
/// The least a foot's slope is taken as: a point at a bend's centre has no one foot.
const LEAST: f64 = 0.05;
/// At most one thread per this many points (1 to 10 us each).
const POINTS_PER_THREAD: usize = 2048;

/// A span's cubics, per channel the highest power first: x, y, height, cross slope, the half widths on the left and the right,
/// the bands there.
type Span = [[f64; 4]; 8];

struct Chord {
    a: [f64; 2],
    b: [f64; 2],
    s: [f64; 2],
    reach: f64,
    piece: u32,
}

struct Piece {
    core: [f64; 2],
    ends: [f64; 2],
    reach: [f64; 2],
    open: [bool; 2],
    yields: bool,
    ribbon: i32,
    order: u32,
}

#[derive(Clone, Copy)]
struct At {
    z: f64,
    grad: [f64; 2],
    out: f64,
    share: f64,
    own: i32,
    count: i32,
}

const OFF: At = At { z: f64::NAN, grad: [f64::NAN; 2], out: f64::INFINITY, share: 0.0, own: -1, count: 0 };

/// One ribbon's surface at a point: its height, its weight, their gradients, m past its carriageway, how much of the ground there
/// is the road's (1 on its carriageway, 0 with slope 0 at its band's edge). ebb: what is left of its weight in another road's ground,
/// from 1 at its end to 0 where it reaches no further (its own joint there it holds).
#[derive(Clone, Copy)]
struct Part {
    z: f64,
    dz: [f64; 2],
    b: f64,
    db: [f64; 2],
    ebb: f64,
    debb: [f64; 2],
    past: f64,
    share: f64,
    ribbon: i32,
    yields: bool,
}

/// A thread's own lists: (order, piece, r2, station) of a point's pieces, and what each gives.
#[derive(Default)]
struct Scratch {
    near: Vec<(u32, u32, f64, f64)>,
    parts: Vec<Part>,
}

fn value(c: &[f64; 4], t: f64) -> f64 {
    ((c[0] * t + c[1]) * t + c[2]) * t + c[3]
}

fn slope(c: &[f64; 4], t: f64) -> f64 {
    (3.0 * c[0] * t + 2.0 * c[1]) * t + c[2]
}

fn bend(c: &[f64; 4], t: f64) -> f64 {
    6.0 * c[0] * t + 2.0 * c[1]
}

/// The surface of a set of ribbons, asked at points. Immutable: threads share it.
#[pyclass(frozen, module = "earthfast")]
pub struct RoadSurface {
    brk: Vec<f64>,
    coef: Vec<Span>,
    chords: Vec<Chord>,
    pieces: Vec<Piece>,
    cell: f64,
    level: f64,
    cells: Vec<((i64, i64), std::ops::Range<usize>)>,
    listed: Vec<u32>,
}

impl RoadSurface {
    fn cell_of(&self, x: f64, y: f64) -> (i64, i64) {
        ((x / self.cell).floor() as i64, (y / self.cell).floor() as i64)
    }

    fn grid(&mut self) {
        let mut all = Vec::new();
        for (i, c) in self.chords.iter().enumerate() {
            let lo = self.cell_of(c.a[0].min(c.b[0]) - c.reach, c.a[1].min(c.b[1]) - c.reach);
            let hi = self.cell_of(c.a[0].max(c.b[0]) + c.reach, c.a[1].max(c.b[1]) + c.reach);
            all.extend((lo.0..=hi.0).flat_map(|x| (lo.1..=hi.1).map(move |y| ((x, y), i as u32))));
        }
        all.sort_unstable();
        for (k, (cell, i)) in all.into_iter().enumerate() {
            self.listed.push(i);
            match self.cells.last_mut() {
                Some((c, r)) if *c == cell => r.end = k + 1,
                _ => self.cells.push((cell, k..k + 1)),
            }
        }
    }

    fn span(&self, s: f64) -> (&Span, f64) {
        let i = self.brk.partition_point(|&v| v <= s).saturating_sub(1);
        (&self.coef[i], s - self.brk[i])
    }

    /// The foot of (x, y) on piece p's spline, from the station s.
    fn foot(&self, p: &Piece, x: f64, y: f64, mut s: f64) -> f64 {
        for _ in 0..NEWTON {
            let (c, t) = self.span(s);
            let (ex, ey) = (x - value(&c[0], t), y - value(&c[1], t));
            let (dx, dy) = (slope(&c[0], t), slope(&c[1], t));
            let f = ex * dx + ey * dy;
            let d = dx.sq() + dy.sq() - ex * bend(&c[0], t) - ey * bend(&c[1], t);
            s = (s + f / d.max(LEAST)).max(p.ends[0]).min(p.ends[1]);
        }
        s
    }

    /// None past the piece's end by more than it reaches.
    fn part(&self, p: &Piece, x: f64, y: f64, s: f64) -> Option<Part> {
        let (c, t) = self.span(s);
        let v: [f64; 4] = std::array::from_fn(|k| value(&c[k], t));
        let d: [f64; 4] = std::array::from_fn(|k| slope(&c[k], t));
        let (ex, ey) = (x - v[0], y - v[1]);
        let speed = d[0].dhypot(d[1]).max(1e-9);
        let (tx, ty) = (d[0] / speed, d[1] / speed);
        let u = ey * tx - ex * ty;
        let turn = (speed.sq() - ex * bend(&c[0], t) - ey * bend(&c[1], t)).max(LEAST);
        let (ds, du) = ([d[0] / turn, d[1] / turn], [-ty, tx]);
        let climb = d[2] + d[3] * u;
        let over = if s < p.core[0] { s - p.core[0] } else { (s - p.core[1]).max(0.0) };
        let reach = p.reach[usize::from(over > 0.0)];
        if over.abs() > reach { return None; }
        let run = over / reach;
        let left = 1.0 - run * run;
        let ended = over != 0.0 && !p.open[usize::from(over > 0.0)];
        let side = usize::from(u < 0.0);
        let (wide, band, widens) = (value(&c[4 + side], t), value(&c[6 + side], t), slope(&c[6 + side], t));
        let r2 = band.sq();
        let rho = (u * u + over * over) / r2;
        let m = (1.0 - rho).max(0.0);
        let along = 2.0 * over - rho * 2.0 * band * widens;
        let side = u.abs() - wide;
        let past = if over == 0.0 {
            side
        } else if ended {
            side.max(0.0).dhypot(over)
        } else {
            u.dhypot(over) - wide
        };
        // (past a road's end its ground goes on round it, as wide as its carriageway: under the first metres of the deck it goes on into)
        let onward = ended && reach.is_infinite();
        let beyond = if onward { u.dhypot(over) - wide } else { past };
        let f = (beyond / (band - wide).max(1e-9)).clamp(0.0, 1.0);
        Some(Part {
            z: v[2] + v[3] * u,
            dz: std::array::from_fn(|k| climb * ds[k] + v[3] * du[k]),
            b: m * m,
            db: std::array::from_fn(|k| -2.0 * m * ((2.0 * u * du[k] + along * ds[k]) / r2)),
            ebb: left * left,
            debb: std::array::from_fn(|k| -4.0 * left * run / reach * ds[k]),
            past,
            share: 1.0 - f * f * (3.0 - 2.0 * f),
            ribbon: p.ribbon,
            yields: p.yields || onward,
        })
    }

    /// The surface at (x, y), as ribbon `of` has it (None: the one whose carriageway the point is deepest in, or nearest to;
    /// one that yields, or is past its road's end and not in the joint it holds there (a reach), only where no other is).
    fn at_point(&self, x: f64, y: f64, of: Option<i32>, w: &mut Scratch) -> At {
        let mut out = OFF;
        if !(x.is_finite() && y.is_finite()) { return out; }
        let Ok(k) = self.cells.binary_search_by_key(&self.cell_of(x, y), |c| c.0) else { return out };
        w.near.clear();
        for &i in &self.listed[self.cells[k].1.clone()] {
            let c = &self.chords[i as usize];
            let d = [c.b[0] - c.a[0], c.b[1] - c.a[1]];
            let (qx, qy) = (x - c.a[0], y - c.a[1]);
            let t = ((qx * d[0] + qy * d[1]) / (d[0] * d[0] + d[1] * d[1]).max(1e-12)).clamp(0.0, 1.0);
            let r2 = (qx - t * d[0]).sq() + (qy - t * d[1]).sq();
            if r2 > c.reach.sq() { continue; }
            let s = c.s[0] + t * (c.s[1] - c.s[0]);
            match w.near.iter_mut().find(|n| n.1 == c.piece) {
                Some(n) => if r2 < n.2 { (n.2, n.3) = (r2, s) },
                None => w.near.push((self.pieces[c.piece as usize].order, c.piece, r2, s)),
            }
        }
        w.near.sort_unstable_by_key(|n| n.0);
        w.parts.clear();
        let mut seen: Option<Part> = None;
        for &(_, p, _, s) in &w.near {
            let p = &self.pieces[p as usize];
            let Some(part) = self.part(p, x, y, self.foot(p, x, y, s)) else { continue };
            if part.b > 0.0 {
                let first = |v: Part| if part.yields == v.yields { part.past < v.past } else { v.yields };
                if of.is_none_or(|r| r == part.ribbon) && seen.is_none_or(first) { seen = Some(part); }
                w.parts.push(part);
            }
        }
        let Some(seen) = seen else { return out };
        out.own = seen.ribbon;
        // (what is left of the point for the ribbons after, and the sums, each with its gradient)
        let (mut left, mut dleft, mut num, mut dnum) = (1.0, [0.0; 2], 0.0, [0.0; 2]);
        for p in &w.parts {
            // (another level takes no part)
            let off = p.z - seen.z;
            let half = self.level / 2.0;
            let g = ((off.abs() - half) / half).clamp(0.0, 1.0);
            let near = 1.0 - g * g * (3.0 - 2.0 * g);
            let sign = if off > 0.0 { 1.0 } else if off < 0.0 { -1.0 } else { 0.0 };
            let fall = -6.0 * g * (1.0 - g) * sign / half;
            let (b, db) = if p.ribbon == seen.ribbon { (p.b, p.db) }
                else { (p.b * p.ebb, std::array::from_fn(|k| p.db[k] * p.ebb + p.b * p.debb[k])) };
            let w = b * near;
            if w <= 0.0 { continue; }
            out.count += 1;
            out.out = out.out.min(p.past);
            out.share = out.share.max(p.share * near);
            let share = left * w;
            for k in 0..2 {
                let dw = db[k] * near + b * (fall * (p.dz[k] - seen.dz[k]));
                dnum[k] += (dleft[k] * w + left * dw) * p.z + share * p.dz[k];
                dleft[k] = dleft[k] * (1.0 - w) - left * dw;
            }
            num += share * p.z;
            left *= 1.0 - w;
        }
        let den = 1.0 - left;
        // (on a band's very edge there is no height left to give: no road reaches there, #1115)
        if den <= 1e-12 { return OFF; }
        out.z = num / den;
        out.grad = std::array::from_fn(|k| (dnum[k] + out.z * dleft[k]) / den);
        out
    }
}

type Answer<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>,
                    Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<i32>>);

#[pymethods]
impl RoadSurface {
    /// brk (m,), coef (m, 8, 4): the spans of all lines on one axis of stations; seg (k, 7), seg_piece (k,): the chords (a, b,
    /// their stations, m their points are within) and their pieces; piece (p, 6), piece_open, piece_rib, piece_order (p,): core
    /// and leg from and to and m it reaches past either end, which ends are corners (bits 1, 2) and whether it yields (4), ribbon,
    /// place in the blend. cell: the grid's side; level: m
    /// apart from which two ribbons are two surfaces. ValueError where the tables don't fit each other.
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(brk: PyReadonlyArray1<f64>, coef: PyReadonlyArray3<f64>, seg: PyReadonlyArray2<f64>, seg_piece: PyReadonlyArray1<i32>,
           piece: PyReadonlyArray2<f64>, piece_open: PyReadonlyArray1<u8>, piece_rib: PyReadonlyArray1<i32>,
           piece_order: PyReadonlyArray1<i32>, cell: f64, level: f64) -> PyResult<Self> {
        let (brk, coef, seg, of) = (brk.as_array(), coef.as_array(), seg.as_array(), seg_piece.as_array());
        let (piece, open, rib, order) = (piece.as_array(), piece_open.as_array(), piece_rib.as_array(), piece_order.as_array());
        let n = piece.nrows();
        let fit = coef.dim() == (brk.len(), 8, 4) && seg.dim() == (of.len(), 7) && piece.ncols() == 6
            && [open.len(), rib.len(), order.len()] == [n; 3] && !brk.is_empty() && cell > 0.0 && level > 0.0
            && of.iter().all(|&p| p >= 0 && (p as usize) < n) && seg.iter().all(|v| v.is_finite());
        if !fit { return Err(PyValueError::new_err("RoadSurface: the tables don't fit each other")); }
        let mut me = RoadSurface {
            brk: brk.to_vec(),
            coef: coef.outer_iter().map(|c| std::array::from_fn(|i| std::array::from_fn(|j| c[[i, j]]))).collect(),
            chords: seg.outer_iter().zip(of).map(|(r, &p)| Chord {
                a: [r[0], r[1]], b: [r[2], r[3]], s: [r[4], r[5]], reach: r[6], piece: p as u32 }).collect(),
            pieces: (0..n).map(|i| Piece {
                core: [piece[[i, 0]], piece[[i, 1]]], ends: [piece[[i, 2]], piece[[i, 3]]],
                reach: [piece[[i, 4]], piece[[i, 5]]], yields: open[i] & 4 > 0,
                open: [open[i] & 1 > 0, open[i] & 2 > 0], ribbon: rib[i], order: order[i] as u32 }).collect(),
            cell, level, cells: Vec::new(), listed: Vec::new(),
        };
        me.grid();
        Ok(me)
    }

    /// (z, its slope along x, along y, m past the nearest carriageway's edge, the roads' share of the ground, the ribbon the point is
    /// on, how many took part) (n,) each at the points: NaN, inf, 0, -1 and 0 where no band reaches. of: the ribbon to see it from, one a point or one for all.
    #[pyo3(signature = (px, py_, of=None))]
    fn at<'py>(&self, py: Python<'py>, px: PyReadonlyArray1<f64>, py_: PyReadonlyArray1<f64>,
               of: Option<PyReadonlyArray1<i32>>) -> PyResult<Answer<'py>> {
        let (x, y) = (px.as_array(), py_.as_array());
        let of = of.as_ref().map(|v| v.as_array());
        let n = x.len();
        if y.len() != n || of.is_some_and(|v| v.len() != n && v.len() != 1) {
            return Err(PyValueError::new_err("RoadSurface.at: px, py and of differ in length"));
        }
        let got = py.detach(|| {
            let mut got = vec![OFF; n];
            let parts: Vec<_> = got.chunks_mut(par::PART / 4).enumerate().collect();
            par::run_parts(parts, par::threads_for(n, POINTS_PER_THREAD), |(k, part)| {
                let mut w = Scratch::default();
                for (j, o) in part.iter_mut().enumerate() {
                    let i = k * (par::PART / 4) + j;
                    *o = self.at_point(x[i], y[i], of.map(|v| v[if v.len() == 1 { 0 } else { i }]), &mut w);
                }
            });
            got
        });
        let f = |g: fn(&At) -> f64| got.iter().map(g).collect::<Vec<_>>().into_pyarray(py);
        let i = |g: fn(&At) -> i32| got.iter().map(g).collect::<Vec<_>>().into_pyarray(py);
        Ok((f(|a| a.z), f(|a| a.grad[0]), f(|a| a.grad[1]), f(|a| a.out), f(|a| a.share), i(|a| a.own), i(|a| a.count)))
    }
}
