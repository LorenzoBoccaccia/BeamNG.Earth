//! grade3d.solve's main pass: a sparse convex quadratic program, min 0.5 x'Px + q'x over A x + s = b, the first `equal`
//! rows equalities (s = 0) and the rest inequalities (s >= 0), by Clarabel's interior point (#1099).
use clarabel::algebra::CscMatrix;
use clarabel::solver::{DefaultSettings, DefaultSolver, IPSolver, NonnegativeConeT, ZeroConeT};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// (status, x, z, iterations). z: a multiplier per row; of a "PrimalInfeasible" end its certificate (Farkas').
type Answer = (String, Vec<f64>, Vec<f64>, u32);

pub fn solve(p: &CscMatrix<f64>, q: &[f64], a: &CscMatrix<f64>, b: &[f64], equal: usize) -> Result<Answer, String> {
    if p.n != q.len() || p.m != q.len() || a.n != q.len() || a.m != b.len() || equal > b.len() {
        return Err("quadratic program: P, q, A and b do not fit each other".into());
    }
    for (name, m) in [("P", p), ("A", a)] {
        m.check_format().map_err(|e| format!("quadratic program: {name}: {e}"))?;
    }
    if (0..p.n).any(|j| p.rowval[p.colptr[j]..p.colptr[j + 1]].iter().any(|&i| i > j)) {
        return Err("quadratic program: P is given by its upper triangle".into());
    }
    if p.nzval.iter().chain(&a.nzval).chain(q).chain(b).any(|v| !v.is_finite()) {
        return Err("quadratic program: a value is not finite".into());
    }
    let settings = DefaultSettings {
        verbose: false,
        max_threads: 1, // (one answer to the last bit whatever the machine; the pieces are solved side by side instead)
        direct_solve_method: "qdldl".into(),
        // (the rows are in m and g already; its own rescaling of them stopped it short of an answer on the largest
        // programs, Vienna's Suedtiroler Platz and Boston's Bowker, and took 2 to 3 times as long, #1099)
        equilibrate_enable: false,
        ..Default::default()
    };
    let cones = [ZeroConeT(equal), NonnegativeConeT(b.len() - equal)];
    let mut solver = DefaultSolver::new(p, q, a, b, &cones, settings).map_err(|e| e.to_string())?;
    solver.solve();
    let got = &solver.solution;
    Ok((format!("{:?}", got.status), got.x.clone(), got.z.clone(), got.iterations))
}

fn csc(m: usize, n: usize, ptr: &[i64], row: &[i64], val: &[f64]) -> PyResult<CscMatrix<f64>> {
    let own = |v: &[i64]| -> PyResult<Vec<usize>> {
        v.iter()
            .map(|&i| usize::try_from(i).map_err(|_| PyValueError::new_err("quadratic program: a negative index")))
            .collect()
    };
    if ptr.len() != n + 1 || row.len() != val.len() {
        return Err(PyValueError::new_err("quadratic program: a matrix's arrays do not fit each other"));
    }
    Ok(CscMatrix { m, n, colptr: own(ptr)?, rowval: own(row)?, nzval: val.to_vec() })
}

/// solve() on scipy's csc arrays: P's upper triangle (p_ptr, p_row, p_val), A's (a_ptr, a_row, a_val), indices sorted.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn quadratic_program<'py>(
    py: Python<'py>,
    p_ptr: PyReadonlyArray1<'py, i64>,
    p_row: PyReadonlyArray1<'py, i64>,
    p_val: PyReadonlyArray1<'py, f64>,
    q: PyReadonlyArray1<'py, f64>,
    a_ptr: PyReadonlyArray1<'py, i64>,
    a_row: PyReadonlyArray1<'py, i64>,
    a_val: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    equal: usize,
) -> PyResult<(String, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, u32)> {
    let (q, b) = (q.as_slice()?.to_vec(), b.as_slice()?.to_vec());
    let p = csc(q.len(), q.len(), p_ptr.as_slice()?, p_row.as_slice()?, p_val.as_slice()?)?;
    let a = csc(b.len(), q.len(), a_ptr.as_slice()?, a_row.as_slice()?, a_val.as_slice()?)?;
    let (status, x, z, n) = py.detach(|| solve(&p, &q, &a, &b, equal)).map_err(PyValueError::new_err)?;
    Ok((status, x.into_pyarray(py), z.into_pyarray(py), n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bound_and_a_sum_hold_the_least_squares() {
        // min (x0 - 3)^2 + (x1 - 1)^2 with x0 + x1 = 2 and x0 <= 1.2
        let p = CscMatrix::new(2, 2, vec![0, 1, 2], vec![0, 1], vec![2., 2.]);
        let a = CscMatrix::new(2, 2, vec![0, 2, 3], vec![0, 1, 0], vec![1., 1., 1.]);
        let (status, x, _z, _n) = solve(&p, &[-6., -2.], &a, &[2., 1.2], 1).unwrap();
        assert_eq!(status, "Solved");
        assert!((x[0] - 1.2).abs() < 1e-6 && (x[1] - 0.8).abs() < 1e-6, "{x:?}");
    }

    #[test]
    fn a_contradiction_and_bad_shapes_are_said() {
        let p = CscMatrix::new(1, 1, vec![0, 1], vec![0], vec![1.]);
        let a = CscMatrix::new(2, 1, vec![0, 2], vec![0, 1], vec![1., -1.]); // x <= 0 and x >= 1
        assert_eq!(solve(&p, &[0.], &a, &[0., -1.], 0).unwrap().0, "PrimalInfeasible");
        assert!(solve(&p, &[0.], &a, &[0.], 0).is_err());
    }
}
