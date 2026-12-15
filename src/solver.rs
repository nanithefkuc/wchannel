//! Compiled Markov chains, iterative Tarjan closed-class discovery, and
//! row-scaled LU stationary / transient-absorption linear solvers.

use core::num::NonZeroU64;

use crate::error::{ConfigError, NumericFailure, SolveKind};
use crate::rng::SimRng;
use crate::sampler::ExactProb;

/// Validated, normalized Markov transition table shared across graph analysis and sampling.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CompiledChain {
    support: Vec<Vec<(usize, f64)>>,
}

impl CompiledChain {
    pub(crate) fn compile(
        transitions: &[Vec<f64>],
        expected_states: usize,
    ) -> Result<Self, ConfigError> {
        if expected_states == 0 {
            return Err(ConfigError::EmptyChain);
        }
        if transitions.len() != expected_states {
            return Err(ConfigError::MatrixShape {
                row: None,
                expected: expected_states,
                actual: transitions.len(),
            });
        }

        let mut support = Vec::with_capacity(expected_states);
        for (row_idx, row) in transitions.iter().enumerate() {
            if row.len() != expected_states {
                return Err(ConfigError::MatrixShape {
                    row: Some(row_idx),
                    expected: expected_states,
                    actual: row.len(),
                });
            }
            // Neumaier compensated sum over finite entries in [0, 1].
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            for (col_idx, &v) in row.iter().enumerate() {
                if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                    return Err(ConfigError::InvalidTransition {
                        row: row_idx,
                        col: col_idx,
                        value: v,
                    });
                }
                let t = sum + v;
                if sum.abs() >= v.abs() {
                    comp += (sum - t) + v;
                } else {
                    comp += (v - t) + sum;
                }
                sum = t;
            }
            let total = sum + comp;
            if (total - 1.0).abs() > 1e-9 {
                return Err(ConfigError::InvalidRowSum {
                    row: row_idx,
                    sum: total,
                });
            }

            let mut row_sup = Vec::new();
            for (col_idx, &v) in row.iter().enumerate() {
                if v > 0.0 {
                    let norm = (v / total).min(1.0);
                    if norm == 0.0 || !norm.is_finite() {
                        return Err(ConfigError::Numerical {
                            solve: SolveKind::Stationary,
                            failure: NumericFailure::UnrepresentableTransition,
                        });
                    }
                    row_sup.push((col_idx, norm));
                }
            }
            if row_sup.is_empty() {
                return Err(ConfigError::InvalidRowSum {
                    row: row_idx,
                    sum: total,
                });
            }
            support.push(row_sup);
        }

        Ok(Self { support })
    }

    pub(crate) fn num_states(&self) -> usize {
        self.support.len()
    }

    /// Sample one next state from `state` using the exact normalized positive support.
    #[inline]
    pub(crate) fn step(&self, state: usize, rng: &mut SimRng) -> usize {
        let row = &self.support[state];
        match row.len() {
            1 => row[0].0,
            2 => {
                // Sample the non-self branch directly when present to preserve tiny rates.
                let switch_idx = if row[0].0 == state { 1 } else { 0 };
                let p = ExactProb::from_validated(row[switch_idx].1);
                if p.sample(rng) {
                    row[switch_idx].0
                } else {
                    row[1 - switch_idx].0
                }
            }
            len => {
                let bound = NonZeroU64::new(len as u64).expect("len >= 3");
                loop {
                    let k = rng.below_u64(bound) as usize;
                    let (target, weight) = row[k];
                    if ExactProb::from_validated(weight).sample(rng) {
                        return target;
                    }
                }
            }
        }
    }

    /// Compute full stationary or absorption-weighted initial distribution vector over `0..n`.
    pub(crate) fn stationary_from_zero(&self) -> Result<Vec<f64>, ConfigError> {
        let n = self.num_states();
        let closed = reachable_closed_sccs(&self.support);
        let chosen = closed
            .into_iter()
            .min_by_key(|c| c[0])
            .ok_or(ConfigError::Numerical {
                solve: SolveKind::Stationary,
                failure: NumericFailure::Singular,
            })?;
        let class_pi = solve_closed_class(&self.support, &chosen)?;
        let mut pi = vec![0.0; n];
        for (&state, &p) in chosen.iter().zip(&class_pi) {
            pi[state] = p;
        }
        Ok(pi)
    }

    pub(crate) fn absorption_weighted_from_zero(&self) -> Result<Vec<f64>, ConfigError> {
        let n = self.num_states();
        let closed = reachable_closed_sccs(&self.support);
        if closed.is_empty() {
            return Err(ConfigError::Numerical {
                solve: SolveKind::Absorption,
                failure: NumericFailure::Singular,
            });
        }
        // If state 0 belongs to a closed class, it has weight 1 in that class.
        if let Some(c0) = closed.iter().find(|c| c[0] == 0) {
            let class_pi = solve_closed_class(&self.support, c0)?;
            let mut pi = vec![0.0; n];
            for (&state, &p) in c0.iter().zip(&class_pi) {
                pi[state] = p;
            }
            return Ok(pi);
        }

        let mut in_closed = vec![false; n];
        let mut class_of = vec![usize::MAX; n];
        for (cid, cls) in closed.iter().enumerate() {
            for &s in cls {
                in_closed[s] = true;
                class_of[s] = cid;
            }
        }

        // Collect transient states reachable from state 0.
        let mut reach = vec![false; n];
        reach[0] = true;
        let mut stack = vec![0usize];
        while let Some(u) = stack.pop() {
            for &(v, _) in &self.support[u] {
                if !reach[v] {
                    reach[v] = true;
                    stack.push(v);
                }
            }
        }
        let transient: Vec<usize> = (0..n).filter(|&s| reach[s] && !in_closed[s]).collect();
        debug_assert!(!transient.is_empty() && transient[0] == 0);

        let k = closed.len();
        let weights = if k == 1 {
            vec![1.0]
        } else {
            let t_len = transient.len();
            let mut t_index = vec![usize::MAX; n];
            for (idx, &s) in transient.iter().enumerate() {
                t_index[s] = idx;
            }
            // Build (I - Q) * H = R with diagonal sum_{j != i} P_{ij}.
            let mut a = vec![vec![0.0; t_len]; t_len];
            let mut r_mat = vec![vec![0.0; k]; t_len];
            for (row_i, &s) in transient.iter().enumerate() {
                let mut off_diag = 0.0;
                for &(dst, p) in &self.support[s] {
                    if dst != s {
                        off_diag += p;
                    }
                    if in_closed[dst] {
                        r_mat[row_i][class_of[dst]] += p;
                    } else if dst != s {
                        let col_j = t_index[dst];
                        a[row_i][col_j] = -p;
                    }
                }
                a[row_i][row_i] = off_diag;
            }
            let h = solve_multi_rhs_scaled(&a, &r_mat, SolveKind::Absorption)?;
            // Validate row 0 absorption weights.
            let tol = 128.0 * (t_len as f64) * f64::EPSILON;
            let mut row0 = h[0].clone();
            let mut sum = 0.0;
            for v in &mut row0 {
                if !v.is_finite() || *v < -tol {
                    return Err(ConfigError::Numerical {
                        solve: SolveKind::Absorption,
                        failure: NumericFailure::InvalidProbabilityVector,
                    });
                }
                if *v < 0.0 {
                    *v = 0.0;
                }
                sum += *v;
            }
            if (sum - 1.0).abs() > tol || sum <= 0.0 {
                return Err(ConfigError::Numerical {
                    solve: SolveKind::Absorption,
                    failure: NumericFailure::InvalidProbabilityVector,
                });
            }
            for v in &mut row0 {
                *v /= sum;
            }
            row0
        };

        let mut pi = vec![0.0; n];
        for (cls, &w) in closed.iter().zip(&weights) {
            if w > 0.0 {
                let class_pi = solve_closed_class(&self.support, cls)?;
                for (&state, &p) in cls.iter().zip(&class_pi) {
                    pi[state] += w * p;
                }
            }
        }
        Ok(pi)
    }
}

/// Sample an index from a compiled sparse distribution `[(state, prob)]` using `rng`.
pub(crate) fn sample_categorical_state(dist: &[f64], rng: &mut SimRng) -> usize {
    let support: Vec<(usize, f64)> = dist
        .iter()
        .enumerate()
        .filter(|&(_, &p)| p > 0.0)
        .map(|(i, &p)| (i, p))
        .collect();
    match support.len() {
        0 => 0,
        1 => support[0].0,
        2 => {
            if ExactProb::from_validated(support[1].1).sample(rng) {
                support[1].0
            } else {
                support[0].0
            }
        }
        len => {
            let bound = NonZeroU64::new(len as u64).expect("len >= 3");
            loop {
                let k = rng.below_u64(bound) as usize;
                let (state, weight) = support[k];
                if ExactProb::from_validated(weight).sample(rng) {
                    return state;
                }
            }
        }
    }
}

/// Iterative Tarjan SCC over vertices reachable from state `0`, returning all
/// closed communicating classes with each class sorted in ascending state order.
fn reachable_closed_sccs(support: &[Vec<(usize, f64)>]) -> Vec<Vec<usize>> {
    struct Frame {
        vertex: usize,
        next_child: usize,
        parent: Option<usize>,
    }

    let n = support.len();
    let mut index = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut comp_id = vec![usize::MAX; n];
    let mut tarjan_stack = Vec::new();
    let mut next_idx = 0usize;
    let mut sccs = Vec::new();

    index[0] = next_idx;
    low[0] = next_idx;
    next_idx += 1;
    tarjan_stack.push(0);
    on_stack[0] = true;

    let mut dfs = vec![Frame {
        vertex: 0,
        next_child: 0,
        parent: None,
    }];

    while let Some(top) = dfs.last_mut() {
        let v = top.vertex;
        if top.next_child < support[v].len() {
            let w = support[v][top.next_child].0;
            top.next_child += 1;
            if index[w] == usize::MAX {
                index[w] = next_idx;
                low[w] = next_idx;
                next_idx += 1;
                tarjan_stack.push(w);
                on_stack[w] = true;
                dfs.push(Frame {
                    vertex: w,
                    next_child: 0,
                    parent: Some(v),
                });
            } else if on_stack[w] {
                low[v] = low[v].min(index[w]);
            }
        } else {
            let finished = dfs.pop().expect("nonempty stack");
            let v = finished.vertex;
            if low[v] == index[v] {
                let cid = sccs.len();
                let mut comp = Vec::new();
                while let Some(w) = tarjan_stack.pop() {
                    on_stack[w] = false;
                    comp_id[w] = cid;
                    comp.push(w);
                    if w == v {
                        break;
                    }
                }
                comp.sort_unstable();
                sccs.push(comp);
            }
            if let Some(parent) = finished.parent {
                low[parent] = low[parent].min(low[v]);
            }
        }
    }

    sccs.into_iter()
        .filter(|comp| {
            let cid = comp_id[comp[0]];
            comp.iter()
                .all(|&u| support[u].iter().all(|&(w, _)| comp_id[w] == cid))
        })
        .collect()
}

fn solve_closed_class(
    support: &[Vec<(usize, f64)>],
    class: &[usize],
) -> Result<Vec<f64>, ConfigError> {
    let m = class.len();
    if m == 1 {
        return Ok(vec![1.0]);
    }
    let mut pos = vec![usize::MAX; support.len()];
    for (idx, &s) in class.iter().enumerate() {
        pos[s] = idx;
    }

    // Build original unscaled stationary matrix A = P_C^T - I with diagonal -sum_{j != i} P_{ij}.
    let mut a = vec![vec![0.0; m]; m];
    for (col_i, &s) in class.iter().enumerate() {
        let mut off_diag = 0.0;
        for &(dst, p) in &support[s] {
            if dst != s {
                let row_j = pos[dst];
                a[row_j][col_i] = p;
                off_diag += p;
            }
        }
        a[col_i][col_i] = -off_diag;
    }

    // Replace last balance row with normalization 1^T * pi = 1 to form augmented system.
    let mut aug = a.clone();
    aug[m - 1] = vec![1.0; m];
    let mut rhs = vec![0.0; m];
    rhs[m - 1] = 1.0;

    let mut pi = solve_scaled_system(&aug, &rhs, SolveKind::Stationary)?;
    let tol = 128.0 * (m as f64) * f64::EPSILON;

    let mut sum = 0.0;
    for v in &mut pi {
        if !v.is_finite() || *v < -tol {
            return Err(ConfigError::Numerical {
                solve: SolveKind::Stationary,
                failure: NumericFailure::InvalidProbabilityVector,
            });
        }
        if *v < 0.0 {
            *v = 0.0;
        }
        sum += *v;
    }
    if (sum - 1.0).abs() > tol || sum <= 0.0 {
        return Err(ConfigError::Numerical {
            solve: SolveKind::Stationary,
            failure: NumericFailure::InvalidProbabilityVector,
        });
    }
    for v in &mut pi {
        *v /= sum;
    }

    // Verify componentwise backward residual against ALL m original unscaled balance equations.
    for row in &a {
        let mut res = 0.0;
        let mut scale = 0.0;
        for (&coeff, &p_val) in row.iter().zip(&pi) {
            res += coeff * p_val;
            scale += coeff.abs() * p_val.abs();
        }
        if scale == 0.0 {
            if res != 0.0 {
                return Err(ConfigError::Numerical {
                    solve: SolveKind::Stationary,
                    failure: NumericFailure::ExcessiveResidual,
                });
            }
        } else if res.abs() / scale > tol {
            return Err(ConfigError::Numerical {
                solve: SolveKind::Stationary,
                failure: NumericFailure::ExcessiveResidual,
            });
        }
    }

    Ok(pi)
}

struct LuFactor {
    lu: Vec<Vec<f64>>,
    perm: Vec<usize>,
    row_scales: Vec<f64>,
    norm_b_inf: f64,
}

impl LuFactor {
    fn factor(mat: &[Vec<f64>], solve: SolveKind) -> Result<Self, ConfigError> {
        let m = mat.len();
        let mut lu = vec![vec![0.0; m]; m];
        let mut row_scales = vec![0.0; m];
        let mut norm_b_inf = 0.0_f64;

        for (r, row) in mat.iter().enumerate() {
            let mut max_abs = 0.0_f64;
            for &v in row {
                if !v.is_finite() {
                    return Err(ConfigError::Numerical {
                        solve,
                        failure: NumericFailure::NonFinite,
                    });
                }
                max_abs = max_abs.max(v.abs());
            }
            if max_abs == 0.0 || !max_abs.is_finite() {
                return Err(ConfigError::Numerical {
                    solve,
                    failure: NumericFailure::Singular,
                });
            }
            row_scales[r] = max_abs;
            let mut row_norm = 0.0;
            for (c, &v) in row.iter().enumerate() {
                let s = v / max_abs;
                lu[r][c] = s;
                row_norm += s.abs();
            }
            norm_b_inf = norm_b_inf.max(row_norm);
        }

        let mut perm: Vec<usize> = (0..m).collect();
        for k in 0..m {
            // Scaled partial pivoting on remaining rows k..m; lowest row index breaks ties.
            let mut piv_idx = k;
            let mut piv_score = -1.0_f64;
            for (r, row_r) in lu.iter().enumerate().take(m).skip(k) {
                let mut row_max = 0.0_f64;
                for &val in &row_r[k..m] {
                    row_max = row_max.max(val.abs());
                }
                let score = if row_max > 0.0 {
                    row_r[k].abs() / row_max
                } else {
                    0.0
                };
                if score > piv_score {
                    piv_score = score;
                    piv_idx = r;
                }
            }
            if piv_idx != k {
                lu.swap(k, piv_idx);
                perm.swap(k, piv_idx);
            }
            let pivot = lu[k][k];
            if !pivot.is_finite() || pivot == 0.0 {
                return Err(ConfigError::Numerical {
                    solve,
                    failure: NumericFailure::Singular,
                });
            }
            for r in (k + 1)..m {
                let factor = lu[r][k] / pivot;
                if !factor.is_finite() {
                    return Err(ConfigError::Numerical {
                        solve,
                        failure: NumericFailure::NonFinite,
                    });
                }
                lu[r][k] = factor;
                for c in (k + 1)..m {
                    lu[r][c] -= factor * lu[k][c];
                }
            }
        }

        let factor = Self {
            lu,
            perm,
            row_scales,
            norm_b_inf,
        };
        factor.check_rcond(solve)?;
        Ok(factor)
    }

    fn solve_scaled_rhs(
        &self,
        b_scaled: &[f64],
        out: &mut [f64],
        solve: SolveKind,
    ) -> Result<(), ConfigError> {
        let m = self.lu.len();
        for (i, &orig_row) in self.perm.iter().enumerate() {
            out[i] = b_scaled[orig_row];
        }
        // Forward substitution (L with unit diagonal).
        for r in 0..m {
            let mut acc = out[r];
            for c in 0..r {
                acc -= self.lu[r][c] * out[c];
            }
            out[r] = acc;
        }
        // Back substitution (U).
        for r in (0..m).rev() {
            let mut acc = out[r];
            for c in (r + 1)..m {
                acc -= self.lu[r][c] * out[c];
            }
            let res = acc / self.lu[r][r];
            if !res.is_finite() {
                return Err(ConfigError::Numerical {
                    solve,
                    failure: NumericFailure::NonFinite,
                });
            }
            out[r] = res;
        }
        Ok(())
    }

    fn check_rcond(&self, solve: SolveKind) -> Result<(), ConfigError> {
        let m = self.lu.len();
        let mut basis = vec![0.0; m];
        let mut col = vec![0.0; m];
        let mut row_abs_sums = vec![0.0; m];
        for c in 0..m {
            basis.fill(0.0);
            basis[c] = 1.0;
            self.solve_scaled_rhs(&basis, &mut col, solve)?;
            for (r, &v) in col.iter().enumerate() {
                row_abs_sums[r] += v.abs();
            }
        }
        let norm_binv = row_abs_sums.into_iter().fold(0.0_f64, f64::max);
        if !norm_binv.is_finite() || norm_binv == 0.0 {
            return Err(ConfigError::Numerical {
                solve,
                failure: NumericFailure::IllConditioned,
            });
        }
        let rcond = 1.0 / (self.norm_b_inf * norm_binv);
        let bound = 128.0 * (m as f64) * f64::EPSILON;
        if !rcond.is_finite() || rcond <= bound {
            return Err(ConfigError::Numerical {
                solve,
                failure: NumericFailure::IllConditioned,
            });
        }
        Ok(())
    }

    fn solve_with_refinement(
        &self,
        unscaled_a: &[Vec<f64>],
        unscaled_b: &[f64],
        solve: SolveKind,
    ) -> Result<Vec<f64>, ConfigError> {
        let m = unscaled_a.len();
        let b_scaled: Vec<f64> = unscaled_b
            .iter()
            .zip(&self.row_scales)
            .map(|(&b, &s)| b / s)
            .collect();
        let mut x = vec![0.0; m];
        self.solve_scaled_rhs(&b_scaled, &mut x, solve)?;

        // One step of iterative refinement against unscaled equations.
        let mut r_scaled = vec![0.0; m];
        for i in 0..m {
            let mut ax = 0.0;
            for j in 0..m {
                ax += unscaled_a[i][j] * x[j];
            }
            r_scaled[i] = (unscaled_b[i] - ax) / self.row_scales[i];
        }
        let mut dx = vec![0.0; m];
        if self.solve_scaled_rhs(&r_scaled, &mut dx, solve).is_ok() {
            for (xi, &dxi) in x.iter_mut().zip(&dx) {
                let updated = *xi + dxi;
                if updated.is_finite() {
                    *xi = updated;
                }
            }
        }
        Ok(x)
    }
}

fn solve_scaled_system(
    unscaled_a: &[Vec<f64>],
    unscaled_b: &[f64],
    solve: SolveKind,
) -> Result<Vec<f64>, ConfigError> {
    let lu = LuFactor::factor(unscaled_a, solve)?;
    lu.solve_with_refinement(unscaled_a, unscaled_b, solve)
}

fn solve_multi_rhs_scaled(
    unscaled_a: &[Vec<f64>],
    unscaled_r: &[Vec<f64>],
    solve: SolveKind,
) -> Result<Vec<Vec<f64>>, ConfigError> {
    let m = unscaled_a.len();
    let k = unscaled_r[0].len();
    let lu = LuFactor::factor(unscaled_a, solve)?;
    let mut h = vec![vec![0.0; k]; m];
    let mut col_b = vec![0.0; m];
    for c in 0..k {
        for r in 0..m {
            col_b[r] = unscaled_r[r][c];
        }
        let sol = lu.solve_with_refinement(unscaled_a, &col_b, solve)?;
        for r in 0..m {
            h[r][c] = sol[r];
        }
    }

    let tol = 128.0 * (m as f64) * f64::EPSILON;
    for r in 0..m {
        for c in 0..k {
            let mut lhs = 0.0;
            let mut scale = unscaled_r[r][c].abs();
            for j in 0..m {
                lhs += unscaled_a[r][j] * h[j][c];
                scale += unscaled_a[r][j].abs() * h[j][c].abs();
            }
            let diff = (lhs - unscaled_r[r][c]).abs();
            if scale == 0.0 {
                if diff != 0.0 {
                    return Err(ConfigError::Numerical {
                        solve,
                        failure: NumericFailure::ExcessiveResidual,
                    });
                }
            } else if diff / scale > tol {
                return Err(ConfigError::Numerical {
                    solve,
                    failure: NumericFailure::ExcessiveResidual,
                });
            }
        }
    }

    Ok(h)
}
