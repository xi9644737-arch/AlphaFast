use std::collections::{BTreeMap, BTreeSet};

/// One actually registered sampled proposal. The branch and eventual
/// outcome are used only to build other rows' frozen control variates.
#[derive(Clone, Copy, Debug)]
pub struct MotorCvFact {
    pub row: usize,
    pub proposal: u64,
    pub phase: u8,
    pub base: f64,
    pub actual_intervenes: bool,
    pub observed: Option<f64>,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct MotorCvCoefficients {
    pub b0: f64,
    pub b1: f64,
    pub n0: usize,
    pub n1: usize,
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct MotorCvDiagnostics {
    pub registered: usize,
    pub eligible: usize,
    pub scored: usize,
    pub unscored: usize,
    pub eligible_scored: usize,
    pub eligible_unscored: usize,
    pub original_c2_sum: f64,
    pub residual_c2_sum: f64,
    pub branch_support: [[usize; 2]; 3],
}

#[derive(Clone, Copy, Default)]
struct Moment {
    sum: f64,
    n: usize,
}

impl Moment {
    fn add(&mut self, y: f64) {
        self.sum += y;
        self.n += 1;
    }
    fn excluding(self, own: Self) -> Self {
        Self { sum: self.sum - own.sum, n: self.n - own.n }
    }
    fn mean(self) -> Option<f64> {
        (self.n > 0).then(|| self.sum / self.n as f64)
    }
}

/// Physical action control variates, fit only from other independently
/// executing rows at fixed behavior parameters. Eligibility depends only
/// on those other rows' observed receipts and the pre-registered phase,
/// not the subject row's selected branch or eventual outcome.
pub fn leave_row_out(facts: &[MotorCvFact]) -> Result<(BTreeMap<usize, BTreeMap<u64, MotorCvCoefficients>>, MotorCvDiagnostics), String> {
    let mut ids = BTreeSet::new();
    let mut total = [[Moment::default(); 2]; 3];
    let mut rows = BTreeMap::<usize, [[Moment; 2]; 3]>::new();
    let mut diag = MotorCvDiagnostics { registered: facts.len(), ..Default::default() };
    for f in facts {
        if f.phase > 2 || !f.base.is_finite() || f.observed.is_some_and(|v| !v.is_finite()) || !ids.insert((f.row, f.proposal)) {
            return Err("invalid actual motor control-variate fact".into());
        }
        if let Some(y) = f.observed {
            let p = f.phase as usize;
            let a = f.actual_intervenes as usize;
            total[p][a].add(y);
            rows.entry(f.row).or_default()[p][a].add(y);
            diag.scored += 1;
            diag.branch_support[p][a] += 1;
        } else {
            diag.unscored += 1;
        }
    }
    let mut result = BTreeMap::<usize, BTreeMap<u64, MotorCvCoefficients>>::new();
    for f in facts {
        let p = f.phase as usize;
        let own = rows.get(&f.row).copied().unwrap_or_default();
        let m0 = total[p][0].excluding(own[p][0]);
        let m1 = total[p][1].excluding(own[p][1]);
        let b0 = if p == 0 {
            let Some(mean) = m0.mean() else { continue };
            mean - f.base
        } else {
            // In correction phases do not change the measured retained
            // prior state on the genuinely non-intervening branch.
            0.
        };
        let Some(mean1) = m1.mean() else { continue };
        let b1 = mean1 - f.base;
        if !b0.is_finite() || !b1.is_finite() {
            return Err("nonfinite frozen motor control variate".into());
        }
        let coeff = MotorCvCoefficients { b0, b1, n0: m0.n, n1: m1.n };
        result.entry(f.row).or_default().insert(f.proposal, coeff);
        diag.eligible += 1;
        if let Some(y) = f.observed {
            let c = y - f.base;
            let b = if f.actual_intervenes { b1 } else { b0 };
            diag.original_c2_sum += c*c;
            diag.residual_c2_sum += (c-b)*(c-b);
            diag.eligible_scored += 1;
        } else {
            diag.eligible_unscored += 1;
        }
    }
    if !diag.original_c2_sum.is_finite() || !diag.residual_c2_sum.is_finite() {
        return Err("nonfinite motor control-variate diagnostics".into());
    }
    Ok((result, diag))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fact(row:usize,proposal:u64,phase:u8,base:f64,action:bool,y:Option<f64>)->MotorCvFact {
        MotorCvFact{row,proposal,phase,base,actual_intervenes:action,observed:y}
    }

    #[test]
    fn independent_both_branches_required_even_for_unscored() {
        let f = [
            fact(0,1,0,0.5,false,Some(0.1)),
            fact(0,2,0,0.5,true,Some(0.9)),
            fact(1,1,0,0.5,true,Some(0.8)),
            fact(2,1,0,0.5,false,Some(0.2)),
            fact(3,1,0,0.5,true,None),
        ];
        let (c,d)=leave_row_out(&f).unwrap();
        assert_eq!((c[&0][&1].n0,c[&0][&1].n1),(1,1));
        assert!((c[&0][&1].b0+0.3).abs()<1e-12);
        assert!((c[&0][&2].b1-0.3).abs()<1e-12);
        assert_eq!(d.eligible,5);
        assert_eq!(d.eligible_unscored,1);
        assert!(leave_row_out(&f[..2]).unwrap().0.is_empty());
    }
    #[test]
    fn correction_preserves_zero_branch_and_excludes_other_phases() {
        let f = [
            fact(0,1,1,0.7,false,None),
            fact(1,1,1,0.6,true,Some(0.4)),
            fact(2,1,2,0.9,true,Some(0.2)),
        ];
        let (c,d)=leave_row_out(&f).unwrap();
        assert_eq!(c[&0][&1].b0,0.);
        assert!((c[&0][&1].b1+0.3).abs()<1e-12);
        assert!(!c.contains_key(&1));
        assert!(!c.contains_key(&2));
        assert_eq!(d.eligible_unscored,1);
        assert!(leave_row_out(&[f[0],f[0]]).is_err());
    }
}
