//! Optional FP16 inter-layer operators. Exact lengths are checked by resolve.
use super::*;

pub(super) fn roles(d: &Op) -> Result<[Role; 8], i32> {
    let [m, k, a,b,c,e,f,g] = d.shape;
    require(a|b|c|e|f|g == 0 && (1..=64).contains(&m))?;
    require((64..=65536).contains(&k) && k.is_power_of_two())?;
    require(d.params[1..].iter().all(|x| x.to_bits() == 0))?;
    let pitch = |n: u64| ((n+255)&!255) + 4096;
    let h = 2*m*k;
    let tmp = 2*pitch(2*h);
    match d.op {
        34 => {
            require(d.params[0].to_bits() == 0)?;
            Ok([Role::Read(h),Role::Read(h),Role::None,Role::None,Role::None,
                Role::None,Role::Scratch(tmp),Role::Write(2*h)])
        }
        35 => {
            require(d.params[0].is_normal() && d.params[0] > 0.0)?;
            Ok([Role::Read(2*h),Role::Weight(2*k),Role::None,Role::None,Role::None,
                Role::Write(h),Role::Scratch(tmp + pitch(4*k) + 3*pitch(4*m)),Role::Write(h)])
        }
        _ => Err(-9)
    }
}
