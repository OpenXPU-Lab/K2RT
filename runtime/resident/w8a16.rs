//! W8A16 resources. Extents include physical padding. Scratch is never published.
use super::*;

pub(super) fn roles(d: &Op) -> Result<[Role; 8], i32> {
    let [m, n, k, tile, z4, z5, z6, z7] = d.shape;
    let mlp = d.op == 33;
    require(matches!(d.op, 32 | 33) && [z4, z5, z6, z7] == [0; 4])?;
    require(d.params.iter().all(|x| x.to_bits() == 0))?;
    require(m > 0 && m <= 512 && n > 0 && k > 0 && n <= 262144 && k <= 65536)?;
    require(n % 64 == 0 && k % 64 == 0 && tile <= 64)?;
    require(!mlp || tile >= m)?;
    let a = if mlp { 2 * n } else { n };
    require(a * k <= i32::MAX as u64 && m * a <= i32::MAX as u64)?;
    let b = if mlp { k } else { n };
    let pitch = |bytes: u64| ((bytes + 255) & !255) + 4096;
    let scratch = 4352 + if mlp {
        4 * pitch(4 * m * a.max(k)) + 2 * pitch(2 * m * a.max(k))
    } else if tile != 0 { 2 * pitch(4 * m.min(tile) * n) } else { 0 };
    Ok([
        Role::Read(2 * m * k),
        Role::Weight(a * k + 4096),
        Role::Weight(4352 + 4 * a * tile + 4096),
        if mlp { Role::Weight(k * n + 4096) } else { Role::None },
        if mlp { Role::Weight(4352 + 4 * k * tile + 4096) } else { Role::None },
        if mlp { Role::Weight(2 * pitch(4 * tile * n)) } else { Role::None },
        Role::Scratch(scratch),
        Role::Write(2 * m * b),
    ])
}
