use super::*;

#[test]
fn layout_extremes() {
    let mut layout = Layout { dtype: 5, ..Layout::default() };
    assert_eq!(layout.span(4), Ok((0, 4)));
    assert_eq!(layout.span(3), Err(INVALID));
    layout.rank = 1;
    layout.offset = 64;
    layout.strides[0] = i64::MIN;
    assert_eq!(layout.span(64), Ok((64, 0)));
    layout.shape[0] = 1;
    assert_eq!(layout.span(68), Ok((64, 4)));
    layout.shape[0] = u64::MAX;
    assert_eq!(layout.span(u64::MAX), Err(INVALID));
    layout.offset = 1 << 63;
    layout.shape[0] = 2;
    assert_eq!(layout.span(u64::MAX), Ok((0, (1 << 63) + 4)));
    layout.dtype = 1;
    layout.offset = u64::MAX;
    layout.strides[0] = 0;
    assert_eq!(layout.span(u64::MAX), Err(INVALID));
    layout.offset = 1;
    layout.shape[1] = 1;
    assert_eq!(layout.span(64), Err(INVALID));
    layout.rank = 9;
    assert_eq!(layout.span(64), Err(INVALID));
}

#[test]
fn layout_span_matches_enumerated_signed_addresses() {
    let mut seed = 0x17813063u64;
    let mut sample = |bound| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) % bound
    };
    for _ in 0..8192 {
        let rank = sample(5) as usize;
        let width = if sample(2) == 0 { 1 } else { 4 };
        let offset = sample(36) * width;
        let capacity = sample(73);
        let mut layout = Layout {
            dtype: if width == 1 { 1 } else { 5 },
            rank: rank as u32,
            offset,
            ..Layout::default()
        };
        let mut starts = vec![i128::from(offset)];
        for axis in 0..rank {
            let dim = sample(5);
            let stride = (sample(13) as i64 - 6) * width as i64;
            layout.shape[axis] = dim;
            layout.strides[axis] = stride;
            starts = starts.into_iter().flat_map(|start| {
                (0..dim).map(move |index| start + i128::from(index) * i128::from(stride))
            }).collect();
        }
        let expected = if starts.is_empty() {
            (offset <= capacity).then_some((offset, 0))
        } else {
            let lo = *starts.iter().min().unwrap();
            let hi = *starts.iter().max().unwrap() + i128::from(width);
            (lo >= 0 && hi <= i128::from(capacity)).then_some((lo as u64, (hi - lo) as u64))
        };
        assert_eq!(layout.span(capacity).ok(), expected, "{layout:?}, capacity={capacity}");
    }
}
