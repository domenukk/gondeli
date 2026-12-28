// SPDX-License-Identifier: MIT OR Apache-2.0
/* Category: rust_slices */
use std::hint::black_box;

struct Summary {
    sum: i64,
    weighted: i64,
    min_val: i32,
    max_val: i32,
    peaks: usize,
}

#[inline(never)]
fn summarize(data: &[i32]) -> Summary {
    let mut sum: i64 = 0;
    let mut weighted: i64 = 0;
    let mut min_val = data[0];
    let mut max_val = data[0];
    for (idx, &val) in data.iter().enumerate() {
        sum += i64::from(val);
        weighted += i64::from(val) * (idx as i64 + 1);
        if val < min_val {
            min_val = val;
        }
        if val > max_val {
            max_val = val;
        }
    }
    let peaks = data
        .windows(3)
        .filter(|w| w[1] > w[0] && w[1] > w[2])
        .count();
    Summary {
        sum,
        weighted,
        min_val,
        max_val,
        peaks,
    }
}

#[inline(never)]
fn chunk_fold(data: &[i32], width: usize) -> u64 {
    data.chunks(width)
        .map(|chunk| chunk.iter().map(|&v| i64::from(v)).sum::<i64>())
        .fold(0x9e37_79b9_u64, |acc, s| {
            acc.wrapping_mul(131).wrapping_add(s as u64)
        })
}

fn main() {
    let mut values = Vec::with_capacity(32);
    let mut rng: u32 = black_box(0x243f_6a88);
    for _ in 0..32 {
        rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let sample = ((rng >> 18) % 97) as i32 - 48;
        values.push(sample);
    }
    let s = summarize(&values);
    let cf = chunk_fold(&values, 5);
    println!(
        "v14_rs_slices:sum={}:w={}:min={}:max={}:peaks={}:cf={cf:016x}",
        s.sum, s.weighted, s.min_val, s.max_val, s.peaks
    );
}
