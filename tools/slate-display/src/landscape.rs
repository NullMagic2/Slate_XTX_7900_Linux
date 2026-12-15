// Original procedural illustration. Every pixel passes through the same LUT as the test strip.
use crate::surfaces::{Color, mix};
fn hash(v: i32) -> f32 {
    let mut a = (v as u32).wrapping_mul(0x45d9f3b);
    a ^= a >> 16;
    a = a.wrapping_mul(0x45d9f3b);
    a ^= a >> 16;
    a as f32 / u32::MAX as f32
}
fn noise(x: f32) -> f32 {
    let a = x.floor() as i32;
    let t = x - a as f32;
    hash(a) * (1. - t) + hash(a + 1) * t
}
fn ridge(x: f32) -> f32 {
    noise(x * 6.) * 0.18
        + noise(x * 17.) * 0.07
        + noise(x * 49.) * 0.035
        + noise(x * 139.) * 0.014
        + noise(x * 380.) * 0.006
}

pub fn draw(w: i32, h: i32) -> Vec<Color> {
    let mut scene = Vec::with_capacity((w * h) as usize);
    let horizon = 0.67;
    for j in 0..h {
        let y = j as f32 / h as f32;
        let depth = (y - horizon).max(0.) / (1. - horizon);
        let shimmer = hash(j);
        for i in 0..w {
            let x = i as f32 / w as f32;
            let ripple = noise(x * (25. + 55. * shimmer) + j as f32 * 9.);
            let u = x + (shimmer - 0.5) * 0.045 * depth;
            let v = if depth > 0. {
                horizon - depth * 0.32 + ((ripple + shimmer) * 0.5 - 0.5) * (0.04 + depth * 0.14)
            } else {
                y
            };
            let sun = (((u - 0.65) * (w as f32 / h as f32)).powi(2) + (v - 0.38).powi(2)).sqrt();
            let mut c = mix(0x254893, 0xf099a2, v * 3.3);
            if v > 0.30 {
                c = mix(c, 0xffd982, (v - 0.30) * 4.5)
            }
            c = mix(c, 0xff8a55, (1. - sun * 1.32).max(0.).powi(2) * 0.9);
            let cloud = noise(u * 8. + v * 6.) * 0.7
                + noise(v * 44. + 2. * u) * 0.25
                + noise(120. * v + u * 5.) * 0.05;
            c = mix(c, 0xffb39a, ((cloud - 0.59) * 2.4).max(0.));
            c = mix(c, 0xffefbd, (0.35 - sun) * 1.8);
            c = mix(c, 0xfff1be, (0.094 - sun) * h as f32);
            let dist = (u - 0.66).abs();
            for (k, tint) in [0xc86877, 0x8c496e, 0x584170, 0x303369, 0x172747]
                .iter()
                .enumerate()
            {
                let n = k as f32;
                let r = ridge(u + 13.1 * n);
                let ht = 0.31 + n * 0.080 + r * (1. - n * 0.07) - dist * 0.38;
                if v > ht {
                    c = mix(*tint, 0xff995e, (0.4 - dist).max(0.) * (1.6 - n * 0.30));
                    c = mix(c, 0xffad74, (v - ht) * 0.8);
                }
            }
            if depth > 0. {
                c = mix(c, 0x124571, 0.18 + depth * 0.74);
                c = mix(c, 0xffab65, ((0.22 - dist) * 2.7) * (1. - depth));
                c = mix(
                    c,
                    0xffdb88,
                    (0.05 + depth * 0.03 - dist) * 14. * (0.6 + ripple + shimmer - depth * 1.2),
                );
                c = mix(
                    c,
                    0xffebb1,
                    ((ripple + shimmer - 1.40) * 0.43) * (1. - depth),
                );
            }
            // Shadowed banks, and irregular silhouettes of spruce trees.
            for (n, shade) in [0x112541, 0x08172d].iter().enumerate() {
                let edge = x.min((1. - x) * 1.25);
                let ground =
                    0.33 + edge * 1.62 + ridge(x + 2.95 * n as f32) * 0.55 + n as f32 * 0.17;
                let tree = (hash(i + n as i32 * 11) * 0.06 + 0.04 * noise(x * 99.)) * (1. - edge);
                if y > ground - tree || y > 0.84 + edge * 0.45 + ridge(x) * 0.28 + n as f32 * 0.06 {
                    c = *shade
                }
            }
            let grain = hash(i + j * w);
            scene.push(mix(
                c,
                if grain > 0.5 { 0xffffff } else { 0 },
                (grain - 0.5).abs() * 0.044,
            ));
        }
    }
    scene
}
