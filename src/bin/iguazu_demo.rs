// SPDX-License-Identifier: MPL-2.0
//! Iguazu demo scenes, rendered offscreen to a PNG, a GIF and a receipt.
//!
//! `iguazu_demo falls|crumbs|sparks [--size WxH] [--frames N] [--warm N] [--gif-every K] [--gif-width W] [--keep-frames] [--out DIR]`
//! * `falls`: rivers pour over a horseshoe cliff into a pool; the spray carries a real rainbow.
//! * `crumbs`: soil thrown over bumpy ground; crumbs bounce, roll and stay where they stop.
//! * `sparks`: a grinder's sparks bounce off rock and die out.

use std::time::Instant;

use iguazu::{Camera, DrawSettings, HeightField, IguazuConfig, IguazuRenderer, IguazuSystem, Look, Particle};
use wgpu::util::DeviceExt;

const SCENE_WGSL: &str = include_str!("demo_scene.wgsl");
const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const LDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct V {
    p: [f32; 3],
    n: [f32; 3],
    c: [f32; 3],
    /// Sunlight reaching the vertex (0..1), material (0 ground, 1 water).
    sm: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MeshView {
    view_proj: [[f32; 4]; 4],
    sun: [f32; 4],
    sun_col: [f32; 4],
    sky: [f32; 4],
    fog: [f32; 4],
    eye: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32) / 16_777_216.0
    }
    fn r(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
}

fn arg<'a>(a: &'a [String], k: &str) -> Option<&'a str> {
    a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).map(String::as_str)
}
fn num(a: &[String], k: &str, d: u32) -> u32 {
    arg(a, k).map_or(d, |s| s.parse().expect("a whole number"))
}
fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}

fn hash2(x: i32, y: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    (h ^ (h >> 15)) as f32 / u32::MAX as f32
}
fn noise(x: f32, y: f32) -> f32 {
    let (i, j) = (x.floor(), y.floor());
    let (u, v) = (smooth(0.0, 1.0, x - i), smooth(0.0, 1.0, y - j));
    let (i, j) = (i as i32, j as i32);
    let a = hash2(i, j) + (hash2(i + 1, j) - hash2(i, j)) * u;
    let b = hash2(i, j + 1) + (hash2(i + 1, j + 1) - hash2(i, j + 1)) * u;
    a + (b - a) * v
}
fn fbm(x: f32, y: f32) -> f32 {
    (0..5).fold((0.0, 0.5, x, y), |(s, a, x, y), _| (s + a * noise(x, y), a * 0.5, x * 2.03 + 3.7, y * 2.03 + 1.3)).0
}

fn field(width: u32, size: f32, center: [f32; 2], f: impl Fn(f32, f32) -> f32) -> HeightField {
    let cell = size / (width - 1) as f32;
    let origin = [center[0] - size * 0.5, center[1] - size * 0.5];
    let heights = (0..width * width).map(|k| f(origin[0] + (k % width) as f32 * cell, origin[1] + (k / width) as f32 * cell)).collect();
    HeightField { width, depth: width, origin_xz: origin, cell, heights }
}

/// Where the river leaves the cliff: a horseshoe, ragged at small scale.
fn lip(x: f32) -> f32 {
    -2.6 + 0.16 * x * x * (1.0 - smooth(2.4, 6.0, x.abs()) * 0.45) + 0.45 * (fbm(x * 0.9 + 5.0, 2.0) - 0.5) + 0.22 * (fbm(x * 4.0, 9.0) - 0.5)
}
/// How much river flows over the lip at `x` (0 = dry rock between two falls).
fn flow(x: f32) -> f32 {
    smooth(0.36, 0.48, fbm(x * 1.35 + 23.0, 4.0) + 0.10 * (-x * x * 0.8).exp()) * (1.0 - smooth(3.6, 4.4, x.abs()))
}
fn cliffs(x: f32, z: f32) -> f32 {
    let d = z - lip(x) + 0.10 * (fbm(x * 5.0, z * 5.0) - 0.5);
    let dry = 1.0 - flow(x);
    let top = 2.7 + 0.35 * dry * fbm(x * 1.7, z * 1.7) + 0.9 * smooth(3.4, 5.5, x.abs()) * fbm(x, z);
    // Two steps, like the real falls: a tall drop to a ledge, then a short one to the pool.
    let ledge = 0.62 + 0.40 * (fbm(x * 2.3, z * 2.0 + 3.0) - 0.5);
    let out = 0.55 + 0.7 * (fbm(x * 1.3 + 2.0, 1.0) - 0.3);
    let y = top + (ledge - top) * smooth(0.0, 0.14, d);
    let y = y + (-0.5 - y) * smooth(out, out + 0.16, d);
    // Boulders in the pool.
    let b = [[-1.7, 0.3, 0.42], [0.9, 0.55, 0.55], [2.3, 0.1, 0.38], [-3.1, 1.3, 0.6], [-0.35, 1.25, 0.26], [3.4, 1.9, 0.55]];
    b.iter().fold(y, |y, [bx, bz, r]| {
        let q = ((x - bx).abs().powf(2.6) + (z - bz).abs().powf(2.6)).powf(1.0 / 2.6) / r * (0.55 + 0.9 * fbm(x * 2.6 + bx, z * 2.6));
        if q < 1.0 { y.max(-0.5 + (0.5 + r * 0.75) * (1.0 - q * q).sqrt() + 0.30 * (fbm(x * 4.0, z * 4.0) - 0.5)) } else { y }
    })
}

/// A height field as triangles, with sunlight traced to every vertex.
fn terrain(hf: &HeightField, sun: [f32; 3], colour: impl Fn(f32, f32, f32) -> [f32; 3]) -> (Vec<V>, Vec<u32>) {
    let (w, d, e) = (hf.width, hf.depth, hf.cell);
    let mut vs = Vec::with_capacity((w * d) as usize);
    for k in 0..w * d {
        let (x, z) = (hf.origin_xz[0] + (k % w) as f32 * e, hf.origin_xz[1] + (k / w) as f32 * e);
        let y = hf.heights[k as usize];
        let n = norm([hf.height_at(x - e, z) - hf.height_at(x + e, z), 2.0 * e, hf.height_at(x, z - e) - hf.height_at(x, z + e)]);
        let mut lit: f32 = 1.0;
        for s in 1..70 {
            let t = e * (s as f32) * 1.5;
            let c = y + 0.5 * e + sun[1] * t - hf.height_at(x + sun[0] * t, z + sun[2] * t);
            lit = lit.min(0.5 + c / (0.06 * t + 1e-4));
            if lit <= 0.0 {
                break;
            }
        }
        vs.push(V { p: [x, y, z], n, c: colour(x, y, z), sm: [lit.clamp(0.0, 1.0), 0.0] });
    }
    let mut is = Vec::new();
    for j in 0..d - 1 {
        for i in 0..w - 1 {
            let a = j * w + i;
            is.extend_from_slice(&[a, a + w, a + 1, a + 1, a + w, a + w + 1]);
        }
    }
    (vs, is)
}

struct Scene {
    cam: Camera,
    fovy: f32,
    sun: [f32; 3],
    sun_col: [f32; 3],
    sky: [f32; 3],
    fog: [f32; 4],
    /// Moss on flat tops, wet band above the pool, size of the rock detail.
    moss: f32,
    wet: f32,
    detail: f32,
    mesh: (Vec<V>, Vec<u32>),
    layers: Vec<Layer>,
    substeps: u32,
}

/// Pushes the particles born at a time into the list.
type Source = Box<dyn FnMut(f32, &mut Vec<Particle>)>;

/// One particle system with its look and its source.
struct Layer {
    sys: IguazuSystem,
    ren: IguazuRenderer,
    cfg: IguazuConfig,
    set: DrawSettings,
    capacity: u32,
    emit: Source,
}

fn falls(device: &wgpu::Device, queue: &wgpu::Queue, aspect: f32) -> Result<Scene, Box<dyn std::error::Error>> {
    let hf = field(768, 13.0, [0.0, 0.6], cliffs);
    let sun = norm([0.10, 0.56, 0.82]);
    let mut mesh = terrain(&hf, sun, |x, y, _| {
        let t = fbm(x * 1.3, y * 2.0);
        [0.075 + 0.06 * t, 0.046 + 0.034 * t, 0.034 + 0.020 * t]
    });
    // The pool, with foam where the water comes down.
    let base = mesh.0.len() as u32;
    let n = 160u32;
    for k in 0..n * n {
        let (x, z) = (-7.5 + 15.0 * (k % n) as f32 / (n - 1) as f32, -3.6 + 11.0 * (k / n) as f32 / (n - 1) as f32);
        let d = z - lip(x);
        let foam = (0..9).map(|i| flow(x + (i as f32 - 4.0) * 0.12)).sum::<f32>() / 9.0;
        let foam = (foam * (1.0 - smooth(0.9, 3.4, d)) + 0.10).min(1.0);
        mesh.0.push(V { p: [x, 0.0, z], n: [0.0, 1.0, 0.0], c: [foam, 0.0, 0.0], sm: [1.0, 1.0] });
        if k % n + 1 < n && k / n + 1 < n {
            let a = base + k;
            mesh.1.extend_from_slice(&[a, a + n, a + 1, a + 1, a + n, a + n + 1]);
        }
    }
    let common = IguazuConfig { water_y: 0.0, water_flow_xz: [0.0, 0.25], ..IguazuConfig::default() };
    let sun_col = [2.6, 2.35, 1.95];
    let sky = [0.16, 0.30, 0.52];
    let light = DrawSettings { sun_dir: sun, sun_color: sun_col, sky_color: sky, ..DrawSettings::default() };

    let mut water = IguazuSystem::new(device, 900_000, 1)?;
    water.set_height_field(device, queue, &hf)?;
    let water_ren = IguazuRenderer::new(device, &water, Look::Spray, HDR, DEPTH)?;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let falling = Layer {
        ren: water_ren,
        sys: water,
        cfg: IguazuConfig { drag: 0.22, curl_amplitude: 1.6, curl_frequency: 3.1, restitution: 0.30, friction: 0.12, splash_boost: 0.8, ..common },
        set: DrawSettings { stretch: 0.030, opacity: 0.46, rainbow: 0.12, ..light },
        capacity: 900_000,
        emit: Box::new(move |t, out| {
            while out.len() < 8_500 {
                let x = rng.r(-4.4, 4.4);
                // Rivers pulse a little, so the curtain falls in ropes instead of a sheet.
                let rope = smooth(0.30, 0.62, fbm(x * 7.0, t * 1.6)) + 0.08;
                if rng.f() > flow(x) * rope {
                    continue;
                }
                let s = 0.62 + 0.38 * smooth(0.25, 0.75, fbm(x * 16.0, t * 3.0)) * rng.r(0.7, 1.0);
                out.push(Particle::new(
                    [x, 2.86 + rng.r(-0.05, 0.05), lip(x) + rng.r(-0.04, 0.10)],
                    [rng.r(-0.10, 0.10), rng.r(-0.25, 0.12), rng.r(0.55, 1.05)],
                    rng.r(1.2, 1.75),
                    [0.36 * s, 0.385 * s, 0.40 * s],
                    0.007 + 0.013 * rng.f() * rng.f(),
                ));
            }
        }),
    };

    let mut mist = IguazuSystem::new(device, 40_000, 1)?;
    mist.set_height_field(device, queue, &hf)?;
    let mist_ren = IguazuRenderer::new(device, &mist, Look::Spray, HDR, DEPTH)?;
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let mist = Layer {
        ren: mist_ren,
        sys: mist,
        cfg: IguazuConfig { gravity: [0.05, 0.10, 0.12], drag: 1.1, curl_amplitude: 0.9, curl_frequency: 1.3, restitution: 0.0, friction: 0.0, splash_boost: 0.0, ..common },
        set: DrawSettings { opacity: 0.011, rainbow: 1.15, ..light },
        capacity: 40_000,
        emit: Box::new(move |_, out| {
            while out.len() < 150 {
                let x = rng.r(-4.4, 4.4);
                if rng.f() > flow(x) + 0.05 {
                    continue;
                }
                out.push(Particle::new(
                    [x, rng.r(0.05, 0.5), lip(x) + rng.r(0.3, 1.5)],
                    [rng.r(-0.3, 0.3), rng.r(0.2, 1.3), rng.r(0.1, 0.9)],
                    rng.r(2.5, 4.2),
                    [0.27, 0.29, 0.31],
                    rng.r(0.12, 0.42),
                ));
            }
        }),
    };
    let fovy = 40f32.to_radians();
    Ok(Scene {
        cam: Camera::look_at([0.5, 1.75, 6.4], [-0.1, 1.42, -2.0], fovy, aspect, 0.05, 60.0),
        fovy,
        sun,
        sun_col,
        sky,
        fog: [0.46, 0.56, 0.68, 0.006],
        moss: 0.95,
        wet: 1.0,
        detail: 1.0,
        mesh,
        layers: vec![falling, mist],
        substeps: 1,
    })
}

fn crumbs(device: &wgpu::Device, queue: &wgpu::Queue, aspect: f32) -> Result<Scene, Box<dyn std::error::Error>> {
    let hf = field(512, 2.4, [0.0, -0.1], |x, z| 0.22 * (fbm(x * 1.6 + 3.0, z * 1.6) - 0.5) + 0.06 * fbm(x * 9.0, z * 9.0) + 0.018 * fbm(x * 40.0, z * 40.0));
    let sun = norm([-0.62, 0.42, 0.30]);
    let mesh = terrain(&hf, sun, |x, _, z| {
        let t = fbm(x * 6.0, z * 6.0);
        [0.030 + 0.040 * t, 0.019 + 0.024 * t, 0.011 + 0.014 * t]
    });
    let (sun_col, sky) = ([3.3, 2.8, 2.1], [0.26, 0.33, 0.44]);
    let mut sys = IguazuSystem::new(device, 60_000, 120_000)?;
    sys.set_height_field(device, queue, &hf)?;
    let ren = IguazuRenderer::new(device, &sys, Look::Lit, HDR, DEPTH)?;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let layer = Layer {
        ren,
        sys,
        cfg: IguazuConfig { restitution: 0.30, friction: 0.30, rest_speed: 0.16, rest_min_age: 0.2, drag: 0.1, ..IguazuConfig::default() },
        set: DrawSettings { sun_dir: sun, sun_color: sun_col, sky_color: sky, ground_color: [0.10, 0.08, 0.06], lumpiness: 0.8, stretch: 0.004, ..DrawSettings::default() },
        capacity: 60_000,
        emit: Box::new(move |t, out| {
            let phase = t % 0.9;
            if t > 3.6 || phase > 0.22 {
                return;
            }
            let aim = [-1.7, -1.15, -1.45, -0.9][(t / 0.9) as usize % 4];
            let side = [-0.25, 0.10, 0.35, -0.05][(t / 0.9) as usize % 4];
            for _ in 0..1100 {
                let layer = rng.f();
                let col = if layer < 0.45 {
                    [0.075, 0.048, 0.030] // humus
                } else if layer < 0.8 {
                    [0.20, 0.12, 0.065] // topsoil
                } else if layer < 0.94 {
                    [0.40, 0.30, 0.18] // subsoil
                } else {
                    [0.07, 0.16, 0.03] // torn moss
                };
                let q = rng.f();
                let radius = 0.0011 + 0.0105 * q.powi(9);
                let s = rng.r(0.45, 1.15);
                out.push(Particle::new(
                    [0.85 + rng.r(-0.05, 0.05), 0.20 + rng.r(-0.03, 0.03), 0.10 + side * 0.4 + rng.r(-0.06, 0.06)],
                    [aim * s + rng.r(-0.18, 0.18), 2.1 * s + rng.r(-0.3, 0.3), side * s + rng.r(-0.25, 0.25)],
                    14.0,
                    col,
                    radius,
                ));
            }
        }),
    };
    let fovy = 38f32.to_radians();
    Ok(Scene {
        cam: Camera::look_at([0.16, 0.80, 0.72], [0.02, 0.0, 0.03], fovy, aspect, 0.01, 20.0),
        fovy,
        sun,
        sun_col,
        sky,
        fog: [0.42, 0.46, 0.50, 0.02],
        moss: 0.42,
        wet: 0.0,
        detail: 9.0,
        mesh,
        layers: vec![layer],
        substeps: 3,
    })
}

fn sparks(device: &wgpu::Device, queue: &wgpu::Queue, aspect: f32) -> Result<Scene, Box<dyn std::error::Error>> {
    let hf = field(384, 4.0, [0.0, 0.0], |x, z| 0.30 * fbm(x * 2.2, z * 2.2) + 0.05 * fbm(x * 9.0, z * 9.0) - 0.2);
    let sun = norm([-0.4, 0.5, -0.5]);
    let mesh = terrain(&hf, sun, |x, _, z| {
        let t = fbm(x * 4.0, z * 4.0);
        [0.05 + 0.05 * t, 0.05 + 0.045 * t, 0.055 + 0.045 * t]
    });
    let mut sys = IguazuSystem::new(device, 120_000, 1)?;
    sys.set_height_field(device, queue, &hf)?;
    let ren = IguazuRenderer::new(device, &sys, Look::Glow, HDR, DEPTH)?;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let layer = Layer {
        ren,
        sys,
        cfg: IguazuConfig { restitution: 0.55, friction: 0.12, drag: 0.55, curl_amplitude: 1.5, curl_frequency: 4.0, ..IguazuConfig::default() },
        set: DrawSettings { stretch: 0.030, ..DrawSettings::default() },
        capacity: 120_000,
        emit: Box::new(move |t, out| {
            let burst = 0.5 + 0.5 * fbm(t * 6.0, 1.0);
            for _ in 0..(1400.0 * burst) as usize {
                let a = rng.r(-0.32, 0.32);
                let s = 1.4 + 4.4 * rng.f() * rng.f();
                let hot = rng.r(0.35, 1.0);
                out.push(Particle::new(
                    [-0.95, 0.62, 0.0],
                    [s * rng.r(0.75, 1.0), s * (0.38 + a), s * rng.r(-0.33, 0.33)],
                    rng.r(0.5, 1.7),
                    [9.0 * hot, 3.4 * hot * hot, 0.7 * hot * hot * hot],
                    rng.r(0.0025, 0.0055),
                ));
            }
        }),
    };
    let fovy = 40f32.to_radians();
    Ok(Scene {
        cam: Camera::look_at([0.35, 0.75, 2.2], [0.05, 0.38, 0.0], fovy, aspect, 0.02, 30.0),
        fovy,
        sun,
        sun_col: [0.20, 0.24, 0.32],
        sky: [0.012, 0.016, 0.028],
        fog: [0.010, 0.012, 0.018, 0.12],
        moss: 0.0,
        wet: 0.0,
        detail: 4.0,
        mesh,
        layers: vec![layer],
        substeps: 2,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let name = args.get(1).map_or("falls", String::as_str).to_string();
    let (w, h) = arg(&args, "--size").map_or((1280u32, 720u32), |s| {
        let (a, b) = s.split_once('x').expect("WxH");
        (a.parse().expect("W"), b.parse().expect("H"))
    });
    let warm = num(&args, "--warm", 0);
    let frames = num(&args, "--frames", 180);
    let gif_every = num(&args, "--gif-every", 3).max(1);
    let keep = args.iter().any(|a| a == "--keep-frames");
    let gif_width = num(&args, "--gif-width", w / 2);
    let out = std::path::PathBuf::from(arg(&args, "--out").unwrap_or("iguazu-out")).join(&name);
    std::fs::create_dir_all(&out)?;

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))?;
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))?;
    let aspect = w as f32 / h as f32;
    let mut sc = match name.as_str() {
        "falls" => falls(&device, &queue, aspect)?,
        "crumbs" => crumbs(&device, &queue, aspect)?,
        "sparks" => sparks(&device, &queue, aspect)?,
        other => return Err(format!("unknown scene {other}; use falls, crumbs or sparks").into()),
    };

    let tex = |f, u| {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: f,
                usage: u,
                view_formats: &[],
            })
    };
    let target = wgpu::TextureUsages::RENDER_ATTACHMENT;
    let hdr = tex(HDR, target | wgpu::TextureUsages::TEXTURE_BINDING).create_view(&Default::default());
    let depth = tex(DEPTH, target).create_view(&Default::default());
    let ldr_tex = tex(LDR, target | wgpu::TextureUsages::COPY_SRC);
    let ldr = ldr_tex.create_view(&Default::default());

    let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&sc.mesh.0), usage: wgpu::BufferUsages::VERTEX });
    let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&sc.mesh.1), usage: wgpu::BufferUsages::INDEX });
    let vbuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: std::mem::size_of::<MeshView>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(SCENE_WGSL.into()) });
    let uni = wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    };
    let img = wgpu::BindGroupLayoutEntry {
        binding: 1,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
        count: None,
    };
    let l_scene = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[uni] });
    let l_tone = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[uni, img] });
    let b_scene = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &l_scene, entries: &[wgpu::BindGroupEntry { binding: 0, resource: vbuf.as_entire_binding() }] });
    let b_tone = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &l_tone,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: vbuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr) },
        ],
    });
    let pipe = |layout: &wgpu::BindGroupLayout, vs: &str, fs: &str, format, mesh: bool, with_depth: bool| {
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(layout)], immediate_size: 0 });
        let attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32x2];
        let vbl = [Some(wgpu::VertexBufferLayout { array_stride: 44, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attrs })];
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(fs),
            layout: Some(&pl),
            vertex: wgpu::VertexState { module: &module, entry_point: Some(vs), compilation_options: Default::default(), buffers: if mesh { &vbl } else { &[] } },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: with_depth.then(|| wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(mesh),
                depth_compare: Some(if mesh { wgpu::CompareFunction::Less } else { wgpu::CompareFunction::LessEqual }),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some(fs),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let p_mesh = pipe(&l_scene, "vs", "fs", HDR, true, true);
    let p_sky = pipe(&l_scene, "vs_full", "fs_sky", HDR, false, true);
    let p_tone = pipe(&l_tone, "vs_full", "fs_tone", LDR, false, false);

    let bpr = (w * 4).div_ceil(256) * 256;
    let rb = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(bpr * h), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });

    let dt = 1.0 / 60.0;
    let sub = sc.substeps;
    let mut gif_frames = Vec::new();
    let mut step_ms = Vec::new();
    let mut live_peak = 0u32;
    let mut fresh = Vec::new();
    for f in 0..warm + frames {
        let t = f as f32 * dt;
        let mut enc = device.create_command_encoder(&Default::default());
        for l in &mut sc.layers {
            fresh.clear();
            (l.emit)(t, &mut fresh);
            l.sys.emit(&queue, &fresh);
            for k in 0..sub {
                l.sys.step(&queue, &mut enc, &l.cfg, dt / sub as f32, t + k as f32 * dt / sub as f32);
            }
        }
        let t0 = Instant::now();
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        step_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        let last = f + 1 == warm + frames;
        if f < warm || !((f - warm) % gif_every == 0 || last) {
            continue;
        }

        let c = &sc.cam;
        let mv = MeshView {
            view_proj: c.view_proj,
            sun: [sc.sun[0], sc.sun[1], sc.sun[2], t],
            sun_col: [sc.sun_col[0], sc.sun_col[1], sc.sun_col[2], aspect],
            sky: [sc.sky[0], sc.sky[1], sc.sky[2], sc.wet],
            fog: sc.fog,
            eye: [c.eye[0], c.eye[1], c.eye[2], (sc.fovy * 0.5).tan()],
            right: [c.right[0], c.right[1], c.right[2], sc.moss],
            up: [c.up[0], c.up[1], c.up[2], sc.detail],
        };
        queue.write_buffer(&vbuf, 0, bytemuck::bytes_of(&mv));
        let mut enc = device.create_command_encoder(&Default::default());
        for l in &sc.layers {
            l.ren.prepare(&queue, &sc.cam, &l.set);
        }
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &hdr,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &b_scene, &[]);
            pass.set_pipeline(&p_mesh);
            pass.set_vertex_buffer(0, vb.slice(..));
            pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..sc.mesh.1.len() as u32, 0, 0..1);
            pass.set_pipeline(&p_sky);
            pass.draw(0..3, 0..1);
            for l in &sc.layers {
                l.ren.draw_contact_shadows(&l.sys, &mut pass);
                l.ren.draw_rested(&l.sys, &mut pass);
                l.ren.draw_live(&l.sys, &mut pass);
            }
        }
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &ldr,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&p_tone);
            pass.set_bind_group(0, &b_tone, &[]);
            pass.draw(0..3, 0..1);
        }
        enc.copy_texture_to_buffer(
            ldr_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &rb, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit([enc.finish()]);
        let live: u32 = sc.layers.iter().map(|l| l.sys.read_live_count(&device, &queue)).sum();
        live_peak = live_peak.max(live);
        rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let img = {
            let data = rb.slice(..).get_mapped_range().map_err(|e| format!("map: {e:?}"))?;
            image::RgbaImage::from_fn(w, h, |x, y| {
                let o = (y * bpr + x * 4) as usize;
                image::Rgba([data[o], data[o + 1], data[o + 2], 255])
            })
        };
        rb.unmap();
        if last {
            img.save(out.join("final.png"))?;
        }
        let small = image::imageops::resize(&img, gif_width, gif_width * h / w, image::imageops::FilterType::Triangle);
        if keep {
            small.save(out.join(format!("frame_{:03}.png", gif_frames.len())))?;
        }
        gif_frames.push(small);
    }
    {
        let file = std::io::BufWriter::new(std::fs::File::create(out.join("anim.gif"))?);
        let mut enc = image::codecs::gif::GifEncoder::new_with_speed(file, 10);
        enc.set_repeat(image::codecs::gif::Repeat::Infinite)?;
        for img in gif_frames {
            enc.encode_frame(image::Frame::from_parts(img, 0, 0, image::Delay::from_numer_denom_ms(1000 * gif_every, 60)))?;
        }
    }
    let rested: usize = sc.layers.iter().map(|l| l.sys.read_rested(&device, &queue).len()).sum();
    let capacity: u32 = sc.layers.iter().map(|l| l.capacity).sum();
    let steps = step_ms.len();
    step_ms.sort_by(f64::total_cmp);
    let receipt = format!(
        "{{\n  \"scene\": \"{name}\",\n  \"adapter\": \"{} ({:?})\",\n  \"frames\": {steps},\n  \"substeps\": {sub},\n  \"capacity\": {capacity},\n  \"live_peak\": {live_peak},\n  \"rested\": {rested},\n  \"sim_ms_per_frame_median\": {:.3},\n  \"sim_ms_per_frame_p95\": {:.3}\n}}\n",
        info.name,
        info.backend,
        step_ms[steps / 2],
        step_ms[steps * 95 / 100],
    );
    std::fs::write(out.join("receipt.json"), &receipt)?;
    print!("{receipt}");
    Ok(())
}
