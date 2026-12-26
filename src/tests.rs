// SPDX-License-Identifier: MPL-2.0
use super::*;

fn ground() -> HeightField {
    let n = 64u32;
    let cell = 0.05;
    let heights = (0..n * n)
        .map(|k| {
            let (x, z) = ((k % n) as f32 * cell, (k / n) as f32 * cell);
            0.10 * (x * 3.0).sin() * (z * 2.0).cos()
        })
        .collect();
    HeightField { width: n, depth: n, origin_xz: [-1.6, -1.6], cell, heights }
}

fn shower(n: u32) -> Vec<Particle> {
    (0..n)
        .map(|i| {
            let a = i as f32 * 2.399_963;
            let r = 0.9 * (i as f32 / n as f32).sqrt();
            Particle::new([r * a.cos(), 0.6 + 0.2 * (i % 7) as f32 / 7.0, r * a.sin()], [0.3 * a.sin(), 0.0, 0.3 * a.cos()], 60.0, [0.2, 0.1, 0.05], 0.004)
        })
        .collect()
}

fn resting() -> IguazuConfig {
    IguazuConfig { drag: 0.1, restitution: 0.3, friction: 0.4, rest_speed: 0.15, rest_min_age: 0.1, ..IguazuConfig::default() }
}

fn gpu() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok();
    if adapter.is_none() {
        // A machine without any GPU or software rasterizer cannot run this; fail when asked to.
        assert!(std::env::var_os("IGUAZU_REQUIRE_GPU").is_none(), "no GPU adapter, but IGUAZU_REQUIRE_GPU is set");
        eprintln!("SKIPPED: no GPU adapter");
    }
    pollster::block_on(adapter?.request_device(&wgpu::DeviceDescriptor::default())).ok()
}

#[test]
fn every_crumb_ends_up_resting_on_the_ground() {
    let (hf, cfg) = (ground(), resting());
    let mut p = shower(2_000);
    let mut rested = Vec::new();
    for s in 0..1_200 {
        rested.extend(step_cpu(&mut p, &cfg, Some(&hf), 1.0 / 120.0, s as f32 / 120.0).rested);
    }
    assert_eq!(rested.len(), 2_000, "nothing may vanish or keep jittering");
    for r in &rested {
        let [x, y, z, radius] = r.pos_radius;
        let gap = y - radius - hf.height_at(x, z);
        assert!(gap.abs() < 0.002, "a crumb rests {gap} m off the ground at ({x}, {z})");
    }
}

#[test]
fn a_cliff_pushes_particles_out_sideways_not_up_to_the_top() {
    // A 1 m cliff between x = 0 and x = 0.05; the particle flies into its face half way up.
    let hf = HeightField { width: 41, depth: 3, origin_xz: [-1.0, -0.05], cell: 0.05, heights: (0..123).map(|k| if k % 41 > 20 { 1.0 } else { 0.0 }).collect() };
    let cfg = IguazuConfig { drag: 0.0, ..IguazuConfig::default() };
    let mut p = [Particle::new([-0.05, 0.5, 0.0], [2.0, 0.0, 0.0], 5.0, [1.0; 3], 0.005)];
    let mut top: f32 = 0.0;
    for s in 0..60 {
        step_cpu(&mut p, &cfg, Some(&hf), 1.0 / 240.0, s as f32 / 240.0);
        top = top.max(p[0].pos_age[1]);
    }
    assert!(top < 0.56, "the particle climbed to {top} m");
    assert!(p[0].pos_age[0] < 0.05, "the particle went through the cliff to x = {}", p[0].pos_age[0]);
}

#[test]
fn turbulence_neither_gathers_nor_drains() {
    // Divergence of the curl noise by central differences.
    let e = 1e-2;
    for i in 0..200 {
        let p = [i as f32 * 0.37, i as f32 * 0.11 - 3.0, i as f32 * -0.23];
        let d: f32 = (0..3)
            .map(|k| {
                let (mut a, mut b) = (p, p);
                a[k] += e;
                b[k] -= e;
                (curl_noise(a, 1.3, 0.7)[k] - curl_noise(b, 1.3, 0.7)[k]) / (2.0 * e)
            })
            .sum();
        assert!(d.abs() < 2e-3, "divergence {d} at {p:?}");
    }
}

#[test]
fn gpu_matches_cpu_in_flight_bounce_and_splash() {
    let Some((device, queue)) = gpu() else { return };
    let hf = ground();
    // Water covers the low half of the ground, a ball sits in the middle, turbulence is on.
    let cfg = IguazuConfig { water_y: 0.0, water_flow_xz: [0.2, 0.1], sphere_center: [0.2, 0.1, 0.2], sphere_radius: 0.25, curl_amplitude: 0.8, curl_frequency: 2.0, ..IguazuConfig::default() };
    let mut cpu = shower(5_000);
    let mut sys = IguazuSystem::new(&device, 5_000, 1).expect("system");
    sys.set_height_field(&device, &queue, &hf).expect("ground");
    sys.emit(&queue, &cpu);
    let steps = 40;
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let mut alive = 0;
    for s in 0..steps {
        let t = s as f32 / 120.0;
        sys.step(&queue, &mut enc, &cfg, 1.0 / 120.0, t);
        alive = step_cpu(&mut cpu, &cfg, Some(&hf), 1.0 / 120.0, t).alive.len();
    }
    queue.submit([enc.finish()]);
    assert_eq!(sys.read_live_count(&device, &queue) as usize, alive);
    let gpu = sys.read_particles(&device, &queue);
    // Rounding differs by a hair between chips and a bounce magnifies it, so compare the crowd:
    // nearly all particles agree to a tenth of a millimetre.
    let mut off: Vec<f32> = gpu
        .iter()
        .zip(&cpu)
        .map(|(a, b)| (0..3).map(|k| (a.pos_age[k] - b.pos_age[k]).powi(2)).sum::<f32>().sqrt())
        .collect();
    off.sort_by(f32::total_cmp);
    assert!(off[off.len() * 99 / 100] < 1e-4, "99% of particles within {} m", off[off.len() * 99 / 100]);
}

#[test]
fn gpu_resting_list_keeps_every_crumb() {
    let Some((device, queue)) = gpu() else { return };
    let (hf, cfg) = (ground(), resting());
    let mut sys = IguazuSystem::new(&device, 3_000, 3_000).expect("system");
    sys.set_height_field(&device, &queue, &hf).expect("ground");
    sys.emit(&queue, &shower(3_000));
    for s in 0..40 {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for k in 0..30 {
            sys.step(&queue, &mut enc, &cfg, 1.0 / 120.0, (s * 30 + k) as f32 / 120.0);
        }
        queue.submit([enc.finish()]);
    }
    assert_eq!(sys.read_live_count(&device, &queue), 0);
    let rested = sys.read_rested(&device, &queue);
    assert_eq!(rested.len(), 3_000);
    let mut seen: Vec<u32> = rested.iter().map(|r| r.color_seed[3] as u32).collect();
    seen.sort_unstable();
    assert!(seen.iter().enumerate().all(|(i, s)| i as u32 == *s), "every slot rests exactly once");
    for r in &rested {
        let [x, y, z, radius] = r.pos_radius;
        assert!((y - radius - hf.height_at(x, z)).abs() < 0.002);
    }
}

#[test]
fn the_resting_list_travels_to_the_cpu_without_waiting_and_loses_nobody() {
    let Some((device, queue)) = gpu() else { return };
    // a list far too short for everyone at once
    let mut sys = IguazuSystem::new(&device, 4_096, 128).unwrap();
    sys.set_height_field(&device, &queue, &ground()).unwrap();
    let first = sys.emit(&queue, &shower(3_000));
    let mut cargo = Cargo::new(4_096);
    assert!(cargo.load(first, 0..3_000u32).is_empty());
    let mut landed = Vec::new();
    for frame in 0..6_000u32 {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for k in 0..4 {
            sys.step(&queue, &mut enc, &resting(), 1.0 / 120.0, (frame * 4 + k) as f32 / 120.0);
        }
        sys.collect_rested(&device, &mut enc);
        queue.submit([enc.finish()]);
        landed.extend(cargo.unload(&sys.arrived(&device)).into_iter().map(|(_, id)| id));
        if landed.len() == 3_000 {
            break;
        }
    }
    assert_eq!(cargo.in_flight().count(), 0);
    landed.sort_unstable();
    assert!(landed.into_iter().eq(0..3_000), "every crumb arrives exactly once");
}

#[test]
fn bad_input_is_refused() {
    let Some((device, queue)) = gpu() else { return };
    assert!(IguazuSystem::new(&device, 0, 1).is_err());
    let mut sys = IguazuSystem::new(&device, 1, 1).expect("system");
    let hf = HeightField { width: 4, depth: 4, origin_xz: [0.0; 2], cell: 0.1, heights: vec![0.0; 15] };
    assert!(sys.set_height_field(&device, &queue, &hf).is_err());
}

#[test]
fn a_grain_shades_what_is_under_it_and_is_shaded_by_what_is_above_it() {
    let Some((device, queue)) = gpu() else { return };
    const N: u32 = 64;
    let target = |format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: N, height: N, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let read = |t: &wgpu::Texture, aspect| -> Vec<u8> {
        let row = N * 4;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row * N),
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect },
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } },
            t.size(),
        );
        queue.submit([enc.finish()]);
        read_buffer(&device, &queue, &buf, 0, u64::from(row * N))
    };
    let depth_format = wgpu::TextureFormat::Depth32Float;
    let sun_map = target(depth_format);
    let sun_view = sun_map.create_view(&Default::default());
    // Two still grains of 0.2 m, one 1 m above the other and 0.5 m to the side of the third.
    let mut sys = IguazuSystem::new(&device, 8, 8).expect("system");
    let grain = |x: f32, y: f32| Particle::new([x, y, 0.0], [0.0; 3], 60.0, [0.5; 3], 0.2);
    sys.emit(&queue, &[grain(-0.5, 1.5), grain(-0.5, 0.5), grain(0.5, 0.5)]);
    let mut enc = device.create_command_encoder(&Default::default());
    sys.step(&queue, &mut enc, &IguazuConfig { gravity: [0.0; 3], ..IguazuConfig::default() }, 1.0 / 1000.0, 0.0);
    // The sun stands overhead; its map covers 2 x 2 m, from 2 m up down to the ground.
    let sun = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -0.5, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]];
    let look = DrawSettings { sun_dir: [0.0, 1.0, 0.0], lumpiness: 0.0, ..DrawSettings::default() };
    let caster = SunCaster::new(&device, &sys, depth_format).expect("caster");
    caster.prepare(&queue, sun, &look);
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &sun_view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        caster.draw(&sys, &mut pass);
    }
    queue.submit([enc.finish()]);
    let raw = read(&sun_map, wgpu::TextureAspect::DepthOnly);
    let depth: &[f32] = bytemuck::cast_slice(&raw);
    let at = |x: f32| depth[(N / 2 * N) as usize + ((x * 0.5 + 0.5) * N as f32) as usize];
    assert!((at(-0.5) - 0.25).abs() < 0.01 && (at(0.5) - 0.75).abs() < 0.01, "{} {}", at(-0.5), at(0.5));
    let shaded = depth.iter().filter(|d| **d < 1.0).count() as f32 / (N * N) as f32 * 4.0;
    let discs = 2.0 * std::f32::consts::PI * 0.04;
    assert!((shaded - discs).abs() < 0.1 * discs, "{shaded} m2 of ground in shadow, two discs are {discs}");

    let mut draw = IguazuRenderer::new(&device, &sys, Look::Lit, wgpu::TextureFormat::Rgba8Unorm, depth_format).expect("renderer");
    let (color, depth) = (target(wgpu::TextureFormat::Rgba8Unorm), target(depth_format));
    let (cv, dv) = (color.create_view(&Default::default()), depth.create_view(&Default::default()));
    // Seen from the front, a little from above.
    let cam = Camera::look_at([0.0, 1.0, 3.0], [0.0, 1.0, 0.0], 60f32.to_radians(), 1.0, 0.1, 10.0);
    let mut shoot = |map: Option<SunMap<'_>>| {
        draw.set_sun_map(&device, &sys, map);
        draw.prepare(&queue, &cam, &look);
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &cv,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &dv,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            draw.draw_live(&sys, &mut pass);
        }
        queue.submit([enc.finish()]);
        let px = read(&color, wgpu::TextureAspect::All);
        // brightness on the upper half of a grain
        [(-0.5f32, 1.5f32), (-0.5, 0.5), (0.5, 0.5)].map(|(x, y)| {
            let s = N as f32 * 0.5 / (3.0 * 30f32.to_radians().tan());
            let (i, j) = ((N as f32 * 0.5 + x * s) as usize, (N as f32 * 0.5 - (y + 0.1 - 1.0) * s) as usize);
            i32::from(px[(j * N as usize + i) * 4])
        })
    };
    let open = shoot(None);
    let [top, below, beside] = shoot(Some(SunMap { depth: &sun_view, view_proj: sun }));
    assert!(open.iter().all(|c| *c > 60), "all three are sunlit without a map: {open:?}");
    assert!((top - open[0]).abs() <= 1 && (beside - open[2]).abs() <= 1, "no grain shades itself");
    assert!(below * 2 < open[1], "the lower grain is in the shadow of the upper one: {below} of {}", open[1]);
}

#[test]
fn only_the_ground_that_changed_is_sent_and_crumbs_land_on_it() {
    let Some((device, queue)) = gpu() else { return };
    let (mut hf, cfg) = (ground(), resting());
    let all = u64::from(hf.width * hf.depth * 4);
    let mut sys = IguazuSystem::new(&device, 4_096, 4_096).expect("system");
    assert_eq!(sys.set_height_field(&device, &queue, &hf), Ok(all));
    assert_eq!(sys.set_height_field(&device, &queue, &hf), Ok(0), "nothing new, nothing sent");
    // a mound of 9 x 7 cells across the seam between two bands
    for (z, x) in (28..35).flat_map(|z| (30..39).map(move |x| (z, x))) {
        hf.heights[z * 64 + x] += 0.08;
    }
    assert_eq!(sys.set_height_field(&device, &queue, &hf), Ok(9 * 7 * 4));
    // a pit in the far corner
    hf.heights[64 * 64 - 1] -= 0.05;
    assert_eq!(sys.set_height_field(&device, &queue, &hf), Ok(4));
    sys.emit(&queue, &shower(2_000));
    for s in 0..1_200u32 {
        let mut enc = device.create_command_encoder(&Default::default());
        sys.step(&queue, &mut enc, &cfg, 1.0 / 120.0, s as f32 / 120.0);
        queue.submit([enc.finish()]);
    }
    let rested = sys.read_rested(&device, &queue);
    assert_eq!(rested.len(), 2_000);
    let on_mound = |r: &&Rested| (0.0..0.2).contains(&r.pos_radius[0]) && (-0.1..0.05).contains(&r.pos_radius[2]);
    assert!(rested.iter().filter(on_mound).count() > 3, "some land on the mound");
    for r in &rested {
        let [x, y, z, radius] = r.pos_radius;
        let gap = y - radius - hf.height_at(x, z);
        assert!(gap.abs() < 0.002, "a crumb rests {gap} m off the ground at ({x}, {z})");
    }
}

#[test]
fn particles_draw_into_a_pass_with_reversed_depth() {
    let Some((device, queue)) = gpu() else { return };
    const N: u32 = 64;
    let target = |format| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: N, height: N, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    };
    let mut sys = IguazuSystem::new(&device, 16, 1).expect("system");
    sys.emit(&queue, &[Particle::new([0.0, 1.0, 0.0], [0.0; 3], 60.0, [0.9, 0.9, 0.9], 0.3)]);
    let mut enc = device.create_command_encoder(&Default::default());
    sys.step(&queue, &mut enc, &IguazuConfig { gravity: [0.0; 3], drag: 0.0, ..IguazuConfig::default() }, 0.0, 0.0);
    queue.submit([enc.finish()]);
    let normal = Camera::look_at([0.0, 1.0, 3.0], [0.0, 1.0, 0.0], 60f32.to_radians(), 1.0, 0.1, 10.0);
    // the same camera with reversed depth: z' = w - z, so near is 1 and far is 0
    let mut reversed = normal;
    for c in &mut reversed.view_proj {
        c[2] = c[3] - c[2];
    }
    // the middle pixel after drawing with `order` into depth cleared to `clear`
    let centre = |order: DepthOrder, cam: &Camera, clear: f32| -> u8 {
        let look = IguazuRenderer::with_depth(&device, &sys, Look::Lit, wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Depth32Float, order).expect("renderer");
        look.prepare(&queue, cam, &DrawSettings::default());
        let (color, depth) = (target(wgpu::TextureFormat::Rgba8Unorm), target(wgpu::TextureFormat::Depth32Float));
        let (cv, dv) = (color.create_view(&Default::default()), depth.create_view(&Default::default()));
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &cv,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &dv,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            look.draw_live(&sys, &mut pass);
        }
        let row = N * 4;
        let buf = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: u64::from(row * N), usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &color, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } },
            color.size(),
        );
        queue.submit([enc.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        buf.slice(..).get_mapped_range().expect("mapped")[((N / 2 * N + N / 2) * 4) as usize]
    };
    assert!(centre(DepthOrder::Normal, &normal, 1.0) > 40, "normal depth draws as before");
    assert!(centre(DepthOrder::Reversed, &reversed, 0.0) > 40, "reversed depth draws");
    assert_eq!(centre(DepthOrder::Reversed, &reversed, 1.0), 0, "something nearer hides it");
    assert_eq!(centre(DepthOrder::Normal, &reversed, 0.0), 0, "a normal-depth pipeline sees nothing in a reversed pass (the old mismatch)");
}

// ---- small grains ----

/// A block of clumps `n` on a side, a little out of line.
fn heap(n: i32, spacing: f32) -> Vec<Clump> {
    let mut out = Vec::new();
    for k in 0..n * n * n {
        let p = [k % n, (k / n) % n, k / (n * n)];
        let off = |a: i32| 0.25 * ((k * a) as f32 * 0.618_034).fract() - 0.125;
        out.push(Clump {
            at: [0, 1, 2].map(|i| (p[i] as f32 - (n - 1) as f32 * 0.5 + off(7 + i as i32 * 4)) * spacing),
            spacing,
            velocity: [0.0, -0.1, 0.02],
            wet: 0.5,
            seed: 1000 + k as u32,
            spread: 1.0,
            ..Clump::default()
        });
    }
    out
}

/// Straight down on the origin from 1 m, `half` metres to each side.
fn above(half: f32, pixels: f32) -> GristEye {
    let k = 1.0 / half;
    // x right, z down the picture, w = depth below the eye
    GristEye { view_proj: [[k, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -1.0], [0.0, -k, 0.0, 0.0], [0.0, 0.0, 0.1, 1.0]], at: [0.0, 1.0, 0.0], pixels }
}

type Ground = Vec<([f32; 4], [u32; 4])>;
fn ground_up(dev: &wgpu::Device, queue: &wgpu::Queue, room: u32, clumps: &[Clump], eye: &GristEye, cfg: &GristConfig) -> Ground {
    let mut g = Grist::new(dev, 8192, room).expect("grist");
    assert_eq!(g.put(queue, clumps), clumps.len());
    let mut enc = dev.create_command_encoder(&Default::default());
    g.grind(queue, &mut enc, eye, cfg);
    queue.submit([enc.finish()]);
    let mut v = g.read(dev, queue);
    v.retain(|a| a.0[3] > 0.0); // the empty end of a chunk
    v.sort_by(|a, b| a.0.map(f32::to_bits).cmp(&b.0.map(f32::to_bits)));
    v
}

#[test]
fn small_grains_fill_the_outside_of_a_heap_and_leave_the_inside_whole() {
    let Some((dev, queue)) = gpu() else { return };
    let (heap, cfg) = (heap(12, 0.01), GristConfig { grain: 0.0005, pixels: 0.0, ..Default::default() });
    let g = ground_up(&dev, &queue, 1 << 20, &heap, &above(0.5, 4000.0), &cfg);
    let deep = |p: &[f32; 4]| p[..3].iter().all(|x| x.abs() < 0.035);
    let small = |p: &&([f32; 4], [u32; 4])| p.0[3] < 0.001;
    let (inside, all) = (g.iter().filter(small).filter(|g| deep(&g.0)).count(), g.iter().filter(small).count());
    assert!(all > 100_000, "{all} small grains");
    // the core is a fifth of the heap's room
    assert!(inside * 50 < all, "{inside} of {all} small grains lie where nobody sees them");
    for (p, _) in &g {
        assert!(p[..3].iter().all(|x| x.abs() < 0.06 + 0.008), "a grain at {p:?} left the heap");
    }
}

#[test]
fn small_grains_stay_put_when_the_clumps_change_places_in_the_list() {
    let Some((dev, queue)) = gpu() else { return };
    let (mut heap, eye, cfg) = (heap(6, 0.01), above(0.5, 4000.0), GristConfig::default());
    let a = ground_up(&dev, &queue, 1 << 20, &heap, &eye, &cfg);
    heap.reverse();
    let b = ground_up(&dev, &queue, 1 << 20, &heap, &eye, &cfg);
    assert_eq!(a.len(), b.len());
    // sums run in another order, so the last bits differ: compare by cells of a tenth of a grain
    let far = a.iter().zip(&b).map(|(a, b)| (a.0[0] - b.0[0]).abs()).fold(0.0, f32::max);
    assert!(far < 2e-6, "a grain moved by {far} m");
}

#[test]
fn small_grains_get_fewer_and_larger_far_away_and_when_room_runs_out() {
    let Some((dev, queue)) = gpu() else { return };
    let heap = heap(8, 0.01);
    let cover = |g: &Ground| g.iter().filter(|g| g.0[3] < 0.0024).map(|g| f64::from(g.0[3]).powi(2)).sum::<f64>();
    let cfg = GristConfig::default();
    let near = ground_up(&dev, &queue, 1 << 20, &heap, &above(0.5, 4000.0), &cfg);
    let far = ground_up(&dev, &queue, 1 << 20, &heap, &above(0.5, 500.0), &cfg);
    let tight = ground_up(&dev, &queue, 1 << 15, &heap, &above(0.5, 4000.0), &cfg);
    assert!(far.len() * 3 < near.len(), "{} far, {} near", far.len(), near.len());
    assert!(tight.len() <= 1 << 15 && tight.len() > 1 << 13, "{} where 32768 fit", tight.len());
    for (name, g) in [("far", &far), ("tight", &tight)] {
        let k = cover(g) / cover(&near);
        assert!((0.75..1.25).contains(&k), "{name}: the grains cover {k} of what they did");
    }
}

#[test]
fn small_grains_of_a_fast_stream_draw_out_along_their_way() {
    let Some((dev, queue)) = gpu() else { return };
    let tall = |speed: f32| {
        let one = Clump { spacing: 0.01, velocity: [0.0, -speed, 0.0], seed: 3, spread: 1.0, ..Clump::default() };
        let g = ground_up(&dev, &queue, 1 << 16, &[one], &above(0.5, 4000.0), &GristConfig::default());
        [1, 0].map(|k| g.iter().map(|g| g.0[k].abs()).fold(0.0, f32::max))
    };
    let (slow, fast) = (tall(0.0), tall(3.0));
    assert!(fast[0] > slow[0] * 2.0, "{} m tall at 3 m/s, {} m at rest", fast[0], slow[0]);
    assert!((fast[1] - slow[1]).abs() < 1e-6, "it only grows along its way");
}

#[test]
fn small_grains_out_of_the_picture_are_not_made() {
    let Some((dev, queue)) = gpu() else { return };
    let mut heap = heap(6, 0.01);
    heap.iter_mut().for_each(|c| c.at[0] += 3.0);
    assert!(ground_up(&dev, &queue, 1 << 20, &heap, &above(0.5, 4000.0), &GristConfig::default()).is_empty());
    assert!(ground_up(&dev, &queue, 1 << 20, &[], &above(0.5, 4000.0), &GristConfig::default()).is_empty());
}
