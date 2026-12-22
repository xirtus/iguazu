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
