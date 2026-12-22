// SPDX-License-Identifier: MPL-2.0
//! CPU reference of the GPU step (same order of operations), for tests and tools.

use crate::{HeightField, IguazuConfig, Particle, Rested};

/// Divergence-free curl noise, identical to the shader.
#[must_use]
pub fn curl_noise(pos: [f32; 3], freq: f32, t: f32) -> [f32; 3] {
    let q = [pos[0] * freq + 0.37 * t, pos[1] * freq - 0.29 * t, pos[2] * freq + 0.43 * t];
    let (sx, cx, sy, cy, sz, cz) = (q[0].sin(), q[0].cos(), q[1].sin(), q[1].cos(), q[2].sin(), q[2].cos());
    let s_xy = (1.7 * q[0] - 0.8 * q[1]).sin();
    let s_yz = (1.7 * q[1] - 0.8 * q[2]).sin();
    let s_zx = (1.7 * q[2] - 0.8 * q[0]).sin();
    let dzy = -sx * sy + 0.4 * s_xy;
    let dyz = cz * cx - 0.85 * s_zx;
    let dxz = -sy * sz + 0.4 * s_yz;
    let dzx = cx * cy - 0.85 * s_xy;
    let dyx = -sz * sx + 0.4 * s_zx;
    let dxy = cy * cz - 0.85 * s_yz;
    [dzy - dyz, dxz - dzx, dyx - dxy]
}

/// Result of [`step_cpu`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CpuStep {
    /// Slots drawn this step, in slot order (the GPU's order is arbitrary).
    pub alive: Vec<u32>,
    /// Particles that came to rest this step, in slot order.
    pub rested: Vec<Rested>,
}

/// The shader's per-slot random number, 0..1.
fn hash(x: u32) -> f32 {
    let h = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    (((h >> 22) ^ h) >> 8) as f32 / 16_777_216.0
}

fn bounce(v: [f32; 3], n: [f32; 3], restitution: f32, friction: f32) -> [f32; 3] {
    let vn = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
    if vn >= 0.0 {
        return v;
    }
    let vnv = [n[0] * vn, n[1] * vn, n[2] * vn];
    let vt = [v[0] - vnv[0], v[1] - vnv[1], v[2] - vnv[2]];
    let k = (1.0 - friction).max(0.0);
    [vt[0] * k - vnv[0] * restitution, vt[1] * k - vnv[1] * restitution, vt[2] * k - vnv[2] * restitution]
}

fn ground_normal(hf: &HeightField, x: f32, z: f32) -> [f32; 3] {
    let e = hf.cell;
    let dx = hf.height_at(x + e, z) - hf.height_at(x - e, z);
    let dz = hf.height_at(x, z + e) - hf.height_at(x, z - e);
    let n = [-dx, 2.0 * e, -dz];
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    [n[0] / l, n[1] / l, n[2] / l]
}

/// Advances `particles` in place by `dt`, like one GPU [`crate::IguazuSystem::step`] with an
/// unlimited resting list.
pub fn step_cpu(particles: &mut [Particle], cfg: &IguazuConfig, hf: Option<&HeightField>, dt: f32, time: f32) -> CpuStep {
    let mut out = CpuStep::default();
    let (res, fr) = (cfg.restitution.clamp(0.0, 1.0), cfg.friction.clamp(0.0, 1.0));
    for (idx, p) in particles.iter_mut().enumerate() {
        let (age, life) = (p.pos_age[3], p.vel_life[3]);
        if life <= 0.0 || age >= life {
            continue;
        }
        let new_age = age + dt;
        if new_age >= life {
            p.pos_age[3] = life;
            continue;
        }
        let radius = p.color_size[3].max(0.0005);
        let mut pos = [p.pos_age[0], p.pos_age[1], p.pos_age[2]];
        let mut vel = [p.vel_life[0], p.vel_life[1], p.vel_life[2]];
        let c = curl_noise(pos, cfg.curl_frequency, time);
        for k in 0..3 {
            vel[k] += (cfg.gravity[k] + c[k] * cfg.curl_amplitude) * dt;
        }
        let damp = (1.0 - cfg.drag.max(0.0) * dt).max(0.0);
        for k in 0..3 {
            vel[k] *= damp;
            pos[k] += vel[k] * dt;
        }
        let mut contact = false;
        if cfg.sphere_radius > 0.0 {
            let d = [pos[0] - cfg.sphere_center[0], pos[1] - cfg.sphere_center[1], pos[2] - cfg.sphere_center[2]];
            let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let min_d = cfg.sphere_radius + radius;
            if dist < min_d {
                let n = if dist > 1e-5 { [d[0] / dist, d[1] / dist, d[2] / dist] } else { [0.0, 1.0, 0.0] };
                for k in 0..3 {
                    pos[k] = cfg.sphere_center[k] + n[k] * min_d;
                }
                vel = bounce(vel, n, res, fr);
                contact = true;
            }
        }
        if cfg.water_y > cfg.floor_y - 100.0 && pos[1] < cfg.water_y {
            pos[1] = cfg.water_y;
            if vel[1] < 0.0 {
                let share = hash(idx as u32);
                let kick = cfg.splash_boost.max(0.0) * 3.0 * share * share;
                let turn = std::f32::consts::TAU * hash(idx as u32 ^ 0x5bd1_e995);
                vel[1] = -vel[1] * res * share + kick;
                vel[0] += turn.cos() * kick * 0.5;
                vel[2] += turn.sin() * kick * 0.5;
            }
            let wd = (1.0 - 0.25 * fr).max(0.0);
            vel[0] = vel[0] * wd + cfg.water_flow_xz[0] * 0.25;
            vel[2] = vel[2] * wd + cfg.water_flow_xz[1] * 0.25;
        }
        if let Some(h) = hf {
            let g = h.height_at(pos[0], pos[2]);
            if pos[1] - radius < g {
                let n = ground_normal(h, pos[0], pos[2]);
                let push = (g + radius - pos[1]) * n[1];
                for k in 0..3 {
                    pos[k] += n[k] * push;
                }
                vel = bounce(vel, n, res, fr);
                contact = true;
            }
        }
        if pos[1] - radius < cfg.floor_y {
            pos[1] = cfg.floor_y + radius;
            vel = bounce(vel, [0.0, 1.0, 0.0], res, fr);
            contact = true;
        }
        let speed = (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]).sqrt();
        if contact && cfg.rest_speed > 0.0 && new_age >= cfg.rest_min_age && speed < cfg.rest_speed {
            out.rested.push(Rested {
                pos_radius: [pos[0], pos[1], pos[2], radius],
                color_seed: [p.color_size[0], p.color_size[1], p.color_size[2], idx as f32],
            });
            p.pos_age = [pos[0], pos[1], pos[2], new_age];
            p.vel_life = [0.0; 4];
            continue;
        }
        p.pos_age = [pos[0], pos[1], pos[2], new_age];
        p.vel_life = [vel[0], vel[1], vel[2], life];
        out.alive.push(idx as u32);
    }
    out
}
