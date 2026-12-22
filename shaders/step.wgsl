// SPDX-License-Identifier: MPL-2.0
// Iguazu particle step: curl-noise turbulence, gravity, drag, sphere / water / plane / height-field
// collisions, rest detection, and atomic compaction of live particles into indirect draw args.

struct Particle {
    pos_age: vec4f,      // xyz position (m), w age (s)
    vel_life: vec4f,     // xyz velocity (m/s), w lifetime (s); <= 0 means dead
    color_size: vec4f,   // rgb colour (linear), w radius (m)
};

struct Params {
    gravity_drag: vec4f,     // xyz gravity, w linear drag (1/s)
    curl_time: vec4f,        // curl amplitude, curl frequency, dt, time
    floor_bounce: vec4f,     // floor y, restitution, friction, water y
    water: vec4f,            // flow x, flow z, splash boost, -
    sphere: vec4f,           // centre xyz, radius (<= 0 off)
    hf: vec4f,               // origin x, origin z, cell size (m), enabled (> 0.5)
    rest: vec4f,             // rest speed (m/s), min age (s), -, -
    counts: vec4u,           // capacity, rest capacity, hf width, hf height
};

struct DrawArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

struct Rested {
    pos_radius: vec4f,
    color_seed: vec4f,
};

@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> alive: array<u32>;
@group(0) @binding(3) var<storage, read_write> args: DrawArgs;
@group(0) @binding(4) var<storage, read_write> rested: array<Rested>;
@group(0) @binding(5) var<storage, read_write> rested_count: atomic<u32>;
@group(0) @binding(6) var height: texture_2d<f32>;

// Divergence-free curl noise: curl of an analytic vector potential, so the flow neither
// sources nor sinks particles.
fn curl_noise(pos: vec3f, freq: f32, t: f32) -> vec3f {
    let q = pos * freq + vec3f(0.37 * t, -0.29 * t, 0.43 * t);
    let sx = sin(q.x); let cx = cos(q.x);
    let sy = sin(q.y); let cy = cos(q.y);
    let sz = sin(q.z); let cz = cos(q.z);
    let s_xy = sin(1.7 * q.x - 0.8 * q.y);
    let s_yz = sin(1.7 * q.y - 0.8 * q.z);
    let s_zx = sin(1.7 * q.z - 0.8 * q.x);
    let dzy = -sx * sy + 0.4 * s_xy;
    let dyz = cz * cx - 0.85 * s_zx;
    let dxz = -sy * sz + 0.4 * s_yz;
    let dzx = cx * cy - 0.85 * s_xy;
    let dyx = -sz * sx + 0.4 * s_zx;
    let dxy = cy * cz - 0.85 * s_yz;
    return vec3f(dzy - dyz, dxz - dzx, dyx - dxy);
}

fn hf_texel(i: i32, j: i32) -> f32 {
    let w = i32(u.counts.z); let h = i32(u.counts.w);
    return textureLoad(height, vec2i(clamp(i, 0, w - 1), clamp(j, 0, h - 1)), 0).r;
}

// Bilinear ground height at (x, z) in metres.
fn ground_height(x: f32, z: f32) -> f32 {
    let gx = (x - u.hf.x) / u.hf.z;
    let gz = (z - u.hf.y) / u.hf.z;
    let i = i32(floor(gx)); let j = i32(floor(gz));
    let fx = gx - f32(i); let fz = gz - f32(j);
    let a = mix(hf_texel(i, j), hf_texel(i + 1, j), fx);
    let b = mix(hf_texel(i, j + 1), hf_texel(i + 1, j + 1), fx);
    return mix(a, b, fz);
}

fn ground_normal(x: f32, z: f32) -> vec3f {
    let e = u.hf.z;
    let dx = ground_height(x + e, z) - ground_height(x - e, z);
    let dz = ground_height(x, z + e) - ground_height(x, z - e);
    return normalize(vec3f(-dx, 2.0 * e, -dz));
}

fn hash(x: u32) -> f32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return f32(((h >> 22u) ^ h) >> 8u) / 16777216.0;
}

fn bounce(vel: vec3f, n: vec3f, restitution: f32, friction: f32) -> vec3f {
    let vn = dot(vel, n);
    if (vn >= 0.0) { return vel; }
    let v_n = n * vn;
    let v_t = vel - v_n;
    return v_t * max(0.0, 1.0 - friction) - v_n * restitution;
}

@compute @workgroup_size(64)
fn cs_step(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
    let idx = gid.x + gid.y * nwg.x * 64u;
    if (idx >= u.counts.x) { return; }
    var p = particles[idx];
    let age = p.pos_age.w;
    let life = p.vel_life.w;
    if (life <= 0.0 || age >= life) { return; }
    let dt = u.curl_time.z;
    let new_age = age + dt;
    if (new_age >= life) {
        p.pos_age.w = life;
        particles[idx] = p;
        return;
    }
    let restitution = u.floor_bounce.y;
    let friction = u.floor_bounce.z;
    let radius = max(p.color_size.w, 0.0005);

    var pos = p.pos_age.xyz;
    var vel = p.vel_life.xyz;
    vel = vel + (u.gravity_drag.xyz + curl_noise(pos, u.curl_time.y, u.curl_time.w) * u.curl_time.x) * dt;
    vel = vel * max(0.0, 1.0 - u.gravity_drag.w * dt);
    pos = pos + vel * dt;

    var contact = false;
    // Sphere obstacle.
    if (u.sphere.w > 0.0) {
        let d = pos - u.sphere.xyz;
        let dist = length(d);
        let min_d = u.sphere.w + radius;
        if (dist < min_d) {
            var n = vec3f(0.0, 1.0, 0.0);
            if (dist > 1e-5) { n = d / dist; }
            pos = u.sphere.xyz + n * min_d;
            vel = bounce(vel, n, restitution, friction);
            contact = true;
        }
    }
    // Water surface: splash up and drift with the flow.
    let water_y = u.floor_bounce.w;
    if (water_y > u.floor_bounce.x - 100.0 && pos.y < water_y) {
        pos.y = water_y;
        if (vel.y < 0.0) {
            // Each particle's own share of the kick: a few jump high, most stay low.
            let share = hash(idx);
            let kick = u.water.z * 3.0 * share * share;
            let turn = 6.2831853 * hash(idx ^ 0x5bd1e995u);
            vel.y = -vel.y * restitution * share + kick;
            vel.x = vel.x + cos(turn) * kick * 0.5;
            vel.z = vel.z + sin(turn) * kick * 0.5;
        }
        let damp = max(0.0, 1.0 - 0.25 * friction);
        vel.x = vel.x * damp + u.water.x * 0.25;
        vel.z = vel.z * damp + u.water.y * 0.25;
    }
    // Uneven ground (height field).
    if (u.hf.w > 0.5) {
        let g = ground_height(pos.x, pos.z);
        if (pos.y - radius < g) {
            // Push out along the surface, not straight up, so a cliff face stays a cliff face.
            let n = ground_normal(pos.x, pos.z);
            pos = pos + n * ((g + radius - pos.y) * n.y);
            vel = bounce(vel, n, restitution, friction);
            contact = true;
        }
    }
    // Flat floor.
    if (pos.y - radius < u.floor_bounce.x) {
        pos.y = u.floor_bounce.x + radius;
        vel = bounce(vel, vec3f(0.0, 1.0, 0.0), restitution, friction);
        contact = true;
    }

    // Came to rest: hand the particle back as a resting record and free its slot.
    if (contact && u.rest.x > 0.0 && new_age >= u.rest.y && length(vel) < u.rest.x) {
        // Claim a resting slot without ever counting past the list's capacity.
        var slot = atomicLoad(&rested_count);
        loop {
            if (slot >= u.counts.y) { break; }
            let r = atomicCompareExchangeWeak(&rested_count, slot, slot + 1u);
            if (r.exchanged) {
                rested[slot] = Rested(vec4f(pos, radius), vec4f(p.color_size.rgb, f32(idx)));
                p.pos_age = vec4f(pos, new_age);
                p.vel_life = vec4f(0.0, 0.0, 0.0, 0.0);
                particles[idx] = p;
                return;
            }
            slot = r.old_value;
        }
    }

    p.pos_age = vec4f(pos, new_age);
    p.vel_life = vec4f(vel, life);
    particles[idx] = p;
    let s = atomicAdd(&args.instance_count, 1u);
    alive[s] = idx;
}
