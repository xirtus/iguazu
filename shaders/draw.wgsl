// SPDX-License-Identifier: MPL-2.0
// Iguazu billboards: one camera-facing quad per live particle (instance = slot in the live
// list). `fs_lit` shades each quad as a small lumpy sphere (crumbs, droplets, pebbles);
// `fs_glow` is a soft additive disc (sparks, embers, spray).

struct Particle { pos_age: vec4f, vel_life: vec4f, color_size: vec4f };

struct View {
    view_proj: mat4x4f,
    cam_right: vec4f,       // xyz camera right, w = size scale
    cam_up: vec4f,          // xyz camera up, w = lumpiness 0..1
    sun_dir: vec4f,         // xyz towards the sun, w = motion blur (s)
    sun_color: vec4f,       // rgb, w = opacity
    sky_color: vec4f,
    ground_color: vec4f,
    eye: vec4f,             // xyz camera, w = rainbow strength
    sun_vp: mat4x4f,        // world to the sun's shadow map
    sun_map: vec4f,         // x = 1 if there is one
    soft: vec4f,            // x = 1 with a scene depth, y/z: distance = z / (d + y), w = fade (m)
};

@group(0) @binding(0) var<uniform> v: View;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> alive: array<u32>;
@group(0) @binding(3) var<storage, read> rested: array<vec4f>;   // pos_radius, color_seed pairs
@group(0) @binding(4) var sun_depth: texture_depth_2d;
@group(0) @binding(5) var sun_cmp: sampler_comparison;
@group(0) @binding(6) var scene_depth: texture_depth_2d;

// Soft particles: 0 where the quad touches the scene behind it, 1 a `soft.w` metres in front.
fn soft_fade(frag: vec4f) -> f32 {
    if (v.soft.x == 0.0) { return 1.0; }
    let d = textureLoad(scene_depth, vec2i(frag.xy), 0);
    let scene = v.soft.z / max(d + v.soft.y, 1e-9);
    let me = v.soft.z / max(frag.z + v.soft.y, 1e-9);
    return clamp((scene - me) / v.soft.w, 0.0, 1.0);
}

struct VsOut {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec3f,
    @location(2) @interpolate(flat) seed: u32,
    @location(3) fade: f32,
    @location(4) world: vec3f,
    @location(5) @interpolate(flat) light: f32,         // share of the sun that reaches it
};

const CORNERS = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
                                vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));

// Corner of a camera-facing quad, stretched along `vel` (m/s) for motion blur.
// w = how much the stretching thins the particle out.
fn corner(center: vec3f, radius: f32, vel: vec3f, vi: u32) -> vec4f {
    let c = CORNERS[vi];
    let r = radius * v.cam_right.w;
    var a = vec2f(1.0, 0.0);
    var half = r;
    let m = vec2f(dot(vel, v.cam_right.xyz), dot(vel, v.cam_up.xyz)) * v.sun_dir.w * 0.5;
    let l = length(m);
    if (l > 1e-5) { a = m / l; half = r + l; }
    let o = a * (c.x * half) + vec2f(-a.y, a.x) * (c.y * r);
    return vec4f(center + v.cam_right.xyz * o.x + v.cam_up.xyz * o.y, r / half);
}

// Share of the sun that reaches a particle: one look at the shadow map for all of it, from its
// sunny side, so that it never shades itself.
fn sunlight(center: vec3f, radius: f32) -> f32 {
    if (v.sun_map.x == 0.0) { return 1.0; }
    let q = v.sun_vp * vec4f(center + normalize(v.sun_dir.xyz) * radius * v.cam_right.w * 1.5, 1.0);
    if (max(abs(q.x), abs(q.y)) >= 1.0 || q.z >= 1.0) { return 1.0; }
    let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
    let t = 1.5 / vec2f(textureDimensions(sun_depth));
    var lit = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let o = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
        lit += 0.25 * textureSampleCompareLevel(sun_depth, sun_cmp, uv + o * t, q.z);
    }
    return lit;
}

@vertex
fn vs_live(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let idx = alive[ii];
    let p = particles[idx];
    var o: VsOut;
    let w = corner(p.pos_age.xyz, p.color_size.w, p.vel_life.xyz, vi);
    o.world = w.xyz;
    o.clip = v.view_proj * vec4f(w.xyz, 1.0);
    o.uv = CORNERS[vi];
    o.color = p.color_size.rgb;
    o.seed = idx;
    let t = p.pos_age.w / max(p.vel_life.w, 1e-4);
    o.fade = (1.0 - smoothstep(0.6, 1.0, t)) * w.w;
    o.light = sunlight(p.pos_age.xyz, p.color_size.w);
    return o;
}

// Contact shadow of a resting particle: a flat quad on the ground, pushed away from the sun.
@vertex
fn vs_shadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let pr = rested[ii * 2u];
    let c = CORNERS[vi];
    let r = pr.w * v.cam_right.w;
    let l = normalize(v.sun_dir.xyz);
    let away = -l.xz / max(l.y, 0.25);
    let len = length(away);
    let a = select(vec2f(1.0, 0.0), away / max(len, 1e-4), len > 1e-4);
    // An ellipse from under the particle to the end of its shadow.
    let half = r * (1.25 + 0.5 * len);
    let xz = pr.xz + away * r * 0.5 + a * (c.x * half) + vec2f(-a.y, a.x) * (c.y * r * 1.25);
    var o: VsOut;
    o.world = vec3f(xz.x, pr.y - 0.75 * r, xz.y);
    o.clip = v.view_proj * vec4f(o.world + normalize(v.eye.xyz - o.world) * r * 0.9, 1.0);
    o.uv = c;
    o.color = vec3f(0.0);
    o.seed = 0u;
    o.fade = 1.0;
    o.light = sunlight(pr.xyz, pr.w);       // no sun, no shadow
    return o;
}

@fragment
fn fs_shadow(i: VsOut) -> @location(0) vec4f {
    let a = 1.0 - smoothstep(0.25, 1.0, length(i.uv));
    return vec4f(0.0, 0.0, 0.0, a * 0.72 * i.light);
}

@vertex
fn vs_rested(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let pr = rested[ii * 2u];
    let cs = rested[ii * 2u + 1u];
    var o: VsOut;
    let w = corner(pr.xyz, pr.w, vec3f(0.0), vi);
    o.world = w.xyz;
    o.clip = v.view_proj * vec4f(w.xyz, 1.0);
    o.uv = CORNERS[vi];
    o.color = cs.rgb;
    o.seed = u32(cs.w);
    o.fade = 1.0;
    o.light = sunlight(pr.xyz, pr.w);
    return o;
}

// The same particles as the sun sees them, for its shadow map. `v` then holds the sun's view.
struct Cast { @builtin(position) clip: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) seed: u32 };

@vertex
fn vs_cast_live(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> Cast {
    let p = particles[alive[ii]];
    return Cast(v.view_proj * vec4f(corner(p.pos_age.xyz, p.color_size.w, vec3f(0.0), vi).xyz, 1.0), CORNERS[vi], alive[ii]);
}
@vertex
fn vs_cast_rested(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> Cast {
    let pr = rested[ii * 2u];
    return Cast(v.view_proj * vec4f(corner(pr.xyz, pr.w, vec3f(0.0), vi).xyz, 1.0), CORNERS[vi], u32(rested[ii * 2u + 1u].w));
}
@fragment
fn fs_cast(i: Cast) {
    let edge = outline(i.uv, i.seed);
    if (dot(i.uv, i.uv) > edge * edge) { discard; }
}

fn hash(x: u32) -> f32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return f32((h >> 22u) ^ h) / 4294967295.0;
}

// Lumpy outline: radius wobbles with angle, differently per particle.
fn outline(uv: vec2f, seed: u32) -> f32 {
    let ang = atan2(uv.y, uv.x);
    let s0 = hash(seed) * 6.283;
    return 1.0 - v.cam_up.w * (0.18 + 0.12 * sin(3.0 * ang + s0) + 0.08 * sin(5.0 * ang + 2.0 * s0));
}

@fragment
fn fs_lit(i: VsOut) -> @location(0) vec4f {
    let edge = outline(i.uv, i.seed);
    let r2 = dot(i.uv, i.uv);
    if (r2 > edge * edge) { discard; }
    let uv = i.uv / edge;
    let z = sqrt(max(1.0 - dot(uv, uv), 0.0));
    // Sphere normal in camera space -> world space.
    let fwd = cross(v.cam_right.xyz, v.cam_up.xyz);    // towards the camera
    let n = normalize(v.cam_right.xyz * uv.x + v.cam_up.xyz * uv.y + fwd * z);
    let l = normalize(v.sun_dir.xyz);
    let diff = max(dot(n, l), 0.0);
    let hemi = mix(v.ground_color.rgb, v.sky_color.rgb, n.y * 0.5 + 0.5);
    let grain = 0.85 + 0.3 * hash(i.seed * 7u + u32((uv.x + 2.0) * 9.0) * 13u + u32((uv.y + 2.0) * 9.0));
    let rgb = i.color * grain * (v.sun_color.rgb * diff * i.light + hemi * (0.55 + 0.45 * z));
    return vec4f(rgb, 1.0);
}

@fragment
fn fs_glow(i: VsOut) -> @location(0) vec4f {
    let r2 = dot(i.uv, i.uv);
    if (r2 > 1.0) { discard; }
    let a = (1.0 - r2) * (1.0 - r2) * i.fade * v.sun_color.w * soft_fade(i.clip);
    return vec4f(i.color * a, a);
}

// Dust and smoke: a puff that keeps growing as it ages, torn by noise and lit as a soft ball.
@vertex
fn vs_dust(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let idx = alive[ii];
    let p = particles[idx];
    let t = clamp(p.pos_age.w / max(p.vel_life.w, 1e-4), 0.0, 1.0);
    var o: VsOut;
    let w = corner(p.pos_age.xyz, p.color_size.w * (0.35 + 1.65 * sqrt(t)), vec3f(0.0), vi);
    o.world = w.xyz;
    o.clip = v.view_proj * vec4f(w.xyz, 1.0);
    o.uv = CORNERS[vi];
    o.color = p.color_size.rgb;
    o.seed = idx;
    o.light = sunlight(p.pos_age.xyz, p.color_size.w);
    o.fade = smoothstep(0.0, 0.04, t) * pow(1.0 - t, 1.6);
    return o;
}

fn cell(p: vec3i) -> f32 {
    return hash(u32(p.x) * 73856093u ^ u32(p.y) * 19349663u ^ u32(p.z) * 83492791u);
}

fn lumps(p: vec3f) -> f32 {
    let i = vec3i(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = mix(mix(cell(i), cell(i + vec3i(1, 0, 0)), u.x), mix(cell(i + vec3i(0, 1, 0)), cell(i + vec3i(1, 1, 0)), u.x), u.y);
    let j = i + vec3i(0, 0, 1);
    let b = mix(mix(cell(j), cell(j + vec3i(1, 0, 0)), u.x), mix(cell(j + vec3i(0, 1, 0)), cell(j + vec3i(1, 1, 0)), u.x), u.y);
    return mix(a, b, u.z);
}

@fragment
fn fs_dust(i: VsOut) -> @location(0) vec4f {
    let r2 = dot(i.uv, i.uv);
    if (r2 > 1.0) { discard; }
    let turn = hash(i.seed) * 6.283;
    let q = vec3f(i.uv.x * cos(turn) - i.uv.y * sin(turn), i.uv.x * sin(turn) + i.uv.y * cos(turn), hash(i.seed * 3u) * 40.0);
    let n = 0.55 * lumps(q * 2.2) + 0.3 * lumps(q * 4.7 + 7.0) + 0.15 * lumps(q * 10.3 + 3.0);
    let body = smoothstep(0.12, 0.75, (1.0 - r2) * (0.35 + 1.1 * n));
    let a = body * i.fade * v.sun_color.w * soft_fade(i.clip);
    let z = sqrt(max(1.0 - r2, 0.0));
    let fwd = cross(v.cam_right.xyz, v.cam_up.xyz);
    let bump = (n - 0.5) * 1.4;
    let nor = normalize(v.cam_right.xyz * (i.uv.x + bump) + v.cam_up.xyz * (i.uv.y + bump) + fwd * (z + 0.2));
    // puffs deep in the cloud get less sun; which ones is left to chance
    let deep = 0.25 + 0.75 * hash(i.seed * 11u);
    let lit = deep * smoothstep(-0.35, 0.95, dot(nor, normalize(v.sun_dir.xyz)));
    let hemi = mix(v.ground_color.rgb, v.sky_color.rgb, nor.y * 0.5 + 0.5);
    return vec4f(i.color * (v.sun_color.rgb * lit * i.light * 0.42 + hemi * 0.6) * a, a);
}

// Fire: a tongue that swells, tears from the top and cools from yellow to dark red. `aux` data
// travels in `light` (age 0..1).
@vertex
fn vs_flame(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let idx = alive[ii];
    let p = particles[idx];
    let t = clamp(p.pos_age.w / max(p.vel_life.w, 1e-4), 0.0, 1.0);
    var o: VsOut;
    let c = CORNERS[vi];
    let r = p.color_size.w * v.cam_right.w * (0.45 + 1.1 * sqrt(t));
    // upright, leaning with its motion
    let lean = p.vel_life.xyz * 0.12;
    let world = p.pos_age.xyz + v.cam_right.xyz * (c.x * r) + (vec3f(0.0, 1.0, 0.0) * r * 1.9 + lean * r) * (c.y + 0.6);
    o.world = world;
    // in front of what burns, so walls do not cut it in half
    o.clip = v.view_proj * vec4f(world + normalize(v.eye.xyz - world) * r, 1.0);
    o.uv = c;
    o.color = p.color_size.rgb;
    o.seed = idx;
    o.light = t;
    o.fade = smoothstep(0.0, 0.12, t) * (1.0 - smoothstep(0.55, 1.0, t));
    return o;
}

@fragment
fn fs_flame(i: VsOut) -> @location(0) vec4f {
    let t = i.light;
    let h = i.uv.y * 0.5 + 0.5;
    let q = vec3f(i.uv.x * 1.6, i.uv.y * 1.5 - t * 3.2, hash(i.seed) * 60.0 + t * 1.5);
    let n = 0.6 * lumps(q * 1.7) + 0.4 * lumps(q * 4.1 + 5.0);
    // wide at the foot, licked thin towards the tip
    let x = i.uv.x + (n - 0.5) * 0.7 * h;
    let body = 1.0 - (x * x) / max(1.5 * (1.0 - h) * (0.12 + h) * (0.55 + 0.45 * n), 0.004);
    let a = smoothstep(0.0, 0.8, body - (1.0 - n) * (0.35 + 0.9 * t) * (0.4 + h)) * smoothstep(0.0, 0.3, h) * i.fade * v.sun_color.w;
    if (a <= 0.002) { discard; }
    let core = clamp(a * 1.3 - 0.35 * h - 0.4 * t, 0.0, 1.0);
    let rgb = i.color * mix(vec3f(0.50, 0.075, 0.006), vec3f(1.35, 0.56, 0.10), core * core);
    // a little of what is behind it is lost in the soot
    return vec4f(rgb * a, a * 0.55);
}

// One rainbow band: `deg` from the point opposite the sun, peak at `at`, width `w`.
fn band(deg: f32, at: f32, w: f32) -> f32 {
    let x = (deg - at) / w;
    return exp(-x * x);
}

@fragment
fn fs_spray(i: VsOut) -> @location(0) vec4f {
    let r2 = dot(i.uv, i.uv);
    if (r2 > 1.0) { discard; }
    let a = (1.0 - r2) * (1.0 - r2) * i.fade * v.sun_color.w * soft_fade(i.clip);
    let l = normalize(v.sun_dir.xyz);
    let ray = normalize(i.world - v.eye.xyz);
    // Droplets throw most light forward: bright rims when looking towards the sun.
    let g = 0.6;
    let c = dot(ray, l);
    let forward = (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * c, 1.5);
    var rgb = i.color * (v.sun_color.rgb * i.light * (0.55 + 0.45 * forward) + v.sky_color.rgb);
    if (v.eye.w > 0.0) {
        // Primary bow at 40.6 (violet) to 42.4 (red) degrees, faint reversed one at 50 to 53.
        let deg = degrees(acos(clamp(-c, -1.0, 1.0)));
        let bow = vec3f(band(deg, 42.2, 0.75), band(deg, 41.4, 0.7), band(deg, 40.6, 0.75))
                + 0.35 * vec3f(band(deg, 50.6, 1.0), band(deg, 51.6, 1.0), band(deg, 52.8, 1.1))
                + vec3f(0.06) * (1.0 - smoothstep(39.0, 41.5, deg));
        rgb = rgb + bow * v.sun_color.rgb * v.eye.w * i.light;
    }
    return vec4f(rgb * a, a);
}
