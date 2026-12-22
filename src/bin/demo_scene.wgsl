// SPDX-License-Identifier: MPL-2.0
// Demo scenery: ground, rock and water with procedural detail, a sky, and a tone-mapping pass.
struct View { view_proj: mat4x4f, sun: vec4f, sun_col: vec4f, sky: vec4f, fog: vec4f, eye: vec4f, right: vec4f, up: vec4f };
@group(0) @binding(0) var<uniform> v: View;
struct VsOut { @builtin(position) clip: vec4f, @location(0) n: vec3f, @location(1) c: vec3f, @location(2) w: vec3f, @location(3) sm: vec2f };

fn h3(p: vec3f) -> f32 {
    let q = fract(p * vec3f(0.1031, 0.1030, 0.0973));
    let r = q + dot(q, q.yzx + 33.33);
    return fract((r.x + r.y) * r.z);
}
fn vnoise(p: vec3f) -> f32 {
    let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(h3(i), h3(i + vec3f(1, 0, 0)), u.x), mix(h3(i + vec3f(0, 1, 0)), h3(i + vec3f(1, 1, 0)), u.x), u.y),
               mix(mix(h3(i + vec3f(0, 0, 1)), h3(i + vec3f(1, 0, 1)), u.x), mix(h3(i + vec3f(0, 1, 1)), h3(i + vec3f(1, 1, 1)), u.x), u.y), u.z);
}
fn fbm(p0: vec3f) -> f32 {
    var p = p0; var a = 0.5; var s = 0.0;
    for (var k = 0; k < 5; k++) { s += a * vnoise(p); p = p * 2.03 + 7.1; a *= 0.5; }
    return s;
}

@vertex fn vs(@location(0) p: vec3f, @location(1) n: vec3f, @location(2) c: vec3f, @location(3) sm: vec2f) -> VsOut {
    var o: VsOut; o.clip = v.view_proj * vec4f(p, 1.0); o.n = n; o.c = c; o.w = p; o.sm = sm; return o;
}

fn sky(d: vec3f) -> vec3f {
    let h = max(d.y, 0.0);
    var c = mix(v.fog.rgb, v.sky.rgb, pow(h, 0.45));
    let cl = smoothstep(0.48, 0.75, fbm(vec3f(d.x / (h + 0.25) * 1.6, 3.0, d.z / (h + 0.25) * 1.6)));
    c = mix(c, v.sun_col.rgb * 0.42 + v.sky.rgb * 0.4, cl * smoothstep(0.0, 0.25, h) * 0.8);
    return c;
}

@fragment fn fs(i: VsOut) -> @location(0) vec4f {
    let mat = i.sm.y;
    let l = normalize(v.sun.xyz);
    let ray = normalize(i.w - v.eye.xyz);
    var n = normalize(i.n);
    var rgb: vec3f;
    if (mat > 0.5) {
        // Water: ripples, sky reflection, foam near the falls (c.x = foam 0..1).
        let t = v.sun.w;
        let q = vec3f(i.w.x * 5.0, t * 0.9, i.w.z * 5.0 - t * 1.4);
        let e = 0.15;
        let b = fbm(q);
        n = normalize(vec3f(b - fbm(q + vec3f(e, 0, 0)), 0.55, b - fbm(q + vec3f(0, 0, e))));
        let fres = 0.03 + 0.97 * pow(1.0 - max(dot(-ray, n), 0.0), 5.0);
        var r = reflect(ray, n); r.y = abs(r.y);
        let deep = vec3f(0.010, 0.050, 0.045);
        rgb = mix(deep * (0.5 + 1.2 * i.sm.x), sky(r) * 0.7, fres);
        rgb += v.sun_col.rgb * pow(max(dot(r, l), 0.0), 220.0) * 2.0 * i.sm.x;
        let lace = smoothstep(0.62 - 0.5 * i.c.x, 0.80 - 0.4 * i.c.x, fbm(q * 1.7) + 0.35 * i.c.x);
        rgb = mix(rgb, vec3f(0.62, 0.68, 0.70) * (0.35 + 0.8 * i.sm.x), lace * i.c.x);
    } else {
        // Rock and ground: colour and bump from noise at three sizes, moss on flat tops.
        let k = i.c.x * 0.0 + 1.0;
        let e = 0.02 * k;
        let s = vec3f(1.0, 2.6, 1.0) * v.up.w;
        let f0 = fbm(i.w * s * 3.0);
        let g = vec3f(fbm((i.w + vec3f(e, 0, 0)) * s * 3.0), fbm((i.w + vec3f(0, e, 0)) * s * 3.0), fbm((i.w + vec3f(0, 0, e)) * s * 3.0)) - f0;
        n = normalize(n - (g - n * dot(g, n)) / e * 0.16 / v.up.w);
        let strata = 0.7 + 0.6 * fbm(i.w * vec3f(0.7, 9.0, 0.7) * v.up.w);
        var alb = i.c * strata * (0.55 + 0.9 * f0);
        let flat_ = smoothstep(0.55, 0.95, normalize(i.n).y + (f0 - 0.5) * 1.6);
        let moss = mix(vec3f(0.018, 0.048, 0.008), vec3f(0.060, 0.115, 0.018), fbm(i.w * 14.0 * v.up.w));
        alb = mix(alb, moss, flat_ * v.right.w);
        // Wet band above the pool: darker and shinier.
        let wet = (1.0 - smoothstep(0.02, 0.35, i.w.y)) * v.sky.w;
        alb *= 1.0 - 0.55 * wet;
        let d = max(dot(n, l), 0.0) * i.sm.x;
        let ao = 0.35 + 0.65 * smoothstep(0.25, 0.6, f0);
        rgb = alb * (v.sun_col.rgb * d + mix(vec3f(0.10, 0.09, 0.07), v.sky.rgb * 1.1, n.y * 0.5 + 0.5) * ao);
        let hv = normalize(l - ray);
        rgb += v.sun_col.rgb * pow(max(dot(n, hv), 0.0), 28.0) * (0.015 + 0.05 * wet) * i.sm.x;
    }
    let f = 1.0 - exp(-distance(i.w, v.eye.xyz) * v.fog.w);
    return vec4f(mix(rgb, v.fog.rgb, f), 1.0);
}

struct Full { @builtin(position) clip: vec4f, @location(0) uv: vec2f };
@vertex fn vs_full(@builtin(vertex_index) i: u32) -> Full {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    var o: Full; o.clip = vec4f(p, 1.0, 1.0); o.uv = p; return o;
}
@fragment fn fs_sky(i: Full) -> @location(0) vec4f {
    let fwd = cross(v.up.xyz, v.right.xyz);
    let d = normalize(fwd + v.right.xyz * i.uv.x * v.eye.w * v.sun_col.w + v.up.xyz * i.uv.y * v.eye.w);
    return vec4f(sky(d), 1.0);
}

@group(0) @binding(1) var hdr: texture_2d<f32>;
@fragment fn fs_tone(i: Full) -> @location(0) vec4f {
    let c = textureLoad(hdr, vec2i(i.clip.xy), 0).rgb;
    // Filmic curve (Narkowicz fit), slight vignette.
    let x = c * (1.05 - 0.16 * dot(i.uv, i.uv));
    return vec4f(clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0)), 1.0);
}
