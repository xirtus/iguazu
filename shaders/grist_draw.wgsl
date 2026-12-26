// SPDX-License-Identifier: MPL-2.0
// Put this in front of your own shader to read the grains that `Grist` makes. One instance is one
// grain; draw six corners each with `Grist::draw`.
struct GristIn { @location(0) at: vec4f, @location(1) packed: vec4u }
struct GristGrain {
    at: vec3f, radius: f32,
    velocity: vec3f,
    wet: f32,       // as given with the clump
    tone: f32,      // 0..1, its own for every grain and the same in every frame
    open: f32,      // 1 on the outside of the heap, towards 0 between other grains
    normal: vec3f,  // out of the heap
    heaped: f32,    // 0 a grain on its own, where `normal` means nothing, 1 part of a heap
}
fn grist_direction(p: u32) -> vec3f {
    let e = unpack2x16snorm(p); var n = vec3f(e, 1. - abs(e.x) - abs(e.y));
    if (n.z < 0.) { n = vec3f((1. - abs(n.yx)) * select(vec2f(-1.), vec2f(1.), n.xy >= vec2f(0.)), n.z); }
    return normalize(n);
}
fn grist_read(i: GristIn) -> GristGrain {
    let k = unpack4x8unorm(i.packed.w);
    return GristGrain(i.at.xyz, i.at.w, bitcast<f32>(i.packed.x) * grist_direction(i.packed.y), k.x, k.y, k.z, grist_direction(i.packed.z), k.w);
}
