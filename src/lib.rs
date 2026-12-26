// SPDX-License-Identifier: MPL-2.0
//! # Iguazu — GPU particles for wgpu
//!
//! * **Persistent GPU state.** [`IguazuSystem`] keeps up to `capacity` particles on the GPU.
//!   [`IguazuSystem::emit`] writes new particles into a ring; [`IguazuSystem::step`] advances
//!   them all in one compute dispatch and rebuilds the live list and the indirect draw
//!   arguments on the GPU, so dead particles cost nothing to draw.
//! * **Motion.** Gravity, linear drag and divergence-free curl-noise turbulence (the curl of an
//!   analytic vector potential, so the flow never piles particles up or drains them).
//! * **Collisions.** A sphere obstacle, a water surface that splashes particles up and carries
//!   them with its flow, a flat floor, and uneven ground given as a height field
//!   ([`HeightField`], an R32Float texture with an origin and a cell size).
//! * **Coming to rest.** A particle that touches something while moving slower than
//!   [`IguazuConfig::rest_speed`] is retired from the simulation and appended to a resting list
//!   ([`Rested`]): crumbs, pebbles and hail that stay where they landed. Read the list back with
//!   [`IguazuSystem::read_rested`] (to turn them into scenery) or draw it directly.
//! * **Drawing.** [`IguazuRenderer`] draws camera-facing quads with an indirect draw: `Lit`
//!   shades each as a small lumpy sphere (crumbs, droplets, gravel), `Glow` as a soft additive
//!   disc (sparks, embers), `Spray` as sunlit water droplets with an optional, physically placed
//!   rainbow. Moving particles can stretch along their path as motion blur.
//! * **Shadows.** [`SunCaster`] draws the particles into a sun shadow map of yours, and
//!   [`IguazuRenderer::set_sun_map`] lets the particles be shaded by it.
//! * **Small grains.** [`Grist`] draws up to a thousand fine grains in place of each clump of a
//!   coarse simulation (sand, soil, snow), on the GPU, for your own shader.
//! * **CPU reference.** [`step_cpu`] runs the same step on the CPU for tests and tools.
//!
//! Particle layout: 48 bytes ([`Particle`]), 100,000 particles = 4.8 MB.
//!
//! ```no_run
//! use iguazu::{Camera, DrawSettings, IguazuConfig, IguazuRenderer, IguazuSystem, Look, Particle};
//! # fn frame(device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder,
//! #          pass: &mut wgpu::RenderPass<'_>, camera: &Camera, time: f32,
//! #          color: wgpu::TextureFormat, depth: wgpu::TextureFormat) -> Result<(), iguazu::IguazuError> {
//! // Once: room for 100,000 moving particles and 50,000 resting ones.
//! let mut water = IguazuSystem::new(device, 100_000, 50_000)?;
//! let look = IguazuRenderer::new(device, &water, Look::Spray, color, depth)?;
//!
//! // Every frame: add some, move all, draw the live ones.
//! water.emit(queue, &[Particle::new([0.0, 2.0, 0.0], [0.0, 0.0, 1.0], 3.0, [0.4; 3], 0.01)]);
//! water.step(queue, encoder, &IguazuConfig { water_y: 0.0, ..Default::default() }, 1.0 / 60.0, time);
//! look.prepare(queue, camera, &DrawSettings { stretch: 0.03, rainbow: 1.0, ..Default::default() });
//! look.draw_live(&water, pass);
//! # Ok(()) }
//! ```

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

mod camera;
mod cargo;
mod cpu;
mod grist;
mod sun;
pub use camera::Camera;
pub use cargo::Cargo;
pub use cpu::{curl_noise, step_cpu, CpuStep};
pub use grist::{Clump, CLUMP_STRIDE, Grist, GristConfig, GristEye, GRIST_ATTRIBUTES, GRIST_STRIDE, GRIST_WGSL};
pub use sun::{SceneDepth, SunCaster, SunMap};

const STEP_WGSL: &str = include_str!("../shaders/step.wgsl");
const DRAW_WGSL: &str = include_str!("../shaders/draw.wgsl");
const WORKGROUP: u32 = 64;
/// Settings slots, so several steps recorded into one submit each keep their own settings.
const PARAM_SLOTS: u32 = 64;
const PARAM_STRIDE: u32 = 256;
/// Rows of a height field that are compared and sent together.
const HEIGHT_BAND: usize = 32;

/// One particle, 48 bytes. Alive while `vel_life[3] > 0` and `pos_age[3] < vel_life[3]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Particle {
    /// xyz position (m), w age (s).
    pub pos_age: [f32; 4],
    /// xyz velocity (m/s), w lifetime (s).
    pub vel_life: [f32; 4],
    /// rgb colour (linear), w radius (m).
    pub color_size: [f32; 4],
}

impl Particle {
    #[must_use]
    pub const fn new(position: [f32; 3], velocity: [f32; 3], lifetime: f32, color: [f32; 3], radius: f32) -> Self {
        Self {
            pos_age: [position[0], position[1], position[2], 0.0],
            vel_life: [velocity[0], velocity[1], velocity[2], lifetime],
            color_size: [color[0], color[1], color[2], radius],
        }
    }
    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.vel_life[3] > 0.0 && self.pos_age[3] < self.vel_life[3]
    }
}

/// A particle that came to rest. 32 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Rested {
    /// xyz position (m), w radius (m).
    pub pos_radius: [f32; 4],
    /// rgb colour, w = the particle's slot index (as f32), usable as a seed.
    pub color_seed: [f32; 4],
}

impl Rested {
    /// The slot the particle had while it was flying.
    #[must_use]
    pub fn slot(&self) -> u32 {
        self.color_seed[3] as u32
    }
}

/// Uneven ground as a grid of heights (metres), row-major, `width` x `depth` samples, sample
/// `(i, j)` at world `(origin_x + i * cell, origin_z + j * cell)`.
#[derive(Clone, Debug, PartialEq)]
pub struct HeightField {
    pub width: u32,
    pub depth: u32,
    pub origin_xz: [f32; 2],
    pub cell: f32,
    pub heights: Vec<f32>,
}

impl HeightField {
    /// Bilinear height at world `(x, z)`, clamped at the edges (same as the GPU).
    #[must_use]
    pub fn height_at(&self, x: f32, z: f32) -> f32 {
        let t = |i: i32, j: i32| {
            let i = i.clamp(0, self.width as i32 - 1) as usize;
            let j = j.clamp(0, self.depth as i32 - 1) as usize;
            self.heights[j * self.width as usize + i]
        };
        let gx = (x - self.origin_xz[0]) / self.cell;
        let gz = (z - self.origin_xz[1]) / self.cell;
        let (i, j) = (gx.floor() as i32, gz.floor() as i32);
        let (fx, fz) = (gx - i as f32, gz - j as f32);
        let a = t(i, j) + (t(i + 1, j) - t(i, j)) * fx;
        let b = t(i, j + 1) + (t(i + 1, j + 1) - t(i, j + 1)) * fx;
        a + (b - a) * fz
    }
}

/// Simulation settings for one step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IguazuConfig {
    pub gravity: [f32; 3],
    /// Linear air drag (1/s).
    pub drag: f32,
    /// Curl-noise acceleration amplitude (m/s²); 0 turns turbulence off.
    pub curl_amplitude: f32,
    /// Curl-noise spatial frequency (rad/m).
    pub curl_frequency: f32,
    /// Flat floor height (m); put it far below the scene to switch it off.
    pub floor_y: f32,
    pub restitution: f32,
    pub friction: f32,
    /// Water surface height (m); below `floor_y - 100` switches water off.
    pub water_y: f32,
    pub water_flow_xz: [f32; 2],
    /// Mean upward kick (m/s) when a falling particle hits the water. Each particle gets its own
    /// share and a sideways push, so a splash spreads instead of rising as a sheet.
    pub splash_boost: f32,
    pub sphere_center: [f32; 3],
    /// Sphere obstacle radius (m); <= 0 switches it off.
    pub sphere_radius: f32,
    /// Particles touching something slower than this (m/s) come to rest; 0 switches it off.
    pub rest_speed: f32,
    /// Particles younger than this (s) never come to rest (lets fresh throws leave the ground).
    pub rest_min_age: f32,
}

impl Default for IguazuConfig {
    fn default() -> Self {
        Self {
            gravity: [0.0, -9.81, 0.0],
            drag: 0.35,
            curl_amplitude: 0.0,
            curl_frequency: 0.65,
            floor_y: -1.0e6,
            restitution: 0.35,
            friction: 0.35,
            water_y: -1.0e7,
            water_flow_xz: [0.0, 0.0],
            splash_boost: 0.55,
            sphere_center: [0.0, -1000.0, 0.0],
            sphere_radius: 0.0,
            rest_speed: 0.0,
            rest_min_age: 0.15,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuParams {
    gravity_drag: [f32; 4],
    curl_time: [f32; 4],
    floor_bounce: [f32; 4],
    water: [f32; 4],
    sphere: [f32; 4],
    hf: [f32; 4],
    rest: [f32; 4],
    counts: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuView {
    view_proj: [[f32; 4]; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    sky_color: [f32; 4],
    ground_color: [f32; 4],
    eye: [f32; 4],
    sun_vp: [[f32; 4]; 4],
    sun_map: [f32; 4],
    /// x = 1 with a scene depth, y and z turn it into distance (`z / (d + y)`), w = fade (m).
    soft: [f32; 4],
}

/// Why something could not be built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IguazuError(pub String);

impl fmt::Display for IguazuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for IguazuError {}

fn storage(binding: u32, read_only: bool, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform(binding: u32, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn checked<T>(device: &wgpu::Device, what: &str, f: impl FnOnce() -> T) -> Result<T, IguazuError> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let out = f();
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    match pollster::block_on(scope.pop()) {
        Some(e) => Err(IguazuError(format!("{what}: {e}"))),
        None => Ok(out),
    }
}

fn read_buffer(device: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer, offset: u64, size: u64) -> Vec<u8> {
    if size == 0 {
        return Vec::new();
    }
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("iguazu_readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("iguazu_readback") });
    enc.copy_buffer_to_buffer(src, offset, &rb, 0, size);
    queue.submit([enc.finish()]);
    rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let Ok(view) = rb.slice(..).get_mapped_range() else { return Vec::new() };
    view.to_vec()
}

/// Copies of the resting list that may be under way at once.
const MAX_MAIL: usize = 3;
const TRAVELLING: u8 = 0;
const DELIVERED: u8 = 1;
const LOST: u8 = 2;

/// Particles living on the GPU.
pub struct IguazuSystem {
    capacity: u32,
    rest_capacity: u32,
    next: u32,
    particles: wgpu::Buffer,
    alive: wgpu::Buffer,
    args: wgpu::Buffer,
    args_template: wgpu::Buffer,
    rested: wgpu::Buffer,
    rested_count: wgpu::Buffer,
    rested_args: wgpu::Buffer,
    params: wgpu::Buffer,
    param_slot: u32,
    height: Option<(wgpu::Texture, HeightField)>,
    /// Copies of the resting list on their way to the CPU, oldest first.
    mail: VecDeque<(wgpu::Buffer, Arc<AtomicU8>)>,
    envelopes: Vec<wgpu::Buffer>,
    layout: wgpu::BindGroupLayout,
    bind: wgpu::BindGroup,
    pipeline: wgpu::ComputePipeline,
}

impl fmt::Debug for IguazuSystem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IguazuSystem").field("capacity", &self.capacity).field("rest_capacity", &self.rest_capacity).finish()
    }
}

impl IguazuSystem {
    /// Room for `capacity` moving particles and `rest_capacity` resting ones.
    pub fn new(device: &wgpu::Device, capacity: u32, rest_capacity: u32) -> Result<Self, IguazuError> {
        if capacity == 0 {
            return Err(IguazuError("capacity must be at least 1".into()));
        }
        let rest_capacity = rest_capacity.max(1);
        let buf = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let st = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let particles = buf("iguazu_particles", u64::from(capacity) * 48, st);
        let alive = buf("iguazu_alive", u64::from(capacity) * 4, st);
        let args = buf("iguazu_args", 16, st | wgpu::BufferUsages::INDIRECT);
        let args_template = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iguazu_args_template"),
            contents: bytemuck::cast_slice(&[6u32, 0, 0, 0]),
            usage: wgpu::BufferUsages::COPY_SRC,
        });
        let rested = buf("iguazu_rested", u64::from(rest_capacity) * 32, st);
        let rested_count = buf("iguazu_rested_count", 4, st);
        let rested_args = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("iguazu_rested_args"),
            contents: bytemuck::cast_slice(&[6u32, 0, 0, 0]),
            usage: wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST,
        });
        let params = buf("iguazu_params", u64::from(PARAM_SLOTS * PARAM_STRIDE), wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let cs = wgpu::ShaderStages::COMPUTE;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iguazu_step_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: cs,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<GpuParams>() as u64),
                    },
                    count: None,
                },
                storage(1, false, cs),
                storage(2, false, cs),
                storage(3, false, cs),
                storage(4, false, cs),
                storage(5, false, cs),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: cs,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline = checked(device, "iguazu step shader", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iguazu_step"),
                source: wgpu::ShaderSource::Wgsl(STEP_WGSL.into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("iguazu_step"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("iguazu_step"),
                layout: Some(&pl),
                module: &module,
                entry_point: Some("cs_step"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        })?;
        let flat = HeightField { width: 1, depth: 1, origin_xz: [0.0, 0.0], cell: 1.0, heights: vec![0.0] };
        let tex = Self::height_texture(device, &flat);
        let bind = Self::make_bind(device, &layout, &params, &particles, &alive, &args, &rested, &rested_count, &tex);
        Ok(Self {
            capacity,
            rest_capacity,
            next: 0,
            particles,
            alive,
            args,
            args_template,
            rested,
            rested_count,
            rested_args,
            params,
            param_slot: 0,
            height: None,
            mail: VecDeque::new(),
            envelopes: Vec::new(),
            layout,
            bind,
            pipeline,
        })
    }

    fn height_texture(device: &wgpu::Device, hf: &HeightField) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("iguazu_height"),
            size: wgpu::Extent3d { width: hf.width, height: hf.depth, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn make_bind(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        params: &wgpu::Buffer,
        particles: &wgpu::Buffer,
        alive: &wgpu::Buffer,
        args: &wgpu::Buffer,
        rested: &wgpu::Buffer,
        rested_count: &wgpu::Buffer,
        tex: &wgpu::Texture,
    ) -> wgpu::BindGroup {
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iguazu_step_bind"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: params,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<GpuParams>() as u64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: particles.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: alive.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: args.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: rested.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: rested_count.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&view) },
            ],
        })
    }

    /// Sets (or replaces) the uneven ground particles collide with. For ground of the same size
    /// as before, only the parts that changed travel to the GPU, so it is cheap to call every
    /// frame. Returns the bytes sent.
    pub fn set_height_field(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, hf: &HeightField) -> Result<u64, IguazuError> {
        if hf.width == 0 || hf.depth == 0 || hf.heights.len() != (hf.width * hf.depth) as usize || hf.cell <= 0.0 || hf.cell.is_nan() {
            return Err(IguazuError(format!(
                "height field {}x{} with {} heights and cell {} is inconsistent",
                hf.width,
                hf.depth,
                hf.heights.len(),
                hf.cell
            )));
        }
        let width = hf.width as usize;
        // ground that only changed its heights keeps its texture
        let (tex, known) = match self.height.take().filter(|(_, h)| (h.width, h.depth) == (hf.width, hf.depth)) {
            Some((tex, old)) => (tex, Some(old)),
            None => (Self::height_texture(device, hf), None),
        };
        let mut sent = 0;
        for band in (0..hf.depth as usize).step_by(HEIGHT_BAND) {
            let rows = band..(band + HEIGHT_BAND).min(hf.depth as usize);
            let cells = rows.start * width..rows.end * width;
            // the rows and columns between which something changed
            let (mut x, mut z) = ((0, width), (rows.start, rows.end));
            if let Some(old) = &known {
                (x, z) = ((width, 0), (rows.end, rows.start));
                for (k, (a, b)) in cells.clone().zip(old.heights[cells].iter().zip(&hf.heights[rows.start * width..])) {
                    if a.to_bits() != b.to_bits() {
                        x = (x.0.min(k % width), x.1.max(k % width + 1));
                        z = (z.0.min(k / width), z.1.max(k / width + 1));
                    }
                }
            }
            if x.0 >= x.1 {
                continue;
            }
            let (first, last) = (z.0 * width + x.0, (z.1 - 1) * width + x.1);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    origin: wgpu::Origin3d { x: x.0 as u32, y: z.0 as u32, z: 0 },
                    ..tex.as_image_copy()
                },
                bytemuck::cast_slice(&hf.heights[first..last]),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(hf.width * 4), rows_per_image: None },
                wgpu::Extent3d { width: (x.1 - x.0) as u32, height: (z.1 - z.0) as u32, depth_or_array_layers: 1 },
            );
            sent += ((x.1 - x.0) * (z.1 - z.0) * 4) as u64;
        }
        if known.is_none() {
            self.bind = Self::make_bind(
                device,
                &self.layout,
                &self.params,
                &self.particles,
                &self.alive,
                &self.args,
                &self.rested,
                &self.rested_count,
                &tex,
            );
        }
        self.height = Some((tex, hf.clone()));
        Ok(sent)
    }

    /// The slot the next [`Self::emit`] starts at, for [`Cargo::room`].
    #[must_use]
    pub fn next_slot(&self) -> u32 {
        self.next
    }

    /// Writes particles into the next ring slots (wrapping; a slot still in use is replaced).
    /// Returns the slot of the first one, for [`Cargo::load`].
    pub fn emit(&mut self, queue: &wgpu::Queue, new: &[Particle]) -> u32 {
        let first = self.next;
        let mut rest = new;
        while !rest.is_empty() {
            let room = (self.capacity - self.next) as usize;
            let n = rest.len().min(room);
            queue.write_buffer(&self.particles, u64::from(self.next) * 48, bytemuck::cast_slice(&rest[..n]));
            self.next = (self.next + n as u32) % self.capacity;
            rest = &rest[n..];
        }
        first
    }

    /// Records one simulation step of `dt` seconds at time `time` (for the turbulence).
    /// Record as many steps as you like into one encoder, up to 64 per submit.
    pub fn step(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, cfg: &IguazuConfig, dt: f32, time: f32) {
        let (hf, dims) = match &self.height {
            Some((_, h)) => ([h.origin_xz[0], h.origin_xz[1], h.cell, 1.0], [h.width, h.depth]),
            None => ([0.0, 0.0, 1.0, 0.0], [1, 1]),
        };
        let p = GpuParams {
            gravity_drag: [cfg.gravity[0], cfg.gravity[1], cfg.gravity[2], cfg.drag.max(0.0)],
            curl_time: [cfg.curl_amplitude, cfg.curl_frequency, dt.max(0.0), time],
            floor_bounce: [cfg.floor_y, cfg.restitution.clamp(0.0, 1.0), cfg.friction.clamp(0.0, 1.0), cfg.water_y],
            water: [cfg.water_flow_xz[0], cfg.water_flow_xz[1], cfg.splash_boost.max(0.0), 0.0],
            sphere: [cfg.sphere_center[0], cfg.sphere_center[1], cfg.sphere_center[2], cfg.sphere_radius],
            hf,
            rest: [cfg.rest_speed.max(0.0), cfg.rest_min_age, 0.0, 0.0],
            counts: [self.capacity, self.rest_capacity, dims[0], dims[1]],
        };
        let offset = self.param_slot * PARAM_STRIDE;
        self.param_slot = (self.param_slot + 1) % PARAM_SLOTS;
        queue.write_buffer(&self.params, u64::from(offset), bytemuck::bytes_of(&p));
        encoder.copy_buffer_to_buffer(&self.args_template, 0, &self.args, 0, 16);
        let groups = self.capacity.div_ceil(WORKGROUP);
        let (gx, gy) = if groups <= 65_535 { (groups, 1) } else { (65_535, groups.div_ceil(65_535)) };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("iguazu_step"), timestamp_writes: None });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind, &[offset]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        // The resting list's draw count = its length (capped in the shader at rest_capacity).
        encoder.copy_buffer_to_buffer(&self.rested_count, 0, &self.rested_args, 4, 4);
    }

    /// Empties the resting list (e.g. after turning it into scenery).
    pub fn clear_rested(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.rested_count, 0, None);
    }

    /// Records sending the resting list to the CPU and emptying it, without waiting for either.
    /// Call it once a frame after the steps, submit the encoder, and fetch what has arrived with
    /// [`Self::arrived`], usually one to three frames later.
    ///
    /// Nothing is dropped. While too many copies are under way this does nothing and the list
    /// keeps filling, and a particle that finds the list full stays a moving particle until there
    /// is room. The whole list is copied each time, so keep `rest_capacity` near the number that
    /// can land in a few frames.
    pub fn collect_rested(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        if self.mail.len() >= MAX_MAIL {
            return;
        }
        let size = 16 + u64::from(self.rest_capacity) * 32;
        let envelope = self.envelopes.pop().unwrap_or_else(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("iguazu_mail"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        encoder.copy_buffer_to_buffer(&self.rested_count, 0, &envelope, 0, 4);
        encoder.copy_buffer_to_buffer(&self.rested, 0, &envelope, 16, size - 16);
        self.clear_rested(encoder);
        let state = Arc::new(AtomicU8::new(TRAVELLING));
        let done = Arc::clone(&state);
        encoder.map_buffer_on_submit(&envelope, wgpu::MapMode::Read, .., move |r| {
            done.store(if r.is_ok() { DELIVERED } else { LOST }, Ordering::Release);
        });
        self.mail.push_back((envelope, state));
    }

    /// Particles that came to rest and have reached the CPU since the last call, oldest first.
    /// Never blocks.
    pub fn arrived(&mut self, device: &wgpu::Device) -> Vec<Rested> {
        let _ = device.poll(wgpu::PollType::Poll);
        let mut out = Vec::new();
        while let Some((_, state)) = self.mail.front() {
            let state = state.load(Ordering::Acquire);
            if state == TRAVELLING {
                break;
            }
            let Some((envelope, _)) = self.mail.pop_front() else { break };
            if state == LOST {
                continue; // the device is gone, and every particle with it
            }
            if let Ok(view) = envelope.slice(..).get_mapped_range() {
                let n = bytemuck::pod_read_unaligned::<u32>(&view[..4]).min(self.rest_capacity) as usize;
                out.extend(bytemuck::pod_collect_to_vec::<u8, Rested>(&view[16..16 + n * 32]));
            }
            envelope.unmap();
            self.envelopes.push(envelope);
        }
        out
    }

    /// Number of particles drawn by the last step (blocks).
    pub fn read_live_count(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> u32 {
        let b = read_buffer(device, queue, &self.args, 4, 4);
        b.get(..4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// The particles that have come to rest so far, oldest first (blocks).
    pub fn read_rested(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Rested> {
        let c = read_buffer(device, queue, &self.rested_count, 0, 4);
        let n = c.get(..4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).min(self.rest_capacity);
        let bytes = read_buffer(device, queue, &self.rested, 0, u64::from(n) * 32);
        bytemuck::pod_collect_to_vec(&bytes)
    }

    /// All particle slots (blocks; for tests and tools).
    pub fn read_particles(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<Particle> {
        let bytes = read_buffer(device, queue, &self.particles, 0, u64::from(self.capacity) * 48);
        bytemuck::pod_collect_to_vec(&bytes)
    }

    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.capacity
    }
}

/// How particles look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    /// Opaque, lit like small lumpy spheres (crumbs, gravel, droplets). Writes depth.
    Lit,
    /// Soft additive discs (sparks, embers, spray). Tests depth, does not write it.
    Glow,
    /// Soft sunlit water droplets (waterfalls, fountains, mist). Covers what is behind it, glows
    /// when the sun is behind it, and can show a rainbow ([`DrawSettings::rainbow`]).
    Spray,
    /// Soft puffs that grow as they age (dust, smoke). It starts at a third of the particle's
    /// radius and ends at twice that radius.
    Dust,
    /// Tongues of fire that stand upright, tear and cool as they age. The particle's colour is the
    /// brightness of its core.
    Flame,
}

/// Light and size settings for [`IguazuRenderer`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrawSettings {
    pub sun_dir: [f32; 3],
    pub sun_color: [f32; 3],
    pub sky_color: [f32; 3],
    pub ground_color: [f32; 3],
    /// Multiplies every radius on screen.
    pub size_scale: f32,
    /// 0 = round, 1 = very lumpy outline (Lit only).
    pub lumpiness: f32,
    /// Motion blur: moving particles stretch along their path by this many seconds of travel.
    pub stretch: f32,
    /// Opacity of one particle at its centre (Glow, Spray, Dust and Flame).
    pub opacity: f32,
    /// Rainbow strength (Spray only; 0 = off, 1 = natural). It stands where a real one would:
    /// 42 degrees around the point opposite the sun, so keep the sun behind the camera.
    pub rainbow: f32,
}

impl Default for DrawSettings {
    fn default() -> Self {
        Self {
            sun_dir: [0.4, 0.8, 0.3],
            sun_color: [1.5, 1.4, 1.25],
            sky_color: [0.30, 0.36, 0.45],
            ground_color: [0.12, 0.10, 0.08],
            size_scale: 1.0,
            lumpiness: 0.6,
            stretch: 0.0,
            opacity: 1.0,
            rainbow: 0.0,
        }
    }
}

/// Draws an [`IguazuSystem`]'s live and resting particles.
pub struct IguazuRenderer {
    view: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    sun_vp: Option<[[f32; 4]; 4]>,
    sun_depth: Option<wgpu::TextureView>,
    scene: Option<(wgpu::TextureView, [f32; 3])>,
    bind: wgpu::BindGroup,
    live: wgpu::RenderPipeline,
    rested: wgpu::RenderPipeline,
    shadow: wgpu::RenderPipeline,
}

impl fmt::Debug for IguazuRenderer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("IguazuRenderer")
    }
}

/// Which way the depth buffer of the pass the particles are drawn into runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DepthOrder {
    /// The nearest depth is 0 and the farthest 1 (wgpu's default).
    #[default]
    Normal,
    /// The nearest depth is 1 and the farthest 0 (reversed depth, as Fernbank and Flora use).
    /// The camera's `view_proj` must be a reversed projection too.
    Reversed,
}

impl DepthOrder {
    fn nearer(self) -> wgpu::CompareFunction {
        match self {
            Self::Normal => wgpu::CompareFunction::Less,
            Self::Reversed => wgpu::CompareFunction::Greater,
        }
    }
}

impl IguazuRenderer {
    /// A renderer for a pass with normal depth ([`DepthOrder::Normal`]).
    pub fn new(
        device: &wgpu::Device,
        system: &IguazuSystem,
        look: Look,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Result<Self, IguazuError> {
        Self::with_depth(device, system, look, color_format, depth_format, DepthOrder::Normal)
    }

    /// A renderer for a pass whose depth runs `order`, so the particles can be drawn into
    /// another renderer's own colour and depth targets.
    pub fn with_depth(
        device: &wgpu::Device,
        system: &IguazuSystem,
        look: Look,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        order: DepthOrder,
    ) -> Result<Self, IguazuError> {
        let vf = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iguazu_draw_layout"),
            entries: &[
                uniform(0, vf),
                storage(1, true, wgpu::ShaderStages::VERTEX),
                storage(2, true, wgpu::ShaderStages::VERTEX),
                storage(3, true, wgpu::ShaderStages::VERTEX),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let view = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iguazu_view"),
            size: std::mem::size_of::<GpuView>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = sun::bind(device, &layout, &view, system, None, None);
        let (live, rested, shadow) = checked(device, "iguazu draw shader", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iguazu_draw"),
                source: wgpu::ShaderSource::Wgsl(DRAW_WGSL.into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("iguazu_draw"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let vs = match look {
                Look::Dust => "vs_dust",
                Look::Flame => "vs_flame",
                _ => "vs_live",
            };
            let (fs, blend, write) = match look {
                Look::Lit => ("fs_lit", None, true),
                Look::Glow => (
                    "fs_glow",
                    Some(wgpu::BlendState {
                        color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
                        alpha: wgpu::BlendComponent::OVER,
                    }),
                    false,
                ),
                Look::Flame => ("fs_flame", Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), false),
                Look::Dust => ("fs_dust", Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), false),
                Look::Spray => ("fs_spray", Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), false),
            };
            let make = |vs: &str, fs: &str, blend: Option<wgpu::BlendState>, write: bool| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(vs),
                    layout: Some(&pl),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some(vs),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[],
                    },
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: depth_format,
                        depth_write_enabled: Some(write),
                        depth_compare: Some(order.nearer()),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some(fs),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::ColorTargetState { format: color_format, blend, write_mask: wgpu::ColorWrites::ALL })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };
            (
                make(vs, fs, blend, write),
                make("vs_rested", fs, blend, write),
                make("vs_shadow", "fs_shadow", Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), false),
            )
        })?;
        Ok(Self { view, layout, sun_vp: None, sun_depth: None, scene: None, bind, live, rested, shadow })
    }

    /// Lets the sun's shadow map shade the particles from the next [`Self::prepare`] on, or stops
    /// it with `None`. Call it again when the map moves. The light is looked up once per particle,
    /// for the looks `Lit` and `Spray`.
    pub fn set_sun_map(&mut self, device: &wgpu::Device, system: &IguazuSystem, map: Option<SunMap<'_>>) {
        self.sun_vp = map.map(|m| m.view_proj);
        self.sun_depth = map.map(|m| m.depth.clone());
        self.bind = sun::bind(device, &self.layout, &self.view, system, self.sun_depth.as_ref(), self.scene.as_ref().map(|s| &s.0));
    }

    /// Lets soft looks (`Glow`, `Spray`, `Dust`) fade out where they meet the scene, instead of
    /// showing a hard line where a quad cuts into a wall or the water, from the next
    /// [`Self::prepare`] on; `None` stops it. Draw them in a pass that only reads that depth.
    pub fn set_scene_depth(&mut self, device: &wgpu::Device, system: &IguazuSystem, scene: Option<SceneDepth<'_>>) {
        self.scene = scene.map(|s| (s.depth.clone(), [s.linear[0], s.linear[1], s.soften.max(1e-3)]));
        self.bind = sun::bind(device, &self.layout, &self.view, system, self.sun_depth.as_ref(), self.scene.as_ref().map(|s| &s.0));
    }

    /// Writes this frame's camera and light. Call before the render pass.
    pub fn prepare(&self, queue: &wgpu::Queue, camera: &Camera, s: &DrawSettings) {
        let v = GpuView {
            view_proj: camera.view_proj,
            cam_right: [camera.right[0], camera.right[1], camera.right[2], s.size_scale],
            cam_up: [camera.up[0], camera.up[1], camera.up[2], s.lumpiness],
            sun_dir: [s.sun_dir[0], s.sun_dir[1], s.sun_dir[2], s.stretch.max(0.0)],
            sun_color: [s.sun_color[0], s.sun_color[1], s.sun_color[2], s.opacity.clamp(0.0, 1.0)],
            sky_color: [s.sky_color[0], s.sky_color[1], s.sky_color[2], 0.0],
            ground_color: [s.ground_color[0], s.ground_color[1], s.ground_color[2], 0.0],
            eye: [camera.eye[0], camera.eye[1], camera.eye[2], s.rainbow.max(0.0)],
            sun_vp: self.sun_vp.unwrap_or_default(),
            sun_map: [f32::from(u8::from(self.sun_vp.is_some())), 0.0, 0.0, 0.0],
            soft: self.scene.as_ref().map_or([0.0; 4], |(_, l)| [1.0, l[0], l[1], l[2]]),
        };
        queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&v));
    }

    /// Draws the moving particles (indirect: only live ones).
    pub fn draw_live(&self, system: &IguazuSystem, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.live);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.draw_indirect(&system.args, 0);
    }

    /// Darkens the ground under resting particles. Call after the ground and before
    /// [`IguazuRenderer::draw_rested`]; it makes crumbs sit on the ground instead of floating.
    pub fn draw_contact_shadows(&self, system: &IguazuSystem, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.shadow);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.draw_indirect(&system.rested_args, 0);
    }

    /// Draws the particles that came to rest (indirect: the resting list's length).
    pub fn draw_rested(&self, system: &IguazuSystem, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.rested);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.draw_indirect(&system.rested_args, 0);
    }
}

#[cfg(test)]
mod tests;
