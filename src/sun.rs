// SPDX-License-Identifier: MPL-2.0
//! Particles and a sun shadow map: casting into it and being shaded by it.
use bytemuck::Zeroable;

use crate::{checked, storage, uniform, GpuView, IguazuError, IguazuSystem, DRAW_WGSL};

/// A sun shadow map made by any renderer, for [`crate::IguazuRenderer::set_sun_map`].
#[derive(Clone, Copy, Debug)]
pub struct SunMap<'a> {
    /// A depth texture, 0 nearest to the sun and 1 farthest, usable as a texture binding.
    pub depth: &'a wgpu::TextureView,
    /// World to the map's clip space, column-major. The sun must be parallel light.
    pub view_proj: [[f32; 4]; 4],
}

/// The depth of the scene the particles are drawn into, for
/// [`crate::IguazuRenderer::set_scene_depth`].
#[derive(Clone, Copy, Debug)]
pub struct SceneDepth<'a> {
    /// The pass's depth texture, usable as a texture binding, the same size as the colour target.
    pub depth: &'a wgpu::TextureView,
    /// `[a, b]` with distance along the view = `b / (d + a)` for a depth value `d`: the
    /// projection's `[2][2]` and `[3][2]` (column, row). Works for normal and reversed depth,
    /// finite or infinite.
    pub linear: [f32; 2],
    /// Over how many metres in front of the scene a particle fades out.
    pub soften: f32,
}

/// Everything the draw shader reads. Without a map it gets one lit texel.
pub(crate) fn bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::Buffer,
    system: &IguazuSystem,
    depth: Option<&wgpu::TextureView>,
    scene: Option<&wgpu::TextureView>,
) -> wgpu::BindGroup {
    let none = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("iguazu_no_sun_map"),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let none = none.create_view(&wgpu::TextureViewDescriptor::default());
    let compare = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("iguazu_sun_map"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    });
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("iguazu_draw_bind"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: view.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: system.particles.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: system.alive.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: system.rested.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(depth.unwrap_or(&none)) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&compare) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(scene.unwrap_or(&none)) },
        ],
    })
}

/// Draws an [`IguazuSystem`]'s particles into a sun shadow map, moving and resting ones, so that
/// they darken whatever that map shades. For particles you would draw as [`crate::Look::Lit`].
pub struct SunCaster {
    view: wgpu::Buffer,
    bind: wgpu::BindGroup,
    live: wgpu::RenderPipeline,
    rested: wgpu::RenderPipeline,
}

impl std::fmt::Debug for SunCaster {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SunCaster")
    }
}

impl SunCaster {
    /// # Errors
    /// If the device refuses the pipelines, for example for a format without depth.
    pub fn new(device: &wgpu::Device, system: &IguazuSystem, depth_format: wgpu::TextureFormat) -> Result<Self, IguazuError> {
        let vertex = wgpu::ShaderStages::VERTEX;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("iguazu_cast_layout"),
            entries: &[
                uniform(0, vertex | wgpu::ShaderStages::FRAGMENT),
                storage(1, true, vertex),
                storage(2, true, vertex),
                storage(3, true, vertex),
            ],
        });
        let view = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("iguazu_cast_view"),
            size: std::mem::size_of::<GpuView>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("iguazu_cast_bind"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: view.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: system.particles.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: system.alive.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: system.rested.as_entire_binding() },
            ],
        });
        let (live, rested) = checked(device, "iguazu sun caster", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("iguazu_cast"),
                source: wgpu::ShaderSource::Wgsl(DRAW_WGSL.into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("iguazu_cast"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let make = |vs: &str| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(vs),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some(vs),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[],
                    },
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: depth_format,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::Less),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs_cast"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            };
            (make("vs_cast_live"), make("vs_cast_rested"))
        })?;
        Ok(Self { view, bind, live, rested })
    }

    /// Sets the sun for the next [`Self::draw`]: its shadow map's matrix, the direction towards
    /// it, and the size scale and lumpiness the particles are drawn with.
    pub fn prepare(&self, queue: &wgpu::Queue, view_proj: [[f32; 4]; 4], look: &crate::DrawSettings) {
        let d = look.sun_dir;
        let l = d.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        let d = d.map(|x| x / l);
        // Any two directions square to the sun will do.
        let side = if d[1].abs() < 0.9 { [d[2], 0.0, -d[0]] } else { [0.0, -d[2], d[1]] };
        let l = side.iter().map(|x| x * x).sum::<f32>().sqrt();
        let r = side.map(|x| x / l);
        let u = [d[1] * r[2] - d[2] * r[1], d[2] * r[0] - d[0] * r[2], d[0] * r[1] - d[1] * r[0]];
        let v = GpuView {
            view_proj,
            cam_right: [r[0], r[1], r[2], look.size_scale],
            cam_up: [u[0], u[1], u[2], look.lumpiness],
            ..GpuView::zeroed()
        };
        queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&v));
    }

    /// Draws into a pass with only a depth attachment: your shadow map, after its other casters.
    pub fn draw(&self, system: &IguazuSystem, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_bind_group(0, &self.bind, &[]);
        pass.set_pipeline(&self.live);
        pass.draw_indirect(&system.args, 0);
        pass.set_pipeline(&self.rested);
        pass.draw_indirect(&system.rested_args, 0);
    }
}
