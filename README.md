<h1 align="center">Iguazu</h1>

<p align="center"><b>GPU particles for Rust and wgpu that touch the world and stay where they land.</b></p>

<p align="center"><img src="docs/media/falls.webp" alt="A horseshoe waterfall built from 770,000 particles, with a rainbow standing in the spray" width="100%"></p>

<p align="center"><i>770,000 live particles. The water, the splashes, the mist and the rainbow are all Iguazu.<br>Nobody placed the rainbow. It stands 42° around the point opposite the sun, where a real one would.</i></p>

---

Water that bounces off rocks. Soil that rolls down a slope and stops. Sparks that skip across stone and burn out.

Iguazu runs the whole life of a particle on the GPU. You give it a push and a ground to fall on. It moves everything, throws away what has died, and tells the GPU how many to draw, all without waiting for the CPU.

## What it can do

<table>
<tr>
<td width="50%"><img src="docs/media/sparks.webp" alt="A fan of grinder sparks bouncing over dark rock"></td>
<td width="50%"><img src="docs/media/crumbs.webp" alt="Soil thrown across mossy ground, each crumb staying where it stops"></td>
</tr>
<tr>
<td><b>Sparks that bounce.</b> Motion blur stretches each spark along its real path, and every bounce comes off the actual slope of the ground.</td>
<td><b>Crumbs that stay.</b> When a crumb stops, it leaves the simulation and joins a resting list. After that it costs nothing to simulate, and you can turn the list into scenery.</td>
</tr>
</table>

| | |
| --- | --- |
| **Touches the world** | Uneven ground, cliffs, a ball, a flat floor, and water that splashes and flows. When the ground changes, only the changed part travels to the GPU |
| **Moves like air** | Turbulence that never bunches particles up or thins them out |
| **Comes to rest** | Slow particles settle, keep their place and colour, and reach the CPU without a stall |
| **Loses nothing** | `Cargo` remembers what each particle stands for and hands it back once, when it lands |
| **Casts shadows** | Flying and landed particles darken the ground below them, and trees and rocks shade them |
| **Five looks** | `Lit` for crumbs and gravel, `Glow` for sparks and embers, `Spray` for sunlit water, `Dust` for soft puffs that grow and fade, `Flame` for tongues of fire that tear and cool |
| **Small grains** | `Grist` draws up to a thousand fine grains in place of each clump of a coarse sand, soil or snow simulation, and they stay put from frame to frame |
| **Real rainbow** | Main bow, faint second bow and the brighter sky inside, placed by the sun |
| **Lean** | One compute pass per step, 48 bytes per particle, no mesh or texture files |

## Part of the world, not pasted on top

<p align="center"><img src="docs/media/soil.webp" alt="Soil flies from a hole to a heap in a sunlit bed of clover, spadeful by spadeful, and its shadow travels over the leaves" width="100%"></p>

Each spadeful of soil here is about 6,300 particles, thrown through a forest drawn by [Tessera](https://github.com/xirtus/tessera). Look at the clover under the flying soil: its shadow travels with it. The crumbs also darken where a tree stands between them and the sun, and they stay on the heap where they land.

It works with the shadow map you already have, from any renderer. The particles draw themselves into it, then read it back, once per particle.

```rust
caster.prepare(&queue, sun_view_proj, &settings);                       // into your sun's shadow map
caster.draw(&soil, &mut shadow_pass);

look.set_sun_map(&device, &soil, Some(SunMap { depth: &sun_map, view_proj: sun_view_proj }));
```

You can run this scene from the Tessera repository, with `--dig 4`.

## Try it

You need [Rust](https://rustup.rs) and nothing else: no assets, no engine. wgpu supports Metal, Vulkan and DirectX 12. So far we have tested Iguazu on Vulkan.

```sh
git clone https://github.com/xirtus/iguazu
cd iguazu
cargo run --release --features demo -- falls --warm 150
```

Swap `falls` for `sparks` or `crumbs`. Each run writes a picture, a GIF and a small report to `iguazu-out/`.

## Use it

```rust
// Once: room for 100,000 moving particles and 50,000 resting ones.
let mut water = IguazuSystem::new(&device, 100_000, 50_000)?;
let look = IguazuRenderer::new(&device, &water, Look::Spray, color_format, depth_format)?;
water.set_height_field(&device, &queue, &ground)?;

// Every frame: add some, move all, draw the live ones.
water.emit(&queue, &new_drops);
water.step(&queue, &mut encoder, &config, 1.0 / 60.0, time);
look.prepare(&queue, &camera, &DrawSettings { stretch: 0.03, rainbow: 1.0, ..Default::default() });
look.draw_live(&water, &mut pass);
```

Spray and mist that fade where they meet the scene instead of cutting off in a hard line:
`renderer.set_scene_depth(&device, &water, Some(SceneDepth { depth: &depth_view, linear: [a, b], soften: 1.2 }))`,
where distance = `b / (depth + a)`. Attach that depth read only while drawing.

Drawing into another renderer's pass that uses reversed depth (nearest = 1, as many engines do):
`IguazuRenderer::with_depth(&device, &water, Look::Spray, color_format, depth_format, DepthOrder::Reversed)`,
with a reversed projection in the camera's `view_proj`. Keep in mind that every `queue.write_buffer`
(including `emit`) lands before everything recorded in the submit it goes with: to warm a system
up over many steps, submit each step on its own.

## How it works

```mermaid
flowchart LR
    A[New particles] --> B[One GPU step<br>move, collide, age]
    B -->|still moving| C[Live list] --> D[GPU draws exactly that many]
    B -->|slow and touching ground| E[Resting list]
    E --> F[Drawn in place]
    E --> G[Read back as scenery]
    B -->|too old| H[Slot is free again]
```

## Checked, not promised

Every physics rule also exists as plain Rust code, and the tests run both and compare them.

- **The GPU agrees with the CPU.** After 40 steps of flight, bounces and splashes, 99% of 5,000 particles are within 0.1 mm.
- **Nothing gets lost.** All 3,000 crumbs in the GPU test come to rest exactly once, within 2 mm of the ground.
- **Cliffs are cliffs.** A particle that hits a rock face is pushed out sideways instead of jumping to the top.
- **Shadows have the right size and place.** One test holds three balls in the sun. Their shadows cover the area they should, the ball underneath another one goes dark, and no ball shades itself.

**Speed so far:** the 770,000-particle waterfall takes about 27 ms per simulation step on a 4-core 2.1 GHz cloud processor *with no graphics card at all*, where the CPU does the GPU's job. Numbers from real graphics cards will appear here once we have measured them.

## Good to know

- Particles collide with the world, not with each other, so crumbs overlap instead of piling up.
- Ground is a height map, so it can hold cliffs but not caves or overhangs.
- This is version 0.1, and names may still change.

## Where it comes from

Iguazu is the particle system of [Foreplay](https://github.com/xirtus/foreplay), a game engine written in Rust. It pairs with [Tessera](https://github.com/xirtus/tessera), which draws the ground that Iguazu's particles land on. In Foreplay, soil that lands already becomes ground again.

It is named after the [Iguazu Falls](https://en.wikipedia.org/wiki/Iguazu_Falls) between Argentina and Brazil.

## The whole stack

Each of these does one thing well. They were made to work together, and they meet in Foreplay.

| | What it makes | |
| --- | --- | --- |
| **[Foreplay](https://github.com/xirtus/Foreplay)** | The game engine where all of these meet | **Start here** for a whole game |
| **[Genny](https://github.com/xirtus/genny)** | People, from bones to skin | The people in your world |
| **[Fauna](https://github.com/xirtus/fauna)** | Animals, from bones to fur and feathers | The animals around them |
| **[Uvea](https://github.com/xirtus/uvea)** | Eyes for people and animals, grown and lit by real optics | Looks back at you |
| **[Flora](https://github.com/xirtus/flora)** | Trees, plants and forests | Where both can hide |
| **[Instinct](https://github.com/xirtus/instinct)** | How bodies move: walking, swimming, flying, faces | Moves people and animals |
| **[Eris](https://github.com/xirtus/eris)** | What people and animals want, and what they decide to do | Makes a lion hunt |
| **[MapSynth](https://github.com/xirtus/mapsynth)** | Materials grown from math, no photo textures | Bark, soil, rock |
| **[Tessera](https://github.com/xirtus/Tessera)** | A million small things, each at the detail you can see | Moss, leaves, stones |
| **[Iguazu](https://github.com/xirtus/iguazu)** | Particles that touch the world and stay where they land | You are here |
| **[Neptune](https://github.com/xirtus/neptune)** | Water: oceans, rivers and waterfalls | Something to swim in |
| **[RockForge](https://github.com/xirtus/rockforge)** | Rocks that split, weather and crack | Something to climb |
| **[Miss Daisy](https://github.com/xirtus/missdaisy)** | Cars, suspension and driving | Something to drive |

If you want particles, you are in the right place. If you want the car that throws up the dust and the whale that throws up the spray, start with [Foreplay](https://github.com/xirtus/Foreplay).

## Licence

[MPL-2.0](LICENSE). Use it in any project, open or closed. If you change Iguazu's own files, share those changes.
