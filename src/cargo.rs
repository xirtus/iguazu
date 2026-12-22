// SPDX-License-Identifier: MPL-2.0
//! Keeps the books for matter that travels as particles.

use crate::Rested;

/// What each flying particle stands for: kilograms of soil, a species of leaf, anything.
///
/// The GPU only moves particles. `Cargo` remembers on the CPU what every particle slot carries,
/// and hands it back exactly once when the particle comes to rest, so matter that leaves the
/// ground can be put back without losing any.
///
/// ```
/// # use iguazu::{Cargo, Rested};
/// let mut cargo = Cargo::new(8);
/// let displaced = cargo.load(6, [0.2, 0.3, 0.5]); // slots 6, 7 and, wrapping, 0
/// assert!(displaced.is_empty());
/// let landed = Rested { color_seed: [0.0, 0.0, 0.0, 7.0], ..Default::default() };
/// assert_eq!(cargo.unload(&[landed])[0].1, 0.3);
/// assert!(cargo.unload(&[landed]).is_empty(), "never handed out twice");
/// assert_eq!((cargo.room(6), cargo.room(7), cargo.room(1)), (0, 1, 5));
/// assert_eq!(cargo.get(6), Some(&0.2));
/// assert_eq!(cargo.in_flight().sum::<f64>(), 0.7);
/// ```
#[derive(Clone, Debug)]
pub struct Cargo<T> {
    slots: Vec<Option<T>>,
}

impl<T> Cargo<T> {
    /// For a system with `capacity` particles.
    #[must_use]
    pub fn new(capacity: u32) -> Self {
        Self { slots: (0..capacity).map(|_| None).collect() }
    }

    /// Notes what the particles of one [`crate::IguazuSystem::emit`] carry; `first` is the slot
    /// that call returned. Returns the load of particles that were still flying in those slots
    /// and have been replaced. Put it back somewhere, or make the system larger.
    #[must_use = "a replaced particle's load is lost unless you put it back"]
    pub fn load(&mut self, first: u32, items: impl IntoIterator<Item = T>) -> Vec<T> {
        let n = self.slots.len();
        items.into_iter().enumerate().filter_map(|(i, t)| self.slots.get_mut((first as usize + i) % n.max(1))?.replace(t)).collect()
    }

    /// Takes the load of every particle in `rested`, paired with where it came to rest.
    pub fn unload(&mut self, rested: &[Rested]) -> Vec<(Rested, T)> {
        rested.iter().filter_map(|r| Some((*r, self.slots.get_mut(r.slot() as usize)?.take()?))).collect()
    }

    /// How many slots from `first` on (wrapping) are empty in a row. Emitting at most this many
    /// replaces nobody.
    #[must_use]
    pub fn room(&self, first: u32) -> usize {
        let n = self.slots.len();
        (0..n).take_while(|i| self.slots[(first as usize + i) % n].is_none()).count()
    }

    /// What the particle in `slot` carries, if it is still flying.
    #[must_use]
    pub fn get(&self, slot: u32) -> Option<&T> {
        self.slots.get(slot as usize)?.as_ref()
    }

    /// The loads still in the air.
    pub fn in_flight(&self) -> impl Iterator<Item = &T> {
        self.slots.iter().flatten()
    }
}
