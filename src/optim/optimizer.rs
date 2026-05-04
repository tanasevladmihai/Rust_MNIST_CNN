use crate::layers::Layer;

pub trait Optimizer {
    fn step(&mut self, layers: &mut [Box<dyn Layer>]);
    fn current_lr(&self) -> f32;
    fn on_epoch_end(&mut self, epoch: usize);
}
