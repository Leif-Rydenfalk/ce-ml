//! Core composable `Module` trait and algebraic combinators (`Then`, `Residual`, `PreNorm`,
//! `PostNorm`, `Parallel`, `Repeat`, `Sequential`, `FnModule`, and `pipe!`).

use ce_tensor::{Result, Tensor};

/// Core composable neural network module trait.
///
/// Any type implementing `Module<In>` automatically gets the rich combinator methods from
/// [`ModuleExt`]: `.then(...)`, `.residual()`, `.with_pre_norm(...)`, `.parallel(...)`,
/// `.map_out(...)`, etc.
pub trait Module<In = Tensor> {
    type Out;
    fn forward(&self, input: In) -> Result<Self::Out>;
}

/// Ergonomic fluent combinators for composing arbitrary architectures out of any `Module`.
pub trait ModuleExt<In>: Module<In> + Sized {
    /// Pipeline composition: feed the output of `self` into `next`.
    fn then<N: Module<Self::Out>>(self, next: N) -> Then<Self, N> {
        Then {
            first: self,
            second: next,
        }
    }

    /// Wrap `self` in a residual skip connection: `x + self(x)`.
    fn residual(self) -> Residual<Self>
    where
        Self: Module<Tensor, Out = Tensor>,
    {
        Residual { inner: self }
    }

    /// Wrap `self` as a Pre-Norm residual block: `x + self(norm(x))`.
    fn with_pre_norm<N: Module<Tensor, Out = Tensor>>(self, norm: N) -> PreNorm<N, Self>
    where
        Self: Module<Tensor, Out = Tensor>,
    {
        PreNorm { norm, inner: self }
    }

    /// Wrap `self` as a Post-Norm residual block: `norm(x + self(x))`.
    fn with_post_norm<N: Module<Tensor, Out = Tensor>>(self, norm: N) -> PostNorm<N, Self>
    where
        Self: Module<Tensor, Out = Tensor>,
    {
        PostNorm { norm, inner: self }
    }

    /// Run `self` and `other` on the same input in parallel, returning `(Self::Out, B::Out)`.
    fn parallel<B: Module<In>>(self, other: B) -> Parallel<Self, B>
    where
        In: Clone,
    {
        Parallel {
            left: self,
            right: other,
        }
    }

    /// Transform the output of `self` with an arbitrary Rust closure.
    fn map_out<O, F: Fn(Self::Out) -> Result<O>>(self, f: F) -> MapOut<Self, F> {
        MapOut { inner: self, f }
    }
}

impl<In, M: Module<In> + Sized> ModuleExt<In> for M {}

// ── Combinators ─────────────────────────────────────────────────────────────

/// Static zero-overhead sequential composition of two modules `A` then `B`.
#[derive(Clone, Debug)]
pub struct Then<A, B> {
    pub first: A,
    pub second: B,
}

impl<In, A, B> Module<In> for Then<A, B>
where
    A: Module<In>,
    B: Module<A::Out>,
{
    type Out = B::Out;
    fn forward(&self, input: In) -> Result<Self::Out> {
        let mid = self.first.forward(input)?;
        self.second.forward(mid)
    }
}

/// Residual skip connection: `y = x + inner(x)`.
#[derive(Clone, Debug)]
pub struct Residual<M> {
    pub inner: M,
}

impl<M> Residual<M> {
    pub fn new(inner: M) -> Self {
        Self { inner }
    }
}

impl<M: Module<Tensor, Out = Tensor>> Module<Tensor> for Residual<M> {
    type Out = Tensor;
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        let h = self.inner.forward(x.clone())?;
        x.add(&h)
    }
}

/// Pre-Norm residual block: `y = x + inner(norm(x))`.
#[derive(Clone, Debug)]
pub struct PreNorm<N, M> {
    pub norm: N,
    pub inner: M,
}

impl<N, M> Module<Tensor> for PreNorm<N, M>
where
    N: Module<Tensor, Out = Tensor>,
    M: Module<Tensor, Out = Tensor>,
{
    type Out = Tensor;
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        let h = self.norm.forward(x.clone())?;
        let h = self.inner.forward(h)?;
        x.add(&h)
    }
}

/// Post-Norm residual block: `y = norm(x + inner(x))`.
#[derive(Clone, Debug)]
pub struct PostNorm<N, M> {
    pub norm: N,
    pub inner: M,
}

impl<N, M> Module<Tensor> for PostNorm<N, M>
where
    N: Module<Tensor, Out = Tensor>,
    M: Module<Tensor, Out = Tensor>,
{
    type Out = Tensor;
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        let h = self.inner.forward(x.clone())?;
        let sum = x.add(&h)?;
        self.norm.forward(sum)
    }
}

/// Multi-branch parallel combinator: `x -> (left(x), right(x))`.
#[derive(Clone, Debug)]
pub struct Parallel<A, B> {
    pub left: A,
    pub right: B,
}

impl<In: Clone, A: Module<In>, B: Module<In>> Module<In> for Parallel<A, B> {
    type Out = (A::Out, B::Out);
    fn forward(&self, input: In) -> Result<Self::Out> {
        let l = self.left.forward(input.clone())?;
        let r = self.right.forward(input)?;
        Ok((l, r))
    }
}

/// Output mapping combinator.
pub struct MapOut<M, F> {
    pub inner: M,
    pub f: F,
}

impl<In, O, M: Module<In>, F: Fn(M::Out) -> Result<O>> Module<In> for MapOut<M, F> {
    type Out = O;
    fn forward(&self, input: In) -> Result<O> {
        let out = self.inner.forward(input)?;
        (self.f)(out)
    }
}

/// Wrap any closure `Fn(In) -> Result<Out>` as a first-class `Module`.
pub struct FnModule<F> {
    f: F,
}

impl<F> FnModule<F> {
    pub fn new(f: F) -> Self {
        Self { f }
    }
}

impl<In, Out, F: Fn(In) -> Result<Out>> Module<In> for FnModule<F> {
    type Out = Out;
    fn forward(&self, input: In) -> Result<Out> {
        (self.f)(input)
    }
}

/// Homogeneous stack of `N` blocks of the same type `M` (e.g. `Repeat<TransformerBlock>`).
#[derive(Clone, Debug)]
pub struct Repeat<M> {
    pub layers: Vec<M>,
}

impl<M> Repeat<M> {
    pub fn new(layers: Vec<M>) -> Self {
        Self { layers }
    }

    pub fn try_build(n: usize, mut f: impl FnMut(usize) -> Result<M>) -> Result<Self> {
        let mut layers = Vec::with_capacity(n);
        for i in 0..n {
            layers.push(f(i)?);
        }
        Ok(Self { layers })
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl<M: Module<Tensor, Out = Tensor>> Module<Tensor> for Repeat<M> {
    type Out = Tensor;
    fn forward(&self, mut x: Tensor) -> Result<Tensor> {
        for layer in &self.layers {
            x = layer.forward(x)?;
        }
        Ok(x)
    }
}

/// Dynamic heterogeneous sequential container (`Sequential::new().push(a).push(b)`).
#[derive(Default)]
pub struct Sequential {
    layers: Vec<Box<dyn Module<Tensor, Out = Tensor> + Send + Sync>>,
}

impl Sequential {
    pub fn new() -> Self {
        Self::default()
    }

    #[allow(clippy::should_implement_trait)]
    pub fn push<M: Module<Tensor, Out = Tensor> + Send + Sync + 'static>(
        mut self,
        layer: M,
    ) -> Self {
        self.layers.push(Box::new(layer));
        self
    }

    pub fn push_fn<F>(mut self, f: F) -> Self
    where
        F: Fn(Tensor) -> Result<Tensor> + Send + Sync + 'static,
    {
        self.layers.push(Box::new(FnModule::new(f)));
        self
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl Module<Tensor> for Sequential {
    type Out = Tensor;
    fn forward(&self, mut x: Tensor) -> Result<Tensor> {
        for layer in &self.layers {
            x = layer.forward(x)?;
        }
        Ok(x)
    }
}

/// Static pipeline macro: `pipe!(a, b, c)` expands to `a.then(b).then(c)`.
#[macro_export]
macro_rules! pipe {
    ($single:expr $(,)?) => {
        $single
    };
    ($first:expr, $($rest:expr),+ $(,)?) => {
        $crate::module::ModuleExt::then($first, $crate::pipe!($($rest),+))
    };
}
