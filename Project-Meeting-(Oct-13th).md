Since we have a big group, I think we can split up and make progress on multiple papers.

In particular, I see 3 papers:
1. Tuners for affine invariant Hamiltonian samplers. (PIs: Yifan, Jonthan)
2. `h-emcee` The sampling package. (PIs: David, Yifan, Jonathan)
3. Affine Invariant Hamiltonian samplers applied on a real problem (probably astrophysical) (PI: David)

# The Projects
## (1) Affine Invariant Tuners
Where we are currently at...
 - Yifan and I have an affine invariant variants of the NUTS and ChEES sampler.
 - We also might have an affine invariant variant of the WALNUTS sampler (but it might not be right...)
 
What we need to do
- There's a generalization of the hamiltonian walk move. You construct the (x_j - mean) matrix but with only `k` walkers in the ensemble. We are currently trying to cook up a tuning method for this. When `k=2` you can interpret this as the hamiltonian side move, and `k=size of complement ensemble` you can interpret this as the hamiltonian walk move. Empirically I find the side move works better on Rosenbrock distributions, while the walk move struggles; on Gaussians & slightly overlapped mixtures of Gaussians, the walk move is better. So if we can tune this, you could automatically get good performance on narrow & not-narrow distributions.
- Our implementation of affine invariant NUTS is super slow. A way to speed this up is to turn the recursive `BuildTree` function in NUTS, into a for loop. This is because JAX works better on for loops rather than recursions.



## (2) `h-emcee`
This is an attempt to make the affine invariant Hamiltonian samplers more widely used.
This should be a super robust implementation which rivals the predecessor package `emcee`.
In particular, it could benefit the astrophysics community a ton.

Where we're currently at...
- I got everything from Yifan's first paper implemented.
- I have basic unit tests on affine invariance and time reversibility of the leapfrog integrator.

What we need to do
- [ ] We must convince Hogg that it can sample a difficult distribution that occurs in practice.
  - He is willing to allow for a slight modifications of trivial problems
    - i.e. Sample the posterior of radial velocity of two planets orbiting one star (the one star is already coded up, so it's just about playing around)
  - Figure out when `emcee` does better and when `h-emcee` does better. Hogg thinks this will be integrated autocorrelation per FLOP.
- [ ] Similar to `jax.numpy` and `numpy`, it should be a similar replacement from `emcee` to `hemcee`. So we need to focus on the syntax of the package.
- [ ] And obviously make more test functions (duh)


## (3) Real problem
According to Hogg, a sampler is only interesting if it solves a problem better than the previous SOTA method. This co-insides with one of the things we must do in paper (2). 
