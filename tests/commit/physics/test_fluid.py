import math as pymath
from typing import Callable
from unittest import TestCase

import phi
from phi import math, field
from phi.geom import Box, Sphere
from phi.field import StaggeredGrid, CenteredGrid, divergence, Noise
from phiml.math import batch
from phiml.backend import Backend
from phiml.math.extrapolation import BOUNDARY, ZERO, PERIODIC, combine_sides
from phi.physics import advect, diffuse, fluid


BACKENDS = phi.detect_backends()


class FluidTest(TestCase):

    def _test_make_incompressible(self, grid_type: Callable, extrapolation: math.Extrapolation, **batch_dims):
        result = None
        for i, backend in enumerate(BACKENDS):
            with backend:
                smoke = CenteredGrid(Sphere(x=math.random_uniform(batch(**batch_dims)) * 100, y=10, radius=5), extrapolation, x=16, y=20, bounds=Box['x,y', 0:100, 0:100])
                velocity = grid_type(0, extrapolation, x=16, y=20, bounds=Box['x,y', 0:100, 0:100])
                for _ in range(2):
                    velocity += smoke * (0, 0.1) @ velocity
                    velocity, _ = fluid.make_incompressible(velocity)
                math.assert_close(0, divergence(velocity).values, abs_tolerance=5e-5)
                if result is None:
                    result = velocity
                else:
                    field.assert_close(result, abs_tolerance=1e-5, msg=f"Simulation with {backend} does not match {BACKENDS[:i]}")

    def test_make_incompressible_centered(self):
        self._test_make_incompressible(CenteredGrid, ZERO)
        self._test_make_incompressible(CenteredGrid, BOUNDARY, batch3=3, batch2=2)

    def test_make_incompressible_staggered_closed(self):
        self._test_make_incompressible(StaggeredGrid, ZERO)
        self._test_make_incompressible(StaggeredGrid, ZERO, batch3=3, batch2=2)

    def test_make_incompressible_staggered_open(self):
        self._test_make_incompressible(StaggeredGrid, BOUNDARY)
        self._test_make_incompressible(StaggeredGrid, BOUNDARY, batch3=3, batch2=2)

    def test_make_incompressible_staggered_periodic(self):
        self._test_make_incompressible(StaggeredGrid, PERIODIC)
        self._test_make_incompressible(StaggeredGrid, PERIODIC, batch3=3, batch2=2)
        
    def test_make_incompressible_staggered(self):
        ext = combine_sides(x=BOUNDARY, y=(ZERO, BOUNDARY))
        self._test_make_incompressible(StaggeredGrid, ext)
        self._test_make_incompressible(StaggeredGrid, ext, batch3=3, batch2=2)

    def test_make_incompressible_gradients_equal(self):
        def sim(velocity):
            velocity, _ = fluid.make_incompressible(velocity)
            loss = field.l2_loss(velocity)
            assert math.isfinite(loss).all
            return loss

        sim_grad = math.jacobian(sim, get_output=False)

        velocity0 = StaggeredGrid(Noise(), x=16, y=16, bounds=Box['x,y', 0:100, 0:100])
        grads = []
        for backend in BACKENDS:
            if backend.supports(Backend.jacobian):
                with backend:
                    velocity = velocity0.with_values(math.tensor(velocity0.values))
                    grad, = sim_grad(velocity)
                    assert math.isfinite(grad.values).all
                    grads.append(grad)
        math.assert_close(*grads, abs_tolerance=1e-4)

    def test_incompressible_rk4_temporal_order(self):
        n, length, nu, t_end = 4, 2 * pymath.pi, 0.5, 1.0
        dy = length / n
        lam = (2.0 - 2.0 * pymath.cos(dy)) / (dy ** 2)
        def pde(v):
            return advect.finite_difference(v, v, order=2) + diffuse.finite_difference(v, nu, order=2)
        # --- Verify 4th-order temporal convergence in float64 ---
        with math.precision(64):
            domain = dict(x=n, y=n, extrapolation=PERIODIC, bounds=Box['x,y', 0:length, 0:length])
            v0 = StaggeredGrid(
                lambda x: math.stack([math.sin(x.vector['y']), 0 * x.vector['y']], math.channel(vector='x,y')),
                **domain,
            )
            p0 = CenteredGrid(0, **domain)
            exact_u = v0.vector['x'].values * pymath.exp(-nu * lam * t_end)
            errors = []
            for steps in (2, 4, 8):
                v, p = v0, p0
                dt = t_end / steps
                for _ in range(steps):
                    v, p = fluid.incompressible_rk4(
                        pde, v, p, dt, pressure_order=2, pressure_solve=math.Solve('CG', 1e-12, 1e-12)
                    )
                errors.append(float(math.max(math.abs(v.vector['x'].values - exact_u))))
            orders = [pymath.log2(errors[i] / errors[i + 1]) for i in range(len(errors) - 1)]
            for order in orders:
                self.assertGreater(order, 3.95)
            self.assertLess(errors[-1], 2e-8)
