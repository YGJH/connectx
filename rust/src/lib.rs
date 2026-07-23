pub mod game;

mod arena;
mod mcts;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

use game::ConnectX;
use mcts::Mcts;

#[pyclass(name = "ConnectX")]
#[derive(Clone)]
struct PyConnectX {
    inner: ConnectX,
}

#[pymethods]
impl PyConnectX {
    #[new]
    fn new(rows: usize, cols: usize, connect: usize) -> PyResult<Self> {
        ConnectX::new(rows, cols, connect)
            .map(|inner| PyConnectX { inner })
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[getter]
    fn rows(&self) -> usize {
        self.inner.rows
    }
    #[getter]
    fn cols(&self) -> usize {
        self.inner.cols
    }
    #[getter]
    fn connect(&self) -> usize {
        self.inner.connect
    }
    #[getter]
    fn current_player(&self) -> u8 {
        self.inner.current_player
    }
    #[getter]
    fn move_count(&self) -> u16 {
        self.inner.move_count
    }

    fn legal_moves(&self) -> Vec<usize> {
        self.inner.legal_moves()
    }

    fn step(&mut self, col: usize) -> PyResult<(bool, f32)> {
        self.inner
            .step(col)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    fn to_tensor<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.inner.to_tensor().into_pyarray_bound(py)
    }

    fn clone_board(&self) -> PyConnectX {
        self.clone()
    }
}

#[pyclass(name = "Mcts")]
struct PyMcts {
    inner: Mcts,
}

#[pymethods]
impl PyMcts {
    #[new]
    #[pyo3(signature = (game, c_puct = 2.0, dirichlet_alpha = 0.3, dirichlet_epsilon = 0.25, seed = 0))]
    fn new(
        game: &PyConnectX,
        c_puct: f32,
        dirichlet_alpha: f64,
        dirichlet_epsilon: f32,
        seed: u64,
    ) -> Self {
        PyMcts {
            inner: Mcts::new(
                game.inner.clone(),
                c_puct,
                dirichlet_alpha,
                dirichlet_epsilon,
                seed,
            ),
        }
    }

    fn select<'py>(&mut self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f32>>> {
        self.inner.select().map(|t| t.into_pyarray_bound(py))
    }

    fn expand_and_backprop(&mut self, policy: PyReadonlyArray1<f32>, value: f32) -> PyResult<()> {
        let slice = policy.as_slice()?;
        self.inner.expand_and_backprop(slice, value);
        Ok(())
    }

    fn visit_counts(&self) -> Vec<u32> {
        self.inner.visit_counts()
    }

    fn policy(&self, temperature: f32) -> Vec<f32> {
        self.inner.policy(temperature)
    }

    fn root_value(&self) -> f32 {
        self.inner.root_value()
    }

    fn simulations_done(&self) -> u32 {
        self.inner.simulations_done()
    }
}

#[pymodule]
fn connectx_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyConnectX>()?;
    m.add_class::<PyMcts>()?;
    Ok(())
}
