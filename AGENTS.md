# Project Conventions

## Code Style & Structure
- **Package consistency:** Follow the established style of the `quatrex` package across all new and modified modules, including file headers, docstring formatting, and clear, descriptive naming conventions.
- **Array & sparse backends:** Use the backend-agnostic array module (`xp`) and sparse types (`NDArray`) exposed in `qttools` rather than importing NumPy, CuPy, or SciPy directly. Refer to `src/qttools/__init__.py` for the canonical imports and types.
- Following markdown/zensical conventions for documentations. Do not use `rst` or `sphinx` formatting in markdown files.
- **Docstrings:** Do not use `sphinx` or `rst` formatting in docstrings. Use standard markdown for zensical documentation.
- **Docstrings:** Do not delete any of the existing doscstrings randomly. If you are modifying a function, ensure that the docstring is updated to reflect the new behavior, but do not remove it entirely.
- **Distributed backends:** Ensure to use the communication layer provided by `qttools` for distributed computing, rather than directly using MPI or other communication libraries.

## Testing
- **CPU & GPU execution:** Run the test suite against both CPU and GPU backends before finalizing changes.
- **MPI execution:** Ensure that tests are executed in an MPI context when applicable, using `mpiexec` or `srun --overlap` to validate distributed functionality. Tests should not be run on a login node if we are in a slurm env. The distributed tests should be run with `pytest --only-mpi` to avoid running them on a single process.
- **Backend switching:** Check `src/qttools/__init__.py` for the environment variable controlling the active compute backend and execute tests with both configurations enabled.
