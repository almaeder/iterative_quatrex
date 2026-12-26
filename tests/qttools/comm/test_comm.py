# Copyright (c) 2024-2026 ETH Zurich and the authors of the qttools package.

import numpy as np
import pytest
from mpi4py.MPI import COMM_WORLD as global_comm

from qttools import xp
from qttools.comm import comm
from qttools.comm.comm import GPU_AWARE_MPI, pad_buffer

data_size = 20


@pytest.mark.mpi(min_size=3)
@pytest.mark.no_autoconf
def test_configure(
    backend: str,
    block_comm_size: int,
):
    """Test the configure function of the comm singleton."""
    if (block_comm_size > global_comm.size) | (global_comm.size % block_comm_size != 0):
        with pytest.raises(ValueError):
            comm.configure(
                block_comm_size=block_comm_size,
                block_comm_backend=backend,
                stack_comm_backend=backend,
                global_comm_backend=backend,
                override=True,
            )
        return
    if xp.__name__ == "numpy" and backend in ["nccl", "host_mpi"]:
        with pytest.raises(ValueError):
            comm.configure(
                block_comm_size=block_comm_size,
                block_comm_backend=backend,
                stack_comm_backend=backend,
                global_comm_backend=backend,
                override=True,
            )
        return
    if xp.__name__ == "cupy":
        from cupy.cuda import nccl

        if not nccl.available and backend == "nccl":
            with pytest.raises(RuntimeError):
                comm.configure(
                    block_comm_size=block_comm_size,
                    block_comm_backend=backend,
                    stack_comm_backend=backend,
                    global_comm_backend=backend,
                    override=True,
                )
            return
        if not GPU_AWARE_MPI and backend == "device_mpi":
            with pytest.raises(ValueError):
                comm.configure(
                    block_comm_size=block_comm_size,
                    block_comm_backend=backend,
                    stack_comm_backend=backend,
                    global_comm_backend=backend,
                    override=True,
                )
            return

    comm.configure(
        block_comm_size=block_comm_size,
        block_comm_backend=backend,
        stack_comm_backend=backend,
        global_comm_backend=backend,
        override=True,
    )


@pytest.mark.mpi(min_size=3)
def test_all_to_all():
    """Test the all_to_all function of the comm singleton."""

    for test_comm in [comm.block, comm.stack, comm.global_]:

        # random sendbuf
        sendbuf = xp.ones((test_comm.size,), dtype=xp.float32) * test_comm.rank

        recvbuf = xp.empty_like(sendbuf)

        test_comm.all_to_all(sendbuf, recvbuf)

        assert xp.allclose(
            xp.arange(test_comm.size, dtype=xp.float32),
            recvbuf,
        ), f"sendbuf: {sendbuf}, recvbuf: {recvbuf}"


@pytest.mark.mpi(min_size=3)
def test_all_gather():
    """Test the all_gather function of the comm singleton."""

    for test_comm in [comm.block, comm.stack, comm.global_]:

        # random sendbuf
        sendbuf = xp.ones((data_size,), dtype=xp.float32) * test_comm.rank

        recvbuf = xp.empty((data_size * test_comm.size,), dtype=xp.float32)

        test_comm.all_gather(sendbuf, recvbuf)

        for i in range(test_comm.size):
            assert xp.allclose(
                xp.ones((data_size,), dtype=xp.float32) * i,
                recvbuf[i * data_size : (i + 1) * data_size],
            ), f"sendbuf: {sendbuf}, recvbuf: {recvbuf[i * data_size : (i + 1) * data_size]}"


@pytest.mark.mpi(min_size=3)
def test_all_reduce():
    """Test the all_reduce function of the comm singleton."""

    for test_comm in [comm.block, comm.stack, comm.global_]:

        # random sendbuf
        sendbuf = xp.ones((data_size,), dtype=xp.float32) * test_comm.rank

        recvbuf = xp.empty_like(sendbuf)

        test_comm.all_reduce(sendbuf, recvbuf)

        assert xp.allclose(
            xp.ones((data_size,), dtype=xp.float32)
            * test_comm.size
            * (test_comm.size - 1)
            / 2,
            recvbuf,
        ), f"sendbuf: {sendbuf}, recvbuf: {recvbuf}"


@pytest.mark.mpi(min_size=3)
def test_bcast():
    """Test the bcast function of the comm singleton."""

    for test_comm in [comm.block, comm.stack, comm.global_]:

        # random sendbuf
        sendbuf = xp.ones((data_size,), dtype=xp.float32) * xp.pi

        test_comm.bcast(sendbuf)

        assert xp.allclose(
            xp.ones((data_size,), dtype=xp.float32) * xp.pi,
            sendbuf,
        ), f"sendbuf: {sendbuf}"


@pytest.mark.mpi(min_size=3)
def test_pad_buffer():
    """Test the pad_buffer function."""

    for test_comm in [comm.block, comm.stack, comm.global_]:

        # random sendbuf
        sendbuf = (
            xp.ones((data_size - test_comm.rank,), dtype=xp.float32) * test_comm.rank
        )

        padded_sendbuf = pad_buffer(
            sendbuf,
            global_size=data_size * test_comm.size,
            comm_size=test_comm.size,
            axis=0,
        )

        recvbuf = xp.empty((data_size * test_comm.size,), dtype=xp.float32)

        test_comm.all_gather(padded_sendbuf, recvbuf)

        # mask the recvbuf to only include the padded values
        recvbuf = recvbuf.reshape((test_comm.size, data_size))

        for i in range(test_comm.size):
            assert xp.allclose(
                xp.ones((data_size - i,), dtype=xp.float32) * i,
                recvbuf[i, : data_size - i],
            )
            assert xp.allclose(
                xp.zeros((i,), dtype=xp.float32),
                recvbuf[i, data_size - i :],
            )


@pytest.mark.mpi(min_size=3)
def test_all_gather_v():
    """Test the all_gather_v function."""

    for test_comm in [comm.block, comm.stack, comm.global_]:

        # random sendbuf
        sendbuf = (
            xp.ones(
                (
                    data_size,
                    data_size - test_comm.rank,
                    data_size,
                ),
                dtype=xp.float32,
            )
            * test_comm.rank
        )

        recvbuf = test_comm.all_gather_v(sendbuf, axis=1)

        counts = np.zeros(test_comm.size, dtype=xp.int32)
        for i in range(test_comm.size):
            counts[i] = data_size - i
        displacements = np.cumsum(counts) - counts

        for i in range(test_comm.size):
            assert xp.allclose(
                xp.ones(
                    (
                        data_size,
                        data_size - i,
                        data_size,
                    ),
                    dtype=xp.float32,
                )
                * i,
                recvbuf[:, displacements[i] : displacements[i] + counts[i], :],
            )


@pytest.mark.mpi(min_size=2)
def test_send_recv():
    """Test the send_recv function."""

    for test_comm in [comm.block, comm.stack, comm.global_]:

        if test_comm.size < 2:
            pytest.skip("Need at least 2 processes for send_recv test")

        # random sendbuf
        sendbuf = xp.ones((data_size), dtype=xp.float32)
        recvbuf = xp.empty_like(sendbuf)

        if test_comm.rank in [0, 1]:

            # send to and receive from the other rank (not self)
            other = 1 - test_comm.rank

            test_comm.send_recv(
                sendbuf=sendbuf, dest=other, recvbuf=recvbuf, source=other
            )

            expected = xp.ones((data_size), dtype=xp.float32)
            assert xp.allclose(expected, recvbuf)


@pytest.mark.mpi(min_size=2)
def test_send_and_recv():
    """Test the send and recv functions."""

    for test_comm in [comm.block, comm.stack, comm.global_]:

        if test_comm.size < 2:
            pytest.skip("Need at least 2 processes for isend_irecv test")

        # random sendbuf
        sendbuf = xp.ones((data_size), dtype=xp.float32)
        recvbuf = xp.empty_like(sendbuf)

        if test_comm.rank in [0, 1]:

            # send to and receive from the other rank (not self)
            other = 1 - test_comm.rank

            if test_comm.rank == 0:
                test_comm.send(buf=sendbuf, dest=other)
                test_comm.recv(buf=recvbuf, source=other)
            else:
                test_comm.recv(buf=recvbuf, source=other)
                test_comm.send(buf=sendbuf, dest=other)

            expected = xp.ones((data_size), dtype=xp.float32)
            assert xp.allclose(expected, recvbuf)


@pytest.mark.mpi(min_size=2)
def test_isend_and_irecv(
    backend: str,
):
    """Test the isend and irecv functions."""

    if backend == "host_mpi":
        pytest.skip("Non-blocking receive is not implemented for the host_mpi backend.")

    for test_comm in [comm.block, comm.stack, comm.global_]:

        if test_comm.size < 2:
            pytest.skip("Need at least 2 processes for isend_irecv test")

        # random sendbuf
        sendbuf = xp.ones((data_size), dtype=xp.float32)
        recvbuf = xp.empty_like(sendbuf)

        if test_comm.rank in [0, 1]:

            # send to and receive from the other rank (not self)
            other = 1 - test_comm.rank

            test_comm.group_start(test_comm._backend)

            send_request = test_comm.isend(buf=sendbuf, dest=other)
            recv_request = test_comm.irecv(buf=recvbuf, source=other)

            test_comm.group_end(test_comm._backend, [send_request, recv_request])

            expected = xp.ones((data_size), dtype=xp.float32)
            assert xp.allclose(expected, recvbuf)


@pytest.mark.mpi(min_size=3)
def test_grouped_isend_irecv_asymmetric_back_to_back(
    backend: str,
):
    """Tests back-to-back grouped isend/irecv on an asymmetric peer graph.

    Exercises immediate send-buffer deletion and fresh receive-buffer
    allocations between consecutive groups (as in matrix redistribution),
    ensuring ``group_end`` completes before buffers are freed or new device
    allocations occur.
    """
    if backend == "host_mpi":
        pytest.skip("Non-blocking receive is not implemented for the host_mpi backend.")

    for test_comm in [comm.block, comm.stack, comm.global_]:
        if test_comm.size < 3:
            continue

        r = test_comm.rank
        sz = test_comm.size
        # Asymmetric directed peer graph: each rank sends to (r + 1) and
        # (r + 2) mod sz, and receives from (r - 1) and (r - 2) mod sz.
        send_peers = [(r + 1) % sz, (r + 2) % sz]
        recv_peers = [(r - 1) % sz, (r - 2) % sz]

        received = []
        for step, (n_elems, dtype) in enumerate(
            [
                (128, xp.int64),
                (4096, xp.int32),
                (4096, xp.float64),
            ]
        ):
            send_bufs = {
                p: xp.full(n_elems, r * 10 + step + 1, dtype=dtype) for p in send_peers
            }
            recv_bufs = {p: xp.empty(n_elems, dtype=dtype) for p in recv_peers}

            requests = []
            test_comm.group_start(test_comm._backend)
            for p in recv_peers:
                requests.append(test_comm.irecv(buf=recv_bufs[p], source=p))
            for p in send_peers:
                requests.append(test_comm.isend(buf=send_bufs[p], dest=p))
            test_comm.group_end(test_comm._backend, requests)

            del send_bufs
            received.append((step, dtype, recv_bufs))

        for step, dtype, recv_bufs in received:
            for p, buf in recv_bufs.items():
                expected = xp.full(buf.shape, p * 10 + step + 1, dtype=dtype)
                assert xp.array_equal(buf, expected)


@pytest.mark.mpi(min_size=2)
@pytest.mark.parametrize("n_elems", [129600, 131072])
def test_all_reduce_medium_buffer_integrity(
    backend: str,
    n_elems: int,
):
    """Tests `all_reduce` integrity on ~1 MiB float64 buffers.

    Guards against silent packet corruption in NCCL's `LL128` protocol
    on medium-sized (~1 MiB) multi-node reductions.
    """
    test_comm = comm.block
    if test_comm.size < 2:
        pytest.skip("Requires block communicator with at least 2 ranks.")

    base = xp.arange(n_elems, dtype=xp.float64) * 1e-6
    rank_sum = test_comm.size * (test_comm.size + 1) / 2.0

    for rep in range(10):
        offset = float(rep + 1)
        sendbuf = base + float(test_comm.rank + 1) + offset
        recvbuf = xp.empty_like(sendbuf)
        test_comm.all_reduce(sendbuf, recvbuf, op="sum")
        expected = test_comm.size * (base + offset) + rank_sum
        assert xp.allclose(recvbuf, expected, rtol=1e-12, atol=1e-12)
