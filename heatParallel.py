from scipy.sparse import csr_matrix
from mpi4py import MPI
import numpy as np
import time
from matplotlib import pyplot
from poisson import poisson 


comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def uexact(t, x, y):
    return np.cos(np.pi * t) * np.sin(np.pi * x) * np.sin(np.pi * y)

def f(t, x, y):
    u_t = -np.pi * np.sin(np.pi * t) * np.sin(np.pi * x) * np.sin(np.pi * y)
    u_xx = -(np.pi ** 2) * np.cos(np.pi * t) * np.sin(np.pi * x) * np.sin(np.pi * y)
    u_yy = -(np.pi ** 2) * np.cos(np.pi * t) * np.sin(np.pi * x) * np.sin(np.pi * y)
    return u_t - u_xx - u_yy


def parallel_norm(v_local, comm):
    local_norm_sq = np.sum(v_local ** 2)
    global_norm_sq = np.zeros(1)
    comm.Allreduce(local_norm_sq, global_norm_sq, op=MPI.SUM)
    return np.sqrt(global_norm_sq[0])


def parallel_matrix_vector(A_local, x_local, n_global, rows_local, comm, h, boundary_scale=1.0):

    y_local = A_local @ x_local
    x_view = x_local.reshape((rows_local, n_global))
    top_ghost = np.zeros(n_global)
    bot_ghost = np.zeros(n_global)

    # ===HALO EXCHANGE===================================
    # Send top row to rank-1
    if rank > 0:
        comm.Sendrecv(
            x_view[0, :].copy(), dest=rank - 1, sendtag=0,
            recvbuf=top_ghost,    source=rank - 1, recvtag=1
        )

    # Send bottom row to rank+1
    if rank < size - 1:
        comm.Sendrecv(
            x_view[-1, :].copy(), dest=rank + 1, sendtag=1,
            recvbuf=bot_ghost,     source=rank + 1, recvtag=0
        )
    # ===HALO EXCHANGE===================================


    inv_h2 = 1.0 / (h**2)
    y_view = y_local.reshape((rows_local, n_global))

    if rank > 0:
        y_view[0, :] -= top_ghost * inv_h2 * boundary_scale

    if rank < size - 1:
        y_view[-1, :] -= bot_ghost * inv_h2 * boundary_scale

    return y_local

def jacobi_parallel(A_local, b_local, x_local, tol, maxiter,
                    n_global, rows_local, comm, h, boundary_scale):

    D_local = A_local.diagonal()
    D_inv_local = 1.0 / D_local

    Ax = parallel_matrix_vector(A_local, x_local, n_global, rows_local, comm, h, boundary_scale)
    r0_local = b_local - Ax
    r0_norm = parallel_norm(r0_local, comm)

    if r0_norm < 1e-15:
        return x_local  

    x = x_local.copy()

    for _ in range(maxiter):
        Ax = parallel_matrix_vector(A_local, x, n_global, rows_local, comm, h, boundary_scale)
        r_local = b_local - Ax

        x_new = x + D_inv_local * r_local
        rel_residual = parallel_norm(r_local, comm) / r0_norm

        if rel_residual <= tol:
            return x_new

        x = x_new

    return x

def euler_backward_parallel(A_local, u_local, ht, f_local, g_local,
                            n_global, rows_local, comm, h):
    """
    Solves: (I + ht A) u^{n+1} = u^n + ht f + g
    using Jacobi in parallel.
    """
    I_local = csr_matrix(
        (np.ones(A_local.shape[0]),
         (np.arange(A_local.shape[0]), np.arange(A_local.shape[0])))
    )
    G_local = I_local - ht * A_local
    b_local = u_local + ht * f_local + g_local

    return jacobi_parallel(G_local, b_local, u_local,
                           tol=1e-8, maxiter=1000,
                           n_global=n_global, rows_local=rows_local,
                           comm=comm, h=h, boundary_scale=ht)


#Nt_values = np.array([64])   # time steps (for testing)
#N_values = np.array([320])
Nt_values = np.array([500])
N_values = np.array([320])

T = 0.3
error = []

for (nt, n) in zip(Nt_values, N_values):
    t0 = 0.0
    ht = (T - t0) / float(nt - 1)
    h = 1.0 / (n + 1.0)   

    rows_per_proc = n // size   
    rows_local = rows_per_proc

    row_start = rank * rows_per_proc
    row_end   = (rank + 1) * rows_per_proc

    x_1d = np.linspace(h, 1.0 - h, n) 
    y_1d_local = np.linspace(h, 1.0 - h, n)[row_start:row_end]

    X_local, Y_local = np.meshgrid(x_1d, y_1d_local)

    X_flat = X_local.reshape(-1)
    Y_flat = Y_local.reshape(-1)

    A_local = poisson((rows_local, n), format='csr')
    A_local = A_local / h**2

    u_local = np.zeros((nt, len(X_flat)))
    u_local[0, :] = uexact(0.0, X_flat, Y_flat)

    start_time = time.time()

    for i in range(1, nt):
        t = i * ht

        g_local = np.zeros_like(X_flat)

        on_left = np.abs(X_flat - h) < 1e-10
        g_local[on_left] += uexact(t, 0.0, Y_flat[on_left]) / h**2

        on_right = np.abs(X_flat - (1.0 - h)) < 1e-10
        g_local[on_right] += uexact(t, 1.0, Y_flat[on_right]) / h**2

        if rank == 0:
            on_bottom = np.abs(Y_flat - h) < 1e-10
            g_local[on_bottom] += uexact(t, X_flat[on_bottom], 0.0) / h**2

        if rank == size - 1:
            on_top = np.abs(Y_flat - (1.0 - h)) < 1e-10
            g_local[on_top] += uexact(t, X_flat[on_top], 1.0) / h**2

        f_vec_local = f(t, X_flat, Y_flat)

        u_local[i, :] = euler_backward_parallel(
            A_local,
            u_local[i - 1, :],
            ht,
            f_vec_local,
            g_local,
            n_global=n,
            rows_local=rows_per_proc,
            comm=comm,
            h=h
        )

        # Debug: print growth
        # if rank == 0:
        #     print(f"step {i}: max(u) = {np.max(u_local[i, :])}, min(u) = {np.min(u_local[i, :])}")




    end_time = time.time()

    # ---------------- ERROR COMPUTATION ----------------
    ue_final_local = uexact(T, X_flat, Y_flat)
    e_local = u_local[-1, :] - ue_final_local
    enorm = parallel_norm(e_local, comm)

    if rank == 0:
        print(f"Nt={nt}, N={n}, Error={enorm:.5e}, Time={end_time - start_time:.4f}s")

    error.append(enorm)
