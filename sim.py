import jax
import numpy as np
import jax.numpy as jnp
from consav.markov import rouwenhorst, log_rouwenhorst
import matplotlib.pyplot as plt
import optax
from types import SimpleNamespace
import pickle

from srl_repo_funcs import generate_uniform_m0, from_diff_to_cshare, find_clearing_point, interp_two_point_nonuniform, outofbound_penalty, nondecreasing_penalty_a, apply_A_T
from _aux import utility, compute_Z, next_period_B, draw_Bs

######################
# PERIOD T FUNCTIONS #
######################

def do_market_clearing(par, train, cshares_Binterps, Bst, Dt):

    N_z = par['N_z']
    N_Y = par['N_Y']
    J = par['J']
    m_grid = par['m_grid']
    a_grid = par['a_grid']
    z_grid = par['z_grid']
    Y_grid = par['Y_grid']
    r_DSS = par['r_DSS']

    eps = 1e-6

    # unpack state and cshares from policy
    Bt_lag, Bt = Bst
    
    # stop gradient to Y-policy given B and B_lag
    cshares_Y = jax.lax.stop_gradient(cshares_Binterps).reshape(J,N_Y).T # (N_Y,J)
    
    # unpack cash-on-hand for each Y given B and B_lag
    Z_Y = compute_Z(par, Y_grid, Bt_lag, Bt) # (N_Y,)
    m_Y = (1+r_DSS)*a_grid[:,None,None] + z_grid[None,:,None]*Z_Y[None,None,:] # (Na,Nz,NY)
    m_Y = m_Y.reshape(J,N_Y).T # (N_Y,J)

    # compute policies for each Y given B and B_lag
    c_Y = jnp.clip(cshares_Y*m_Y, eps, m_Y - eps) # (N_Y,J)
    a_Y = m_Y - c_Y # (N_Y,J)

    # compute agg demand curve
    demand_Y = jnp.sum(a_Y*Dt, axis=-1) # (N_Y)

    # find clearing point
    Yi_lo, Yi_hi, Yw_lo, Yw_hi = find_clearing_point(Bt, demand_Y)
    Y = Yw_lo*Y_grid[Yi_lo] + Yw_hi*Y_grid[Yi_hi]

    # find indices used for policy interpolation over Y
    c_interp = interp_two_point_nonuniform(Y, Y_grid)

    return Y, c_interp

def build_AUB(device, dtype, par, train, policy, Bst, Dt, sigma_eps_B_tilde, key):

    N_z = par['N_z']
    N_Y = par['N_Y']
    J = par['J']
    Pi_z = par['Pi_z']

    eps = 1e-6

    # grids
    a_grid = par['a_grid']
    z_grid = par['z_grid']
    B_grid = par['B_grid']
    B_DSS = par['B_DSS']
    
    # agg
    r_DSS = par['r_DSS']

    # unpack state and cshares from policy
    Bt_lag, Bt = Bst
    cshares = from_diff_to_cshare(par, train, policy) # (Na,Nz,NY,NB,NB)

    # interpolate over (B_lag, B) dimensions
    B_indx_lo, B_indx_hi, B_w_lo, B_w_hi = interp_two_point_nonuniform(Bt, B_grid)
    Blag_indx_lo, Blag_indx_hi, Blag_w_lo, Blag_w_hi = interp_two_point_nonuniform(Bt_lag, B_grid)
    cshares_Binterps = (Blag_w_lo*B_w_lo*cshares[..., Blag_indx_lo, B_indx_lo]
                        + Blag_w_lo*B_w_hi*cshares[..., Blag_indx_lo, B_indx_hi]
                        + Blag_w_hi*B_w_lo*cshares[..., Blag_indx_hi, B_indx_lo]
                        + Blag_w_hi*B_w_hi*cshares[..., Blag_indx_hi, B_indx_hi])

    # market clearing step
    Y, c_interp = do_market_clearing(par, train, cshares_Binterps, Bst, Dt)

    Z = compute_Z(par, Y, Bt_lag, Bt)

    def build_row(idx):
        
        # a-index changes slowest -> find by floor division with number of z-gridpoints
        a_idx = idx // N_z

        # # z-index changes fastest -> find as remainder from divison
        z_idx = idx % N_z

        # compute policy by interpolating over Y-dimension
        c_Yi_lo, c_Yi_hi, c_Yw_lo, c_Yw_hi = c_interp
        c_indx_lo = (a_idx,z_idx,c_Yi_lo)
        c_indx_hi = (a_idx,z_idx,c_Yi_hi)
        cshare = c_Yw_lo*cshares_Binterps[c_indx_lo] + c_Yw_hi*cshares_Binterps[c_indx_hi]

        # cash-on-hand
        m = (1+r_DSS)*a_grid[a_idx] + z_grid[z_idx]*Z

        # compute consumption
        c = jnp.clip(cshare*m, eps, m - eps)

        # compute utility
        u = utility(c)

        # compute next-period assets
        a_next = m - c

        # get interpolation values and weights
        ai_lo, ai_hi, aw_lo, aw_hi = interp_two_point_nonuniform(a_next, a_grid)

        # possible destinations in common grid
        dest_lo = ai_lo*N_z + jnp.arange(N_z, device=device, dtype=jnp.int32)
        dest_hi = ai_hi*N_z + jnp.arange(N_z, device=device, dtype=jnp.int32)
        cols = jnp.concatenate([dest_lo, dest_hi])

        # point of departure in common grid
        rows = jnp.full((2 * N_z,), idx, device=device, dtype=jnp.int32)

        # probability mass assigned to each row, col
        vals = jnp.concatenate([aw_lo * Pi_z[z_idx], aw_hi * Pi_z[z_idx]])

        return (rows, cols, vals), u #row, u
    
    # map over grid-dimension
    A, U = jax.vmap(build_row)(jnp.arange(J, device=device, dtype=jnp.int32))

    # next period state
    Btplus_lag = Bt
    Btplus = next_period_B(device, dtype, par, Btplus_lag, sigma_eps_B_tilde, key)
    
    Bs = (Btplus_lag, Btplus)

    return A, U, Bs, Y

###########################################
# FUNCTIONS THAT SPAN OVER TIME-DIMENSION #
###########################################

def sim_Tperiods(device, dtype, par, train, policy, T, N, Bs0, D0, sigma_eps_B_tilde, key):

    J = par['J']
    beta = par['beta']
    scale = (1-beta)

    # function that simulates a T periods path for one economy, starting at Bs0 and D0
    def sim_1path(Bs0, D0, key):

        # function that simulates a 1 period path for one economy, starting at Bst and Dt
        def body(carry, t):
            
            # unpack last period
            Bst, Dt, dt, key = carry

            # simulate given policy
            key_next, subkey = jax.random.split(key)
            At, Ut, Bstplus, Yt = build_AUB(device, dtype, par, train, policy, Bst, Dt, sigma_eps_B_tilde, subkey)

            # weight and discount
            Ut_w = scale*(beta**t)*jnp.sum(dt*Ut)

            # update d
            dtplus = apply_A_T(At, dt)

            # update D and stop gradients
            Dtplus_graded = apply_A_T(At, Dt) # gradient is in A -> now in D
            Dtplus_graded_normed = Dtplus_graded/jnp.sum(Dtplus_graded,keepdims=True)
            Dtplus = jax.lax.stop_gradient(Dtplus_graded_normed)

            return (Bstplus, Dtplus, dtplus, key_next), (Yt, Ut_w)

        # initialize weighting distribution
        d0 = jnp.ones((J,), device=device, dtype=dtype)/J

        # scan over all T periods
        _, subkey = jax.random.split(key)
        (BsT, DT, _, _), (alltY, alltU_w) = jax.lax.scan(body, (Bs0, D0, d0, subkey), jnp.arange(T))
        U_w = alltU_w.sum()
        return BsT, DT, alltY, U_w

    # vmap over keys and D0 dimension simultaneously
    subkeys = jax.random.split(key, N) # (N,)
    allworldsBsT, allworldsDT, allworldsalltY, allworldsU_w = jax.vmap(sim_1path, in_axes=(0,0,0))(Bs0, D0, subkeys)

    sim_ = {
        'BsT' : allworldsBsT,
        'DT' : allworldsDT,
        'Y' : allworldsalltY,
        'U_w' : allworldsU_w
    }

    return sim_

############################
# FUNCTION FOR SAMPLE STEP #
############################

def sample_states(device, dtype, par, train, policy, final_states, key):

    sigma_eps_B_tilde_train = train['sigma_eps_B_tilde_train']
    N = train['N']

    # unpack final states from last episode
    BsT, DT = final_states['BsT'], final_states['DT']

    # sample by running parallel non-graded simulation like in MA-form
    if train['sample_update_seperate']:

        T_sample = train['T_sample']

        # simulate without grads
        _, subkey = jax.random.split(key)
        policy_notgraded = jax.lax.stop_gradient(policy)
        out_sim = sim_Tperiods(device, dtype, par, train, policy_notgraded, T_sample, N, BsT, DT, sigma_eps_B_tilde_train, subkey)
        Bs0, D0 = out_sim['BsT'], out_sim['DT']

    # sample by keeping distribution but sampling B from ergodic
    if train['sample_by_spliting']:
        
        # sample B
        subkeys = jax.random.split(key, N)
        Bs0 = jax.vmap(draw_Bs, in_axes=(None, None, None, None, 0))(device, dtype, par, sigma_eps_B_tilde_train, subkeys)

        # carry D
        D0 = DT

    # sample by carrying all
    if train['sample_by_carrying']:
        
        # carry B and D
        Bs0 = BsT
        D0 = DT

    return Bs0, D0

def sample_states_warmup(device, dtype, par, train, DSS, key):

    sigma_eps_B_tilde_train = train['sigma_eps_B_tilde_train']
    N = train['N']
    J = par['J']

    _, B_key, D_key = jax.random.split(key, 3)
    subkeys = jax.random.split(B_key, N)
    Bs0 = jax.vmap(draw_Bs, in_axes=(None, None, None, None, 0))(device, dtype, par, sigma_eps_B_tilde_train, subkeys)
    
    subkeys = jax.random.split(D_key, N)
    
    # sample D as D_DSS
    if train['start_from_DSS']:

        # carry D from DSS
        D0 = jnp.repeat(DSS['D_a'].T.flatten()[None,:], N, axis=0)
    
    # sample D randomly
    else:
        D0 = jax.vmap(generate_uniform_m0, in_axes=(0 ,None))(subkeys, J) # (N,J)

    return Bs0, D0

def sample_initial_states(device, dtype, par, train, DSS, key):

    N = train['N']
    sigma_eps_B_tilde_train = train['sigma_eps_B_tilde_train']
    J = par['J']

    _, B_key, D_key = jax.random.split(key, 3)

    # sample B
    subkeys = jax.random.split(B_key, )
    Bs0 = jax.vmap(draw_Bs, in_axes=(None, None, None, None, 0))(device, dtype, par, sigma_eps_B_tilde_train, subkeys)

    if train['start_from_DSS']:

        # carry D from DSS
        D0 = jnp.repeat(DSS['D_a'].T.flatten()[None,:], N, axis=0)

    else:

        # randomize D0
        subkeys = jax.random.split(D_key, )    
        D0 = jax.vmap(generate_uniform_m0, in_axes=(0 ,None))(subkeys, J) # (N,J)
    
    init_states = {
        'BsT' : Bs0,
        'DT' : D0
    }

    return init_states