import jax
import numpy as np
import jax.numpy as jnp
from consav.markov import rouwenhorst, log_rouwenhorst
import matplotlib.pyplot as plt
import optax
from types import SimpleNamespace
import pickle

from srl_repo_funcs import generate_uniform_m0, find_clearing_point, interp_two_point_nonuniform, outofbound_penalty, nondecreasing_penalty_a, apply_A_T
from _aux import utility, compute_Z, next_period_B, draw_Bs
from nn import eval_nn, do_market_clearing_nn
import optimistix as optx
from grids import do_market_clearing_grids, eval_grids
#from IRF import compute_SSS

######################
# PERIOD t FUNCTIONS #
######################

def mkt_clear_and_policy(par, train, policy, Blag_t, B_t, D_t, price_lags_t):
 
    if train['use_nn']:
        Y_t, mkt_cleared_t = do_market_clearing_nn(par, train, policy, Blag_t, B_t, D_t, price_lags_t)
        cidio_t, midio_t = eval_nn(par, train, policy, Y_t, Blag_t, B_t, price_lags_t)

    else:
        Y_t = do_market_clearing_grids(par, train, policy, Blag_t, B_t, D_t)
        cidio_t, midio_t = eval_grids(par, train, policy, jnp.array([Y_t, Blag_t, B_t]))
        mkt_cleared_t = True

    return Y_t, cidio_t, midio_t, mkt_cleared_t

def build_AUY(device, dtype, par, train, policy, Blag_t, B_t, D_t, price_lags_t): #Ylag_t):

    N_z = par['N_z']
    J = par['J']
    Pi_z = par['Pi_z']
    a_grid = par['a_grid']

    # 1. market clearing
    Y_t, cidio_t, midio_t, mkt_cleared_t = mkt_clear_and_policy(par, train, policy, Blag_t, B_t, D_t, price_lags_t)

    # 2. define function for constructing A
    def build_row(idx):
        
        # a-index changes slowest -> find by floor division with number of z-gridpoints
        a_idx = idx // N_z

        # # z-index changes fastest -> find as remainder from divison
        z_idx = idx % N_z

        # compute policy by interpolating over Y-dimension
        c_ = cidio_t[a_idx,z_idx]
        m_ = midio_t[a_idx,z_idx]

        # compute utility
        u = utility(c_)

        # compute next-period assets
        a_next = m_ - c_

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
    
    # 3. construct A by vmapping
    A_t, U_t = jax.vmap(build_row)(jnp.arange(J, device=device, dtype=jnp.int32))

    return A_t, U_t, Y_t, mkt_cleared_t
 
###########################################
# FUNCTIONS THAT SPAN OVER TIME-DIMENSION #
###########################################

def sim_Tperiods(device, dtype, par, train, policy, T, N, Blag_0, B_0, D_0, price_lags_0, eps_seq):

    J = par['J']
    beta = par['beta']
    B_DSS = par['B_DSS']
    rho_B = par['rho_B']
    
    # 1. define function that simulates a T periods path for one economy, starting at Blag_0, B_0, D_0, with known innovations
    def sim_1path(Blag_0, B_0, D_0, price_lags_0, eps_seq):

        # a. define function that simulates a 1 period for one economy, starting at Blag_it, B_it, D_it
        def body(carry, x):
            
            # unpack former periods carry
            Blag_it, B_it, D_it, d_it, price_lags_it = carry #, key_it = carry

            # unpack time and shock
            t, eps_it = x

            # market clearing + distribution
            A_it, U_it, Y_it, mkt_cleared_it = build_AUY(device, dtype, par, train, policy, Blag_it, B_it, D_it, price_lags_it)

            # state transition for B
            Blag_itplus = B_it
            B_itplus = (1 - rho_B) * B_DSS + rho_B * Blag_itplus + eps_it

            # state transition for D and stop gradients
            D_itplus_graded = apply_A_T(A_it, D_it) # gradient is in A -> now in D
            D_itplus_graded_normed = D_itplus_graded/jnp.sum(D_itplus_graded,keepdims=True)
            D_itplus = jax.lax.stop_gradient(D_itplus_graded_normed)

            # computed weighted, discounted utility
            U_it_w = (1-beta)*(beta**t)*jnp.sum(d_it*U_it) # (1-beta) is for scale

            # update d
            d_itplus = apply_A_T(A_it, d_it)

            # update price lags
            if train['price_lags'] > 0:
                price_lags_itplus = jnp.concatenate([jnp.array([Y_it]), price_lags_it[:-1]])
            else:
                price_lags_itplus = jnp.zeros((0))

            return (Blag_itplus, B_itplus, D_itplus, d_itplus, price_lags_itplus), (Blag_itplus, B_itplus, Y_it, D_itplus, U_it_w, mkt_cleared_it)

        # b. initialize weighting distribution and last period prices
        d_i0 = jnp.ones((J,), device=device, dtype=dtype)/J

        # c. prepare times and sequence of shocks
        xs = (jnp.arange(T), eps_seq)

        # d. scan over all periods: t = 0, 1, ..., T-1
        (_, _, _, _, price_lags_iT), (Blag_i, B_i, Y_i, D_i, U_w_i, mkt_cleared_i) = jax.lax.scan(body, (Blag_0, B_0, D_0, d_i0, price_lags_0), xs)
        
        return Blag_i, B_i, D_i, Y_i, U_w_i, mkt_cleared_i, price_lags_iT

    # 2. vmap over N worlds, all inputs have N elements in 1st dim
    Blag, B, D, Y, U_w, mkt_cleared, price_lags_T = jax.vmap(sim_1path, in_axes=(0, 0, 0, 0, 0))(Blag_0, B_0, D_0, price_lags_0, eps_seq)

    # 3. gather sim in dict
    sim_ = {
        'Blag' : Blag,
        'B' : B,
        'D' : D,
        'Y' : Y,
        'U_w' : U_w,
        'mkt_cleared' : mkt_cleared,
        'price_lags_T' : price_lags_T
    }

    return sim_

############################
# FUNCTION FOR SAMPLE STEP #
############################

def draw_eps_seq(dtype, key_, N, T, sigma, do_antithetic, do_DSS):

    if do_antithetic:
        e = sigma*jax.random.normal(key_, shape=(N//2, T), dtype=dtype)
        if do_DSS: e = e.at[0].set(0.00)

        e = jnp.concatenate([e, -e], axis=0)

    else:
        e = sigma*jax.random.normal(key_, shape=(N, T), dtype=dtype)
        if do_DSS: e = e.at[0:2].set(0.00)

    return e

def draw_Bs_ergodic(dtype, par, key_, N, sigma, do_antithetic, do_DSS):

    B_DSS = par['B_DSS']
    rho_B = par['rho_B']
    B_std = sigma/(jnp.sqrt(1-rho_B**2))

    if do_antithetic:

        # construc cols of r.v.
        z = jax.random.normal(key_, shape=(N//2, 2), dtype=dtype)
        if do_DSS: z = z.at[0].set(0.00)
        z = jnp.concatenate([z, -z], axis=0)

    else:
        z = jax.random.normal(key_, shape=(N, 2), dtype=dtype)
        if do_DSS: z = z.at[0:2].set(0.00)

    # first col in z is for Blag
    Blag = B_DSS + B_std*z[:,0]

    # second col in z is for B
    B = (1 - rho_B) * B_DSS + rho_B * Blag + sigma*z[:,1]

    return Blag, B

def sample_states(device, dtype, par, train, DSS, policy, init_states_update, final_states_update, key, warmup=False, validate=False):

    sigma_eps_B_tilde = par['sigma_eps_B_tilde']
    sigma_eps_B_tilde_validate = train['sigma_eps_B_tilde_validate']
    sigma_eps_B_tilde_train = train['sigma_eps_B_tilde_train']
    T_update = train['T_update']
    T_sample = train['T_sample']
    do_antithetic = train['do_antithetic']
    do_DSS = train['do_DSS']
    price_lags = train['price_lags']

    # 1. split keys
    key_warmup, key_update, key_sep, key_split, key_carry = jax.random.split(key, 5)

    # 2. if validate, set different N
    N = train['N_validate'] if validate else train['N']

    # 3. warmup: draw Blag and B from ergodic, and set D to DSS
    if (warmup or validate):

        key_Bs, key_update = jax.random.split(key, 2)

        # a. draw Bs from ergodic
        if validate:
            Blag_0, B_0 = draw_Bs_ergodic(dtype, par, key_Bs, N, sigma_eps_B_tilde_validate, do_antithetic, do_DSS)

        else:
            Blag_0, B_0 = draw_Bs_ergodic(dtype, par, key_Bs, N, sigma_eps_B_tilde_train, do_antithetic, do_DSS)
        
        # b. initialize D from DSS
        D_0 = jnp.repeat(DSS['D_a'].T.flatten()[None,:], N, axis=0)

        # c. initialize price lags at DSS
        price_lags_0 = jnp.ones((N,price_lags))*par['Y_DSS']

    else:
        # 3. sample by running parallel non-graded simulation like in MA-form
        if train['sample_update_seperate']:

            # a. unpack where update step started
            Blag_0 = init_states_update['Blag_0']
            B_0 = init_states_update['B_0']
            price_lags_0 = init_states_update['price_lags_0']
            D_0 = init_states_update['D_0']

            # b. draw eps sequence for sample step
            eps_seq_sample = draw_eps_seq(dtype, key_sep, N, T_sample, sigma_eps_B_tilde_train, do_antithetic, do_DSS)

            # c. simulate non-graded
            policy_notgraded = jax.lax.stop_gradient(policy)
            out_sim = sim_Tperiods(device, dtype, par, train, policy_notgraded, T_sample, N, Blag_0, B_0, D_0, price_lags_0, eps_seq_sample)
            
            # d. construct initial states for update step
            Blag_0 = out_sim['Blag'][:,-1]
            B_0 = out_sim['B'][:,-1]
            price_lags_0 = out_sim['price_lags_T']
            D_0 = out_sim['D'][:,-1]

        # 4. sample by keeping distribution but sampling B from ergodic
        if train['sample_by_spliting']:
            
            # unpack where last update step finished
            D_T = final_states_update['D_0']

            # sample B from ergodic
            subkeys = jax.random.split(key, N)
            Blag_0, B_0 = jax.vmap(draw_Bs, in_axes=(None, None, None, None, 0))(device, dtype, par, sigma_eps_B_tilde_train, subkeys)

            # carry D
            D0 = DT

        # sample by carrying all
        if train['sample_by_carrying']:
            
            # unpack where update step finished
            Blag_T = final_states_update['Blag_0']
            B_T = final_states_update['B_0']
            D_T = final_states_update['D_0']

            # carry B and D
            Blag_0 = Blag_T
            B_0 = B_T
            D_0 = D_T

    # draw eps sequence for updating, never do_DSS here as this is computing an expectation
    if validate:
        eps_seq_update = draw_eps_seq(dtype, key_update, N, T_update, sigma_eps_B_tilde_validate, do_antithetic, False)

    else:
        eps_seq_update = draw_eps_seq(dtype, key_update, N, T_update, sigma_eps_B_tilde, do_antithetic, False)

    # gather in a dict
    init_states_update_new = {
        'Blag_0' : Blag_0,
        'B_0' : B_0,
        'price_lags_0' : price_lags_0,
        'D_0' : D_0,
        'eps_seq' : eps_seq_update
    }

    return init_states_update_new

###################
# VALIDATION STEP #
###################

def validate(device, dtype, par, train, DSS, policy, validate_data, episode, print_=False):

    T_update = train['T_update']
    N_validate = train['N_validate']
    key = train['key']
    sigma_eps_B_tilde_validate = train['sigma_eps_B_tilde_validate']

    # unpack validation data
    Blag_0 = validate_data['Blag_0']
    B_0 = validate_data['B_0']
    price_lags_0 = validate_data['price_lags_0']
    D_0 = validate_data['D_0']
    eps_seq = validate_data['eps_seq']

    # simulate with given policy and validation data
    out_sim = sim_Tperiods(device, dtype, par, train, policy, T_update, N_validate, Blag_0, B_0, D_0, price_lags_0, eps_seq)

    # unpack U and info about Y
    U_w = out_sim['U_w'] # (N_validate,T_update)
    U = U_w.sum(axis=1).mean()
    Y_mean = out_sim['Y'].mean()
    Y_low = out_sim['Y'].min()
    Y_high = out_sim['Y'].max()

    # compute SSS
    Y_SSS, D_SSS, HtM_SSS = compute_SSS(device, dtype, par, train, DSS, policy)

    validate_save = {
        'U' : U,
        'Y_mean' : Y_mean,
        'Y_low' : Y_low,
        'Y_high' : Y_high,
        'Y_SSS' : Y_SSS,
        'D_SSS' : D_SSS,
        'HtM_SSS' : HtM_SSS
    }

    return validate_save, out_sim

def print_save_validate(device, dtype, train, sol, validate_save, episode, pre=False):

    U = validate_save['U']
    Y_mean = validate_save['Y_mean']
    Y_low = validate_save['Y_low']
    Y_high = validate_save['Y_high']
    Y_SSS = validate_save['Y_SSS']
    HtM_SSS = validate_save['HtM_SSS']

    # print
    if pre:
        print(f'pre-training episode = {episode}\tU = {U:.3f}\tE[Y] = {Y_mean:.3f}\tY_SSS = {Y_SSS:.3f}\tHtM_SSS = {HtM_SSS:.1f}%\t\t[Ymin, Ymax] = [{Y_low:.3f},{Y_high:.3f}]')
    else:
        print(f'episode = {episode}\tU = {U:.3f}\tE[Y] = {Y_mean:.3f}\tY_SSS = {Y_SSS:.3f}\tHtM_SSS = {HtM_SSS:.1f}%\t\t[Ymin, Ymax] = [{Y_low:.3f},{Y_high:.3f}]')

    # save
    i_entry = episode // train['print_iter']
    sol.U = sol.U.at[i_entry].set(U)
    sol.Y_mean = sol.Y_mean.at[i_entry].set(Y_mean)
    sol.Y_low = sol.Y_low.at[i_entry].set(Y_low)
    sol.Y_high = sol.Y_high.at[i_entry].set(Y_high)
    sol.Y_SSS = sol.Y_SSS.at[i_entry].set(Y_SSS)
    sol.HtM_SSS = sol.HtM_SSS.at[i_entry].set(HtM_SSS)

def compute_SSS(device, dtype, par, train, DSS, policy, max_iter=100):

    key = train['key']
    J = par['J']
    key = train['key']
    B_DSS = par['B_DSS']
    sigma_eps_B_tilde = par['sigma_eps_B_tilde']
    price_lags = train['price_lags']
    Y_DSS = par['Y_DSS']

    T = max_iter

    Blag_0 = jnp.full((1,), B_DSS, dtype=dtype)
    B_0 = jnp.full((1,), B_DSS, dtype=dtype)
    D_0 = DSS['D_a'].T.reshape(1, J) #jnp.ones((1,J), dtype=dtype, device=device)/J
    eps_seq = jnp.zeros((1,T))
    price_lags_0 = jnp.ones((1,price_lags))*Y_DSS
    
    out_sim = sim_Tperiods(device, dtype, par, train, policy, T, 1, Blag_0, B_0, D_0, price_lags_0, eps_seq)

    Y_SSS = out_sim['Y'][0, -1] 
    D_SSS = out_sim['D'][0, -1, :]
    HtM_SSS = 100*D_SSS[:par['N_z']].sum()

    return Y_SSS, D_SSS, HtM_SSS