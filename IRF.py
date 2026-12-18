import jax
import numpy as np
import jax.numpy as jnp
from consav.markov import rouwenhorst, log_rouwenhorst
import matplotlib.pyplot as plt
import optax
from types import SimpleNamespace
import pickle
from scipy.stats import norm
import matplotlib.ticker as ticker

from _aux import compute_Z, gen_initial_guess, discretize_assets, next_period_B
from srl_repo_funcs import apply_A_T
from sim import sim_Tperiods


#######
# SSS #
#######

def compute_SSS(model, max_iter=100, print_=True, init_D_in_DSS=True):

    device = model.device
    dtype = model.dtype

    par = model.par
    train = model.train
    policy = model.policy
    DSS = model.DSS

    train['key']
    J = par['J']
    N_z = par['N_z']
    key = train['key']
    B_DSS = par['B_DSS']
    Y_DSS = par['Y_DSS']
    sigma_eps_B_tilde = par['sigma_eps_B_tilde']
    price_lags = train['price_lags']

    Blag_0 = jnp.full((1,), B_DSS, dtype=dtype)
    B_0 = jnp.full((1,), B_DSS, dtype=dtype)

    if init_D_in_DSS:
        D_0 = DSS['D_a'].T.flatten()[None,:]

    else:
        D_0 = jnp.ones((1,J), dtype=dtype, device=device)/J

    T = max_iter
    eps_seq = jnp.zeros((1,T))
    price_lags_0 = jnp.ones((1,price_lags))*Y_DSS
    out_sim = sim_Tperiods(device, dtype, par, train, policy, T, 1, Blag_0, B_0, D_0, price_lags_0, eps_seq)

    SSS = SimpleNamespace()
    SSS.Y = out_sim['Y'][:,-1].item()
    SSS.D = out_sim['D'][0, -1, :]

    model.SSS = SSS

    if print_: 
        print(f'SSS: Y = {SSS.Y:.4f}, {(SSS.Y-1)/1:.2%} % deviation from DSS,\t HtM: {SSS.D[:N_z].sum()*100:.1f}%')


#######
# IRF #
#######

def compute_IRF(model, shock_size=None, T=50, return_IRF=False):

    device = model.device
    dtype = model.dtype

    par = model.par
    train = model.train
    policy = model.policy

    if shock_size is None: shock_size = par['sigma_eps_B_tilde']

    # compute SSS if not avaliable
    if not hasattr(model, 'SSS'):
        compute_SSS(model, print_=False)
    
    SSS = model.SSS

    # unpack SSS
    B_DSS = par['B_DSS']
    D_SSS = SSS.D
    Y_SSS = SSS.Y

    # prepare initial states to have shape (1, N)
    Blag_0 = jnp.full((1,), B_DSS, dtype=dtype)
    B_0 = jnp.full((1,), B_DSS + shock_size, dtype=dtype)    
    price_lags_0 = jnp.ones((1,train['price_lags']))*Y_SSS
    D_0 = D_SSS[None, :]
    eps_seq = jnp.zeros((1,T), device=device, dtype=dtype)

    # simulate with no shocks
    out_sim = sim_Tperiods(device, dtype, par, train, policy, T, 1, Blag_0, B_0, D_0, price_lags_0, eps_seq)

    # unpack and compute dY
    Y = out_sim['Y']
    Y_IRF = (Y-Y_SSS)/Y_SSS

    if not hasattr(model, 'IRF'):
        IRF = SimpleNamespace()
        IRF.Y = {}
        model.IRF = IRF   
    
    model.IRF.Y[shock_size] = Y_IRF

    if return_IRF:
        Y_IRF

########
# GIRF #
########

def ergodic_sim(model, T_ergodic, T, N, shock_size=None, eps_seq_burnin=None, eps_seq=None, do_base=False):

    device = model.device
    dtype = model.dtype

    par = model.par
    train = model.train
    policy = model.policy

    # unpack shock size
    sigma_eps_B_tilde = par['sigma_eps_B_tilde']
    if shock_size is None: shock_size = sigma_eps_B_tilde

    # counstruct distribution at DSS
    DSS = model.DSS
    D_DSS = DSS['D_a'].T.flatten() # (N_a, N_z) -> (J,)
    D0_pre = jnp.repeat(D_DSS[None,:], N, axis=0) # (N, J)
    
    # if no eps for burnin is specified, initialize at DSS
    if eps_seq_burnin is None:
        Bs0_pre = (
        jnp.full((N,), par['B_DSS'], dtype=dtype),
        jnp.full((N,), par['B_DSS'], dtype=dtype)
        )

    # if eps_seq_burnin is specified, use eps burn-in for t=0 and add epsT = 0 for final shock
    else:
        Bs0_pre = (
            jnp.full((N,), par['B_DSS'], dtype=dtype), # B-1
            jnp.full((N,), par['B_DSS'], dtype=dtype) + eps_seq_burnin[:,0] # B0
        )

        eps_seq_burnin = jnp.concat([eps_seq_burnin[:,1:], jnp.zeros((N,1))], axis=1)

    # do ergodic burn-in from DSS
    key, key_ergodic = jax.random.split(train['key'])
    sim_ergodic = sim_Tperiods(device, dtype, par, train, policy, T_ergodic, N, Bs0_pre, D0_pre, sigma_eps_B_tilde, key_ergodic, eps_seq=eps_seq_burnin)

    if not do_base:
        return sim_ergodic

    key, key_shared = jax.random.split(key)
    if eps_seq is None: # final B is meaningfull
        Bs0_base = sim_ergodic['BsT']
        D0 = sim_ergodic['DT']

    else: # final B has no meaning, discard it and use eps for t=0 in eps_seq, add epsT = 0 for final shock
        (Bminus1, _) = sim_ergodic['BsT']
        Bs0_base = (Bminus1, next_period_B(device, dtype, par, Bminus1, 0.00, key_shared) + eps_seq[:,0])
        D0 = sim_ergodic['DT']

        eps_seq = jnp.concat([eps_seq[:,1:], jnp.zeros((N,1))], axis=1)

    # do base simulation
    sim_base = sim_Tperiods(device, dtype, par, train, policy, T, N, Bs0_base, D0, sigma_eps_B_tilde, key_shared, eps_seq=eps_seq)
    Y_base = sim_base['Y'] # (N, T)

    return Y_base, key_shared, sim_base['BsT']

def compute_GIRF(model, Bminus1, D0, shock_size=None, burn_in_T=200, T=100, N=1000, return_GIRF=False, eps_seq=None):

    device = model.device
    dtype = model.dtype

    par = model.par
    train = model.train
    policy = model.policy

    sigma_eps_B_tilde = par['sigma_eps_B_tilde']
    if shock_size is None: shock_size = sigma_eps_B_tilde
    
    assert D0.shape[0] == N

    key, key_shared = jax.random.split(train['key'])

    # do reference sim: no shock in period 0
    Bs0_ref = (Bminus1, next_period_B(device, dtype, par, Bminus1, 0.00, key_shared) + 0.00) # zero shock
    if eps_seq is not None: eps_seq_ref = jnp.concat([eps_seq[:,1:], jnp.zeros((N,1))], axis=1)
    sim_ref = sim_Tperiods(device, dtype, par, train, policy, T, N, Bs0_ref, D0, sigma_eps_B_tilde, key_shared, eps_seq=eps_seq_ref)
    Y_ref = sim_ref['Y'] # (N, T)
    Y_ref_mean = Y_ref.mean(axis=0)

    # do shocked sequence
    Bs0_shock = (Bminus1, next_period_B(device, dtype, par, Bminus1, 0.00, key_shared) + shock_size)
    if eps_seq is not None: eps_seq_shock = jnp.concat([eps_seq[:,1:], jnp.zeros((N,1))], axis=1)
    sim_shock = sim_Tperiods(device, dtype, par, train, policy, T, N, Bs0_shock, D0, sigma_eps_B_tilde, key_shared, eps_seq=eps_seq_shock)
    Y_shock = sim_shock['Y'] # (N, T)
    Y_shock_mean = Y_shock.mean(axis=0)

    # unpack and compute dY
    Y_GIRF = (Y_shock_mean-Y_ref_mean)/Y_ref_mean
    
    if not hasattr(model, 'GIRF'):
        GIRF = SimpleNamespace()
        GIRF.Y = {}
        model.GIRF = GIRF   
    
    model.GIRF.Y[shock_size] = Y_GIRF

    if return_GIRF:
        Y_GIRF

############
# PLOTTING #
############

def plot_IRF(model, shock_size=None, T=50, recompute=True, plot_linear=False):

    if (not hasattr(model, 'IRF') or recompute):
        compute_IRF(model, shock_size=shock_size, T=T)

    IRF = model.IRF

    f, ax = plt.subplots()

    ax.plot(IRF.Y[shock_size].flatten(), label='SRL')

    if hasattr(model, 'SSJ'):
        Y_lin = model.SSJ['trans_lin']['B_tilde']['Y'][:T]
        Y_IRF_lin = shock_size*((Y_lin-1)/1)
        if plot_linear: ax.plot(Y_IRF_lin, label='Linear', ls='-')

        if shock_size in model.SSJ['trans_nonlin']['B_tilde'].keys():
            Y_pf = model.SSJ['trans_nonlin']['B_tilde'][shock_size]['Y'][:T]
            Y_IRF_pf = (Y_pf-1)/1
            ax.plot(Y_IRF_pf, label='Nonlinear', ls='--')

    ax.legend()

def plot_all_IRFs(model, MA_IRFs, shock_sizes=[-0.01, -0.025, -0.05, -0.1, 0.01, 0.025, 0.05, 0.1],
                  T=50, plot_linear=False, n_cols=3, recompute=False, save_path=None, fontsize=20):

    plt.rcParams.update({'lines.linewidth': 3.5})

    n_shocks = len(shock_sizes)
    rows = n_shocks // n_cols

    # allocate
    if (not hasattr(model, 'IRFs') or recompute):
        for shock_size in shock_sizes: compute_IRF(model, shock_size=shock_size, T=T, return_IRF=False)
    
    IRF = model.IRF

    f, ax = plt.subplots(rows, n_cols, figsize=(20,12))

    for row in range(rows):
        for col in range(n_cols):

            i_shock = n_cols*row + col
            shock_size = shock_sizes[i_shock]
            
            if i_shock == 0:
                ax[row,col].plot(100*IRF.Y[shock_size].flatten(), label='SRL', )
            else:
                ax[row,col].plot(100*IRF.Y[shock_size].flatten())

            if hasattr(model,'SSJ'):
                
                Y_lin = model.SSJ['trans_lin']['B_tilde']['Y'][:T]
                Y_IRF_lin = shock_size*((Y_lin-1)/1)
                
                if plot_linear: 
                    if i_shock == 0:
                        ax[row,col].plot(100*Y_IRF_lin, label='Linear', ls='-')
                    else:
                        ax[row,col].plot(100*Y_IRF_lin, ls='-')

                if shock_size in model.SSJ['trans_nonlin']['B_tilde'].keys():
                    Y_pf = model.SSJ['trans_nonlin']['B_tilde'][shock_size]['Y'][:T]
                    Y_IRF_pf = (Y_pf-1)/1
                    if i_shock == 0:
                        ax[row,col].plot(100*Y_IRF_pf, label='PF', ls='--')
                    else:
                        ax[row,col].plot(100*Y_IRF_pf, ls='--')
                
            if i_shock == 0:
                ax[row,col].plot(100*MA_IRFs[shock_size].flatten()[:T], label='MA', ls=':')
            
            else:
                ax[row,col].plot(100*MA_IRFs[shock_size].flatten()[:T], ls=':')
            
            ax[row,col].set_xlabel('t', fontsize=fontsize)
            ax[row,col].set_ylabel('Y, % from DSS/SSS', fontsize=fontsize)
            ax[row,col].set_title(rf'$\epsilon_0^B$ = {shock_size}', fontsize=fontsize)
            ax[row,col].grid()

    for ax_ in ax.flatten():
        ax_.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
        ax_.tick_params(axis='both', labelsize=fontsize)
    
    f.legend(loc='lower center', ncols=3, bbox_to_anchor=(0.5,-0.08), fontsize=fontsize)

    f.tight_layout()

    if save_path is not None:
        f.savefig(save_path)

def plot_all_GIRFs(model, MA_GIRFs, Bminus1, D0, shock_sizes=[-0.01, -0.025, -0.05, -0.1, 0.01, 0.025, 0.05, 0.1],
                   T_plot = 25, T=100, N=1000, burn_in_T=100, plot_linear=False, n_cols=3, recompute=False,
                   save_path=None, fontsize=20, eps_seq=None):

    plt.rcParams.update({'lines.linewidth': 3.5})

    n_shocks = len(shock_sizes)
    rows = n_shocks // n_cols

    MA_GIRFs = MA_GIRFs['dGIRF_means']

    # allocate
    if (not hasattr(model, 'GIRFs') or recompute):
        for shock_size in shock_sizes: compute_GIRF(model, Bminus1, D0, shock_size=shock_size, T=T, burn_in_T=burn_in_T, N=N, return_GIRF=False, eps_seq=eps_seq)

    GIRF = model.GIRF

    f, ax = plt.subplots(rows, n_cols, figsize=(20,12))

    for row in range(rows):
        for col in range(n_cols):

            i_shock = n_cols*row + col
            shock_size = shock_sizes[i_shock]
            
            det_idx = ('_det', shock_size)
            risk_idx = ('_risk', shock_size)

            if i_shock == 0:
                ax[row,col].plot(100*GIRF.Y[shock_size].flatten()[:T_plot], label='SRL', )
                ax[row,col].plot(100*MA_GIRFs[det_idx]['Y'][:T_plot], label='PF', ls='--')
                ax[row,col].plot(100*MA_GIRFs[risk_idx]['Y'][:T_plot], label='MA', ls=':')
            
            else:
                ax[row,col].plot(100*GIRF.Y[shock_size].flatten()[:T_plot])
                ax[row,col].plot(100*MA_GIRFs[det_idx]['Y'][:T_plot], ls='--')
                ax[row,col].plot(100*MA_GIRFs[risk_idx]['Y'][:T_plot], ls=':')

            ax[row,col].set_xlabel('t', fontsize=fontsize)
            ax[row,col].set_ylabel('Y, % from DSS/SSS', fontsize=fontsize)
            ax[row,col].set_title(rf'$\epsilon_0^B$ = {shock_size}', fontsize=fontsize)
            ax[row,col].grid()

    for ax_ in ax.flatten():
        ax_.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
        ax_.tick_params(axis='both', labelsize=fontsize)
    
    f.legend(loc='lower center', ncols=3, bbox_to_anchor=(0.5,-0.08), fontsize=fontsize)

    f.tight_layout()

    if save_path is not None:
        f.savefig(save_path)