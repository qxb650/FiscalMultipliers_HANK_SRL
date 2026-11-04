import jax
import numpy as np
import jax.numpy as jnp
from consav.markov import rouwenhorst, log_rouwenhorst, tauchen
import matplotlib.pyplot as plt
import optax
from types import SimpleNamespace
import pickle
from scipy.stats import norm

from _aux import compute_Z, gen_initial_guess, discretize_assets, gen_initial_guess_from_DSS
from srl_repo_funcs import apply_A_T
from sim import build_AUB, sim_Tperiods


class CanonicalHANKClass:

    def __init__(self, device, DSS_path, dtype=jnp.float64, par=None, train=None):

        self.device = device
        self.dtype = dtype

        self.load_DSS(DSS_path)

        self.par = self.setup_par()
        self.train = self.setup_train()
        self.sol = self.setup_sol()

        # overwrite with user defined par, train
        for dict_ in [par, train]:
            if dict_ is not None:
                for k,v in dict_.items():
                    self.dict_[k] = v

        self.setup_policy()
        self.setup_opt_state()


    def setup_par(self):

        device = self.device
        dtype = self.dtype

        par = {}

        # debt process
        par['B_DSS'] = 0.25
        par['B_min'] = 0.05
        par['rho_B'] = 0.80
        par['sigma_eps_B_tilde'] = 0.02

        par['omega_B'] = 0.01

        # debt grids
        par['N_B'] = 15 # should be uneven to contain B_DSS
        B_grid, _, _, _, _ = rouwenhorst((1-par['rho_B'])*par['B_DSS'], par['rho_B'], 0.02 + 0*par['sigma_eps_B_tilde'], n=par['N_B']) #par['sigma_eps_B_tilde']
        par['B_grid'] = jnp.asarray(B_grid, dtype=dtype, device=device)

        # output / price grid
        par['N_Y'] = 15
        par['Y_min'] = 0.75
        par['Y_max'] = 1.15
        par['Y_grid'] = jnp.linspace(par['Y_min'], par['Y_max'], par['N_Y'], dtype=dtype, device=device)

        # other agg.
        par['r_DSS'] = 0.02
        par['G_DSS'] = 0.00

        # households
        par['beta'] = 0.895960

        # transitory income
        par['rho_z'] = 0.91
        par['sigma_z'] = 0.75348*jnp.sqrt(1-par['rho_z']**2) # 0.75348 is std. of log(z)
        par['N_z'] = 7

        z_grid, Pi_z, _, _, _ = log_rouwenhorst(par['rho_z'], par['sigma_z'], n=par['N_z'])
        par['z_grid'] = jnp.asarray(z_grid, dtype=dtype, device=device)
        par['Pi_z'] = jnp.asarray(Pi_z, dtype=dtype, device=device)

        # assets
        par['a_min'] = 0.00
        par['a_max'] = 50.00
        par['N_a'] = 500

        a_grid = discretize_assets(par['a_min'], par['a_max'], par['N_a'])
        par['a_grid'] = jnp.asarray(a_grid, dtype=dtype, device=device)
        
        # total number of idiosyncratic grid points
        par['J'] = par['N_z'] * par['N_a']

        # cash-on-hand grid, derived from other grids
        Z = compute_Z( # (1,1,N_Y,N_B,N_B)
            par,
            par['Y_grid'][None,None,:,None,None],
            par['B_grid'][None,None,None,:,None],
            par['B_grid'][None,None,None,None,:]
        )
        par['m_grid'] = (1+par['r_DSS'])*par['a_grid'][:,None,None,None,None] + Z*par['z_grid'][None,:,None,None,None] # (N_a,N_z,N_Y,N_B,N_B)

        return par
    
    def setup_train(self):

        par = self.par

        train = {}

        # training
        train['T_sample'] = 10
        train['T_update'] = 100
        train['episodes'] = 700
        train['warm_up_episodes'] = 50
        train['N'] = 128*4

        train['lr'] = 0.01
        train['lr_decay'] = 0.01 # thereby lr ends on 0.0001 in the last episode
        train['grad_clip'] = 10

        train['sigma_eps_B_tilde_train'] = 0.025 #25
        #train['B_std'] = train['sigma_eps_B_tilde_train']/(jnp.sqrt(1-par['rho_B']**2))

        # policy
        train['policy_guess'] = 0.7
        train['policy_min'] = 1e-4
        train['policy_max'] = 1.00
        train['use_diffs'] = False
        train['diff_scale'] = par['N_Y'] - 1
        train['diff_min'] = -0.2*train['diff_scale']
        train['diff_max'] = 0.2*train['diff_scale']
        train['penalty_weight'] = 0.1
        train['sample_update_seperate'] = False
        train['sample_by_spliting'] = True # default in SRL repo
        train['sample_by_carrying'] = False
        train['start_from_DSS'] = True

        assert int(train['sample_update_seperate']) + int(train['sample_by_spliting']) + int(train['sample_by_carrying']) < 2

        # rng
        train['key'] = jax.random.key(42)

        #if train['start_from_DSS']: train['warm_up_episodes'] = 0

        return train

    def setup_sol(self):

        device = self.device
        dtype = self.dtype

        train = self.train
        episodes = train['episodes']

        sol = SimpleNamespace()
        sol.Y_mean = jnp.zeros((episodes,), device=device, dtype=dtype) + jnp.nan
        sol.U = jnp.zeros((episodes,), device=device, dtype=dtype) + jnp.nan
        sol.max_change = jnp.zeros((episodes,), device=device, dtype=dtype) + jnp.nan

        return sol

    def setup_policy(self):
    
        device = self.device
        dtype = self.dtype

        par = self.par
        train = self.train
        DSS = self.DSS

        # initialize all to save same fraction: all first_col are 0.5 and all diff_col are 0.0
        if train['start_from_DSS']:
            cshares = gen_initial_guess_from_DSS(par, train, DSS)

        else:
            cshares = gen_initial_guess(par, train)

        if train['use_diffs']:
            policy = {'first_col': cshares[:,:,0,:,:],
            'diff_col': jnp.diff(cshares, axis=2)*train['diff_scale']}

        else:
            policy = cshares

        self.policy = policy

    def setup_opt_state(self):

        train = self.train
        policy = self.policy

        self.lr_scheudler = optax.exponential_decay(train['lr'], train['episodes'], train['lr_decay'], train['warm_up_episodes'])

        self.opt = optax.chain(optax.clip_by_global_norm(train['grad_clip']), optax.adam(self.lr_scheudler, b1=0.9, b2=0.999))

        self.opt_state = self.opt.init(policy)

    def load_DSS(self, path):

        with open(path, 'rb') as f:
            DSS = pickle.load(f)

        self.DSS = DSS

    def load_SSJ(self, folder_path, file_name):

        with open(f'{folder_path}/{file_name}', 'rb') as f:
            SSJ = pickle.load(f)

        self.SSJ = SSJ

    def save(self, folder_path, file_name):

        policy = self.policy

        if type(policy) == dict:
            for k,v in policy.items():
                jnp.save(f'{folder_path}/{file_name}_{k}', v)

        else:
            jnp.save(f'{folder_path}/{file_name}', policy)

    def load(self, folder_path, file_name):

        train = self.train
        
        if self.train['use_diffs']:
            self.policy = {
            'first_col' : jnp.load(f'{folder_path}/{file_name}_first_col.npy'),
            'diff_col' : jnp.load(f'{folder_path}/{file_name}_diff_col.npy')
                }

        else:
            self.policy = jnp.load(f'{folder_path}/{file_name}')